"""
getFit.py
One entry point for the whole compression pipeline of Assignment 2:

    load FP32 model -> calibrate activations -> PTQ or QAT
    -> store the weights as REAL packed N-bit integers
    -> measure real in-memory size and compression ratios
    -> evaluate the packed model, save it, reload it, evaluate again
    -> log everything needed for the Weights & Biases parallel coordinates chart

Examples
    python getFit.py --mode ptq --bits 8
    python getFit.py --mode ptq --weight_bits 4 --activation_bits 8
    python getFit.py --mode qat --weight_bits 4 --activation_bits 8 --epochs 5 --lr 0.001
    python getFit.py --mode ptq --bits 6 --wandb_mode disabled
"""

import argparse
import gc
import os
import random

import numpy as np
import torch
import torch.nn as nn
import wandb

from data import get_loaders
from model import mobilenet
from evaluate import evaluate
from quantize import ( pack_model_weights, memory_report, layer_table,largest_layer_dequant_bytes, measure_activation_memory, load_packed_model,)
from ptq import ( calibrate_activations, calculate_activation_parameters,quantize_model_weights, apply_activation_quantization,)
from qat_library import (add_weight_fake_quantization, attach_ste_activation_hooks,bake_weight_fake_quantization, qat_finetune,)

MB = 1024 ** 2


def set_seed(seed):
    """Seed every random number generator so a run can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    p = argparse.ArgumentParser(
        description="PTQ implementation and packed storage + W&B logging"
    )

    p.add_argument("--mode", required=True, choices=["ptq", "qat"],
                   help="ptq = post-training quantization, qat = quantization-aware training")
    p.add_argument("--checkpoint", default="best_model.pt",
                   help="trained FP32 checkpoint")
    p.add_argument("--bits", type=int, default=None,
                   help="shortcut: use the same bitwidth for weights and activations")
    p.add_argument("--weight_bits", "--weight_quant_bits", dest="weight_bits",
                   type=int, default=None, help="weight bitwidth (2-8)")
    p.add_argument("--activation_bits", "--activation_quant_bits", dest="activation_bits",
                   type=int, default=None, help="activation bitwidth (2-16)")

    # ---- inputs the quantization itself needs ------------------------
    p.add_argument("--calibration_batches", type=int, default=10,
                   help="validation batches used to find activation ranges")
    p.add_argument("--epochs", type=int, default=5, help="QAT fine-tuning epochs")
    p.add_argument("--lr", type=float, default=0.001, help="QAT learning rate")
    p.add_argument("--weight_decay", type=float, default=5e-4, help="QAT weight decay")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--output", default="",
                   help="where to save the packed model (default: <run_name>_packed.pt)")
    p.add_argument("--skip_reload_check", action="store_true",
                   help="do not reload the saved file and re-evaluate it")
    p.add_argument("--wandb_mode", default="online", choices=["online", "offline", "disabled"])
    p.add_argument("--project", default="MobileNetV2-compression")
    p.add_argument("--entity", default=None)
    p.add_argument("--run_name", default="", help="default: <mode>_w<bits>_a<bits>")
    p.add_argument("--group", default="", help="group runs, e.g. 'ptq-sweep'")
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--notes", default="")
    return p.parse_args()


def main():
    args = parse_args()

    # ---- resolve and validate the bitwidths ---------------------------
    wb = args.weight_bits if args.weight_bits is not None else (args.bits or 8)
    ab = args.activation_bits if args.activation_bits is not None else (args.bits or 8)
    if not 2 <= wb <= 8:
        raise SystemExit("weight bits must be between 2 and 8")
    if not 2 <= ab <= 16:
        raise SystemExit("activation bits must be between 2 and 16")
    mode = args.mode

    run_name = args.run_name or f"{mode}_w{wb}_a{ab}"
    out_path = args.output or f"{run_name}_packed.pt"

    # ---- W & B ---------------------------------------------
    wandb.init(
        project=args.project, entity=args.entity, name=run_name,
        group=args.group or None, notes=args.notes or None,
        tags=[mode, f"w{wb}", f"a{ab}"] + list(args.tags),
        config=vars(args), mode=args.wandb_mode,
    )

    wandb.config.update({
        "mode": mode,
        "weight_quant_bits": wb,
        "activation_quant_bits": ab,
        "weight_scheme": "symmetric per-tensor, signed",
        "activation_scheme": "asymmetric per-layer, calibrated on ReLU6 outputs",
        "activation_measure_method": (
            "batch size 1; ReLU6 outputs stored at activation_bits; BN outputs without "
            "ReLU6, residual sums and logits kept FP32; +8 B scale/zero-point per layer"),
        "size_unit": "MB = 1024*1024 bytes",
    }, allow_val_change=True)
    wandb.define_metric("qat/epoch")
    wandb.define_metric("qat/*", step_metric="qat/epoch")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | mode: {mode} | weight bits: {wb} | activation bits: {ab}",
          flush=True)

    # ---- 1. load the FP32 model and data -------------------------------
    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt.get("config", {})
    model = mobilenet(do=config.get("do", 0.2)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    del ckpt
    gc.collect()

    train_loader, val_loader, test_loader = get_loaders(
        config.get("batch_size", 128), args.data_dir, args.num_workers
    )
    criterion = nn.CrossEntropyLoss()

    _, fp32_val = evaluate(model, val_loader, criterion, device)
    _, fp32_test = evaluate(model, test_loader, criterion, device)
    fp32_mem = memory_report(model)
    print(f"FP32 baseline: val {fp32_val:.2f}% | test {fp32_test:.2f}% | "
          f"{fp32_mem['total_bytes'] / MB:.3f} MB in memory", flush=True)

    # ---- 2. calibrate activation ranges on the FP32 model --------------
    ranges = calibrate_activations(model, val_loader, device,
                                   args.calibration_batches, verbose=False)
    act_params = calculate_activation_parameters(ranges, ab)

    # ---- 3. PTQ or QAT (fake quantization: FP32 values on the N-bit grid)
    acc_before_qat, qat_best_val = None, None

    if mode == "ptq":
        quantize_model_weights(model, wb, verbose=False)
        hooks = apply_activation_quantization(model, act_params, ab, verbose=False)
    else:
        add_weight_fake_quantization(model, wb, verbose=False)
        hooks = attach_ste_activation_hooks(model, act_params, ab)
        _, acc_before_qat = evaluate(model, test_loader, criterion, device)
        print(f"Before QAT fine-tuning: test {acc_before_qat:.2f}%", flush=True)

        def log_epoch(epoch, tr_loss, tr_acc, v_loss, v_acc):
            wandb.log({"qat/epoch": epoch, "qat/train_loss": tr_loss,
                       "qat/train_acc": tr_acc, "qat/val_loss": v_loss,
                       "qat/val_acc": v_acc})

        qat_best_val = qat_finetune(model, train_loader, val_loader, device,
                                    args.epochs, args.lr, args.weight_decay,
                                    on_epoch=log_epoch)

    _, fake_test = evaluate(model, test_loader, criterion, device)
    print(f"Fake-quantized model: test {fake_test:.2f}%", flush=True)

    # ---- 4. store the weights for real: packed N-bit integers ----------
    for h in hooks:
        h.remove()
    if mode == "qat":
        bake_weight_fake_quantization(model)

    n_packed = pack_model_weights(model, wb)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    hooks = apply_activation_quantization(model, act_params, ab, verbose=False)
    print(f"Packed {n_packed} layers into {wb}-bit storage.", flush=True)

    packed_val_loss, packed_val = evaluate(model, val_loader, criterion, device)
    _, packed_test = evaluate(model, test_loader, criterion, device)
    print(f"Packed model: val {packed_val:.2f}% | test {packed_test:.2f}%", flush=True)

    # ---- 5. real in-memory sizes and compression ratios ----------------
    mem = memory_report(model)
    act_meta_bytes = len(act_params) * 8            # scale + zero point per layer
    model_bytes = mem["total_bytes"] + act_meta_bytes
    weight_stored = mem["weights_bytes"] + mem["scale_bytes"]

    compression_ratio = fp32_mem["total_bytes"] / model_bytes
    weight_cr = fp32_mem["weights_bytes"] / weight_stored
    act = measure_activation_memory(model, ab, set(act_params), device)
    largest_temp = largest_layer_dequant_bytes(model)   # temporary FP32 copy of one layer
    layer_rows = layer_table(model)                      # per-layer storage table for W&B

    # ---- 6. save the packed model, reload it, evaluate the file --------
    metrics = {
        "quantized_acc": packed_test, "fp32_acc": fp32_test,
        "compression_ratio": compression_ratio, "weight_compression_ratio": weight_cr,
        "activation_compression_ratio": act["ratio_total"],
        "model_size_mb": model_bytes / MB,
    }
    torch.save({
        "model_state": model.state_dict(), "config": config, "mode": mode,
        "weight_bits": wb, "activation_bits": ab,
        "activation_parameters": act_params, "metrics": metrics,
    }, out_path)
    file_mb = os.path.getsize(out_path) / MB
    print(f"Saved packed model: {out_path} ({file_mb:.3f} MB on disk)", flush=True)

    reloaded_test = None
    if not args.skip_reload_check:
        del model, hooks
        gc.collect()
        reloaded, rck = load_packed_model(out_path, device)
        apply_activation_quantization(reloaded, rck["activation_parameters"], rck["activation_bits"], verbose=False)
        _, reloaded_test = evaluate(reloaded, test_loader, criterion, device)
        status = "OK" if abs(reloaded_test - packed_test) < 0.05 else "MISMATCH"
        print(f"Reloaded from file: test {reloaded_test:.2f}% [{status}]", flush=True)

    # ---- 7.  W&B  ----------------------------------------
    summary = {
        "quantized_acc": packed_test,
        "compression_ratio": compression_ratio,
        "model_size_mb": model_bytes / MB,
        # accuracy details
        "fp32_acc": fp32_test, "fp32_val_acc": fp32_val,
        "quantized_val_acc": packed_val, "accuracy_drop": fp32_test - packed_test,
        "fake_quant_acc": fake_test,
        "pack_vs_fake_acc_diff": abs(packed_test - fake_test),
        # compression ratios
        "weight_compression_ratio": weight_cr,
        "activation_compression_ratio": act["ratio_total"],
        "activation_compression_ratio_quantized_only": act["ratio_quantized_only"],
        # sizes in MB (in-memory tensor bytes)
        "fp32_model_size_mb": fp32_mem["total_bytes"] / MB,
        "fp32_weights_size_mb": fp32_mem["weights_bytes"] / MB,
        "packed_weights_size_mb": mem["weights_bytes"] / MB,
        # overheads
        "weight_scale_overhead_bytes": mem["scale_bytes"],
        "activation_metadata_bytes": act_meta_bytes,
        "fp32_kept_params_bytes": mem["other_bytes"],
        "largest_layer_dequant_temp_mb": largest_temp / MB,
        # activation memory (batch size 1)
        "activation_fp32_kb": act["fp32_bytes"] / 1024,
        "activation_compressed_kb": act["compressed_bytes"] / 1024,
        "activation_quantized_elements": act["quantized_elements"],
        "activation_kept_fp32_elements": act["kept_fp32_elements"],
        # memory used on disk
        "checkpoint_file_mb_on_disk": file_mb,
    }
    if acc_before_qat is not None:
        summary["acc_before_qat"] = acc_before_qat
        summary["qat_best_val_acc"] = qat_best_val
    if reloaded_test is not None:
        summary["reloaded_acc"] = reloaded_test
    wandb.summary.update(summary)
    wandb.log(dict(summary))

    try:
        layers = wandb.Table(
            columns=["layer", "shape", "bits", "params", "packed_bytes",
                     "fp32_bytes", "scale"], data=layer_rows)
        sizes = wandb.Table(columns=["component", "size_mb"], data=[
            ["FP32 model", fp32_mem["total_bytes"] / MB],
            [f"{mode.upper()} w{wb}/a{ab} model", model_bytes / MB],
            ["  packed weights", mem["weights_bytes"] / MB],
            ["  FP32 biases + BatchNorm", mem["other_bytes"] / MB],
            ["  scales + activation metadata",
             (mem["scale_bytes"] + act_meta_bytes) / MB]])
        wandb.log({
            "layer_storage": layers,
            "packed_bytes_per_layer": wandb.plot.bar(
                layers, "layer", "packed_bytes", title="Packed weight bytes per layer"),
            "size_breakdown": wandb.plot.bar(
                sizes, "component", "size_mb", title="In-memory size (MB)"),
        })
    except Exception as e:
        print("W&B table/plot logging skipped:", e)

    print("\n========== RESULT ==========")
    print(f"mode {mode} | weights {wb} bit | activations {ab} bit")
    print(f"Accuracy      : FP32 {fp32_test:.2f}% -> quantized {packed_test:.2f}% "
          f"(drop {fp32_test - packed_test:.2f})")
    print(f"Model memory  : {fp32_mem['total_bytes'] / MB:.3f} MB -> {model_bytes / MB:.3f} MB "
          f"(x{compression_ratio:.2f})")
    print(f"Weights       : x{weight_cr:.2f}   (scales {mem['scale_bytes']} B, "
          f"FP32 biases/BN {mem['other_bytes']} B)")
    print(f"Activations   : x{act['ratio_total']:.2f} overall, "
          f"x{act['ratio_quantized_only']:.2f} on the quantized tensors")

    wandb.finish()


if __name__ == "__main__":
    main()