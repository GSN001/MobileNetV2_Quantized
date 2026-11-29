
"""
qat_library.py (reference only; uses prohibited assignment APIs)
Quantization-Aware Training (QAT) for MobileNetV2 on CIFAR-10.

Weights:     Symmetric per-tensor fake quantization
Activations: Asymmetric fake quantization using fixed calibration ranges

The model trains with fake-quantized weights and activations. Values are
dequantized to FP32 for the actual PyTorch operations, while the
straight-through estimator (STE) lets gradients pass through rounding.

This script is for QAT accuracy experiments. It does not physically pack
weights or activations into 2-bit/4-bit storage.

Example:
    python qat_library.py --checkpoint best_model.pt --weight_bits 8 \
        --activation_bits 8 --epochs 5 --lr 0.001 --output qat_model.pt
"""

import argparse
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import parametrize
from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver

from data import get_loaders
from model import mobilenet
from evaluate import evaluate

# Reuse calibration helpers from ptq.py
from ptq import calibrate_activations, calculate_activation_parameters


# ---------------------------------------------------------
# 1. Symmetric weight fake quantization with STE
# ---------------------------------------------------------

class FakeQuantizeWeight(FakeQuantize):
    """Library fake quantization with a fresh weight range each forward pass."""
    def __init__(self, bits):
        if not 2 <= bits <= 8:
            raise ValueError("weight bits must be between 2 and 8")
        qmax = 2 ** (bits - 1) - 1
        super().__init__(
            observer=MovingAverageMinMaxObserver,
            averaging_constant=1.0,  # use current range, not historical average
            quant_min=-qmax,
            quant_max=qmax,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
            eps=1e-8,
        )


def add_weight_fake_quantization(model, bits, verbose=True):
    """
    Add fake quantization to every Conv2d and Linear layer's weight.

    PyTorch parametrization makes each layer use the fake-quantized
    version of its weight during the forward pass.
    """

    count = 0

    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            parametrize.register_parametrization(
                layer,
                "weight",
                FakeQuantizeWeight(bits).to(layer.weight.device)
            )
            count += 1

    if verbose:
        print(f"Added weight fake quantization to {count} layers.")
    return count


# ---------------------------------------------------------
# 2. Fixed-range activation fake quantization with STE
# ---------------------------------------------------------

def ste_activation_hook(parameters, bits):
    """
    Forward hook: quantize then dequantize a ReLU6 output using the fixed
    scale and zero-point found during calibration. The STE keeps gradients
    flowing through the rounding step.
    """

    if not 2 <= bits <= 8:
        raise ValueError("activation bits must be between 2 and 8")
    scale = float(parameters["scale"])
    zero_point = int(parameters["zero_point"])
    qmax = 2 ** bits - 1

    def hook(module, inputs, output):
        # PyTorch handles rounding, clipping, dequantization and backward.
        return torch.fake_quantize_per_tensor_affine(
            output, scale, zero_point, 0, qmax
        )

    return hook


# ---------------------------------------------------------
# 3. Reusable QAT pieces (also imported by getFit.py)
# ---------------------------------------------------------

def attach_ste_activation_hooks(model, act_params, bits):
    """Register STE fake-quant hooks on every calibrated ReLU6. Returns handles."""
    return [
        layer.register_forward_hook(ste_activation_hook(act_params[name], bits))
        for name, layer in model.named_modules()
        if isinstance(layer, nn.ReLU6) and name in act_params
    ]


def bake_weight_fake_quantization(model):
    """
    Remove the parametrizations but keep the fake-quantized values in
    layer.weight, so the state_dict keys look like a normal MobileNetV2.
    """
    for layer in model.modules():
        if parametrize.is_parametrized(layer, "weight"):
            parametrize.remove_parametrizations(
                layer, "weight", leave_parametrized=True
            )


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += outputs.argmax(1).eq(y).sum().item()
        seen += y.size(0)

    return total_loss / seen, 100.0 * correct / seen


def qat_finetune(model, train_loader, val_loader, device, epochs, lr,
                 weight_decay=5e-4, on_epoch=None):
    """
    Fine-tune a model that ALREADY has fake quantization attached.

    Keeps the best epoch (judged on validation) and loads it back into the
    model. Returns the best validation accuracy.
    on_epoch(epoch, train_loss, train_acc, val_loss, val_acc) is optional.
    """

    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    criterion = nn.CrossEntropyLoss()

    # Build the optimizer AFTER the parametrizations exist so it tracks
    # the new parametrizations.weight.original parameters.
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          nesterov=True, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc, best_state = -1.0, None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.2f}",
            flush=True
        )
        if on_epoch is not None:
            on_epoch(epoch, train_loss, train_acc, val_loss, val_acc)

        # Keep the best epoch, judged on validation.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return best_val_acc


# ---------------------------------------------------------
# 4. Main QAT workflow (stand-alone fake-quant experiment)
# ---------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="QAT for MobileNetV2 on CIFAR-10")
    p.add_argument("--checkpoint", default="best_model.pt")
    p.add_argument("--weight_bits", type=int, default=8)
    p.add_argument("--activation_bits", type=int, default=8)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--calibration_batches", type=int, default=10)
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--output", default="qat_model.pt")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, flush=True)

    # Load the FP32 model BEFORE adding parametrizations
    # (parametrization renames the weight keys in the state_dict).
    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt.get("config", {})
    model = mobilenet(do=config.get("do", 0.2)).to(device)
    model.load_state_dict(ckpt["model_state"])

    train_loader, val_loader, test_loader = get_loaders(
        config.get("batch_size", 128), args.data_dir, args.num_workers
    )
    criterion = nn.CrossEntropyLoss()

    _, fp32_test_acc = evaluate(model, test_loader, criterion, device)
    print(f"FP32 test accuracy: {fp32_test_acc:.2f}%", flush=True)

    # Calibrate activation ranges on the FP32 model, then keep them fixed.
    ranges = calibrate_activations(
        model, val_loader, device, args.calibration_batches
    )
    act_params = calculate_activation_parameters(ranges, args.activation_bits)

    # Add fake quantization to weights and activations.
    add_weight_fake_quantization(model, args.weight_bits)
    hooks = attach_ste_activation_hooks(model, act_params, args.activation_bits)
    print(f"Added activation fake quantization to {len(hooks)} ReLU6 layers.")

    _, before_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test accuracy before QAT fine-tuning: {before_acc:.2f}%", flush=True)

    qat_finetune(model, train_loader, val_loader, device, args.epochs, args.lr)
    _, qat_test_acc = evaluate(model, test_loader, criterion, device)

    print("\n========== QAT RESULTS ==========")
    print(f"FP32 test accuracy:             {fp32_test_acc:.2f}%")
    print(f"Before QAT fine-tuning:         {before_acc:.2f}%")
    print(f"After QAT fine-tuning (best):   {qat_test_acc:.2f}%", flush=True)

    # Remove runtime-only pieces and bake the quantized weights into the
    # layers, so the saved keys match a normal MobileNetV2 state_dict.
    for h in hooks:
        h.remove()
    bake_weight_fake_quantization(model)

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "weight_bits": args.weight_bits,
            "activation_bits": args.activation_bits,
            "activation_parameters": act_params,
            "fp32_test_acc": fp32_test_acc,
            "qat_test_acc": qat_test_acc,
        },
        args.output,
    )
    print(f"QAT checkpoint saved to: {args.output}")
    print("(Fake-quant checkpoint. Use getFit.py to store real packed weights.)")


if __name__ == "__main__":
    main()