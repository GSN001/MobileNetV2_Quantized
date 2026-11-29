# MobileNet-v2 on CIFAR-10: Training and Post-Training Quantization

A MobileNet-v2 is trained from scratch on CIFAR-10, then compressed with a
post-training quantization (PTQ) pipeline. Compression is measured on
**in-memory size** (the bytes of the tensors the model holds), not on file size on disk.

Baseline (no compression): **93.01 % test top-1** (93.44 % validation), 8.663 MB in memory.

## Important notes

**`qat_library.py` is a required import.**
`getFit.py` imports `qat_library` at module level, so `qat_library.py` must be in the same
directory for `getFit.py` to run at all, including in `--mode ptq`.

**`getFit.py` is written to run both PTQ and QAT** through `--mode ptq` or `--mode qat`.

- The PTQ path is the compression method submitted for evaluation. It lives entirely in
  `ptq.py` and `quantize.py` and uses no compression library: quantization, dequantization,
  bit-packing, packed layers and memory accounting are the only ones for submition.
- The QAT path (`--mode qat`) is an extra experiment for comparison. `qat_library.py` is built on
  PyTorch's `torch.ao.quantization.FakeQuantize` and `torch.fake_quantize_per_tensor_affine`,
  so it is not part of the from-scratch method.
- The W&B sweep (`sweep.yaml`) contains **PTQ runs only**. All reported results below are PTQ.

`getFit.py` also imports `wandb` at the top, so `wandb` must be installed even when running
with `--wandb_mode disabled`.

## Repository layout

| File | Purpose |
|---|---|
| `data.py` | CIFAR-10 split (45k train / 5k val / 10k test), transforms, Cutout |
| `model.py` | torchvision MobileNet-v2 adapted to 32x32 inputs (two strides changed from 2 to 1) |
| `train.py` | Baseline training; saves the best-validation checkpoint |
| `evaluate.py` | Loss and top-1 accuracy; CLI to evaluate a checkpoint |
| `quantize.py` | Quantize/dequantize, bit packing, packed Conv/Linear layers, memory and activation accounting |
| `ptq.py` | Activation calibration and standalone PTQ workflow |
| `getFit.py` | One entry point: calibrate, quantize, pack, measure, evaluate, save, reload, log to W&B |
| `qat_library.py` | QAT helpers imported by `getFit.py` (used only with `--mode qat`, see notes above) |
| `sweep.yaml` | W&B grid sweep (PTQ) for the parallel coordinates chart |
| `requirements.txt` | Python dependencies |

## Environment

Developed and run on Google Colab (Python 3.13, CUDA GPU).

```
pip install -r requirements.txt
```


Log in to Weights & Biases once (`wandb login`), or use `--wandb_mode disabled` to skip logging.

## Seeds and determinism

- Seed **42** for training (`train.py --seed`), for the compression runs (`getFit.py --seed`), and
  for the train/validation split (`split_seed=42` in `data.py`).
- Python, NumPy and PyTorch RNGs are seeded; cuDNN is set to deterministic mode with benchmarking off.
- Bitwise-identical results across different GPUs or library versions are not guaranteed.

## Reproducing the results

### 1. Train the baseline

```
python train.py --do 0.2 --epochs 50 --lr 0.1 --batch_size 128 --save_path best_model.pt
```

- The checkpoint with the best validation accuracy is kept. The test set is used once at the end.
- About 47 s per epoch on a Colab GPU.

### 2. Evaluate the checkpoint

```
python evaluate.py --checkpoint best_model.pt
```

Prints validation and test loss and top-1 accuracy (expected: 93.44 % validation, 93.01 % test).

### 3. Run one compression configuration

```
python getFit.py --mode ptq --weight_bits 4 --activation_bits 8
python getFit.py --mode ptq --bits 8                       # same width for weights and activations
python getFit.py --mode ptq --weight_quant_bits 8 --activation_quant_bits 8   # alias flags
python getFit.py --mode ptq --weight_bits 4 --activation_bits 8 --wandb_mode disabled
```

Weight bits must be 2 to 8. Each run writes `<mode>_w<W>_a<A>_packed.pt`, reloads it, and
re-evaluates it to check that the saved file reproduces the accuracy.

Optional QAT comparison (not part of the sweep, uses `qat_library.py`):

```
python getFit.py --mode qat --weight_bits 4 --activation_bits 8 --epochs 5 --lr 0.001
```

A standalone PTQ script that does not pack or log is also available:

```
python ptq.py --weight_bits 4 --activation_bits 8 --output ptq_model.pt
```

### 4. Run the sweep (W&B parallel coordinates chart)

```
wandb sweep sweep.yaml
wandb agent <entity>/<project>/<sweep_id>
```

`sweep.yaml` runs 8 PTQ configurations: weight bits {2, 4, 6, 8} x activation bits {4, 8}.
In the W&B project, add a **Parallel Coordinates** panel with the columns
`activation_quant_bits`, `weight_quant_bits`, `compression_ratio`, `model_size_mb` and
`quantized_acc`.

## Method

**Weights** are quantized with symmetric, signed, per-tensor quantization:
`scale = max|w| / (2^(b-1) - 1)`, values rounded and clipped to `[-qmax, qmax]`. The integers are
shifted to unsigned and **bit-packed into a `uint8` tensor**, so any width from 2 to 8 bits
takes exactly `ceil(n * b / 8)` bytes. `PackedConv2d` and `PackedLinear` keep only the packed
integers and one FP32 scale; the FP32 weight of a single layer is rebuilt inside `forward()` and
freed afterwards.

**Activations** are quantized with asymmetric, per-layer, static quantization on every ReLU6
output (35 layers). Min and max are collected on the validation split (calibration never uses
the test set). `scale = (max - min) / (2^b - 1)` and `zero_point = round(-min / scale)` are fixed
before evaluation, and a forward hook quantizes then dequantizes each output.
The default `--calibration_batches 10` covers the whole 5,000-image validation split, because
it holds only five batches of 1,000.

**Compressed:** all 52 Conv2d layers and the Linear classifier (53 layers, no exceptions).
**Kept in FP32:** BatchNorm parameters and statistics (not folded), biases, the input image,
BatchNorm outputs without a following ReLU6, residual sums and the logits.

## Size accounting

All sizes use 1 MB = 1024 x 1024 bytes and count the bytes of every parameter and buffer.

| Overhead | Bytes | Notes |
|---|---|---|
| Weight scales | 212 | 53 layers x 4 B (FP32) |
| Activation scale + zero point | 280 | 35 ReLU6 layers x 8 B |
| FP32 BatchNorm, biases, counters | 273,352 | not quantized; about 20 % of the model at 4-bit weights |

**Activation memory** is measured with forward hooks on one image (batch size 1). The sizes of
all stored layer outputs are summed (a total footprint, not peak simultaneous memory). ReLU6
outputs are counted at the activation bit-width; the unquantized tensors listed above are
counted at FP32; 8 bytes of metadata are added per quantized layer.

## Results (PTQ, test top-1)

FP32 baseline: 93.01 %, 8.663 MB.

| Weight bits | Activation bits | Accuracy (%) | Size (MB) | Model CR | Weight CR | Activation CR |
|---|---|---|---|---|---|---|
| 2 | 4 | 10.00 | 0.786 | 11.02x | 15.99x | 4.32x |
| 4 | 4 | 61.38 | 1.311 | 6.61x | 8.00x | 4.32x |
| 6 | 4 | 70.59 | 1.837 | 4.72x | 5.33x | 4.32x |
| 8 | 4 | 70.79 | 2.362 | 3.67x | 4.00x | 4.32x |
| 2 | 8 | 10.00 | 0.786 | 11.02x | 15.99x | 2.93x |
| 4 | 8 | 89.14 | 1.311 | 6.61x | 8.00x | 2.93x |
| 6 | 8 | 92.68 | 1.837 | 4.72x | 5.33x | 2.93x |
| 8 | 8 | 92.81 | 2.362 | 3.67x | 4.00x | 2.93x |

## Limitations

- Weight storage is physically packed, but activation compression is accounted analytically:
  at run time the activations are still FP32 tensors passed through quantize/dequantize hooks.
- During inference one layer's weight is temporarily dequantized to FP32 (largest layer: the final
  1x1 convolution, about 1.56 MB). This transient is not part of the at-rest model size and is
  logged separately as `largest_layer_dequant_temp_mb`.
- 2-bit weights collapse to chance accuracy: with `qmax = 1` only the levels {-s, 0, +s} exist.
- 4-bit activations lose accuracy mainly because min/max calibration lets outliers set the range.
