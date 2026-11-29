# MobileNetV2 — CIFAR-10 training and compression

Train an FP32 MobileNetV2, evaluate its accuracy, and compare post-training quantization (PTQ) and quantization-aware training (QAT) with packed weight storage.

## Project structure

| File | Responsibility |
|---|---|
| `data.py` | CIFAR-10 download, fixed split, normalization and training augmentation (including Cutout). |
| `model.py` | MobileNetV2 architecture adapted for CIFAR-10. |
| `train.py` | FP32 training, SGD, cosine learning-rate schedule, validation-based checkpoint selection. |
| `evaluate.py` | Shared loss/top-1 evaluation and standalone FP32 checkpoint evaluation. |
| `ptq.py` | Weight quantization, ReLU6 activation calibration and fake quantization. |
| `qat_library.py` | Weight fake quantization, activation STE hooks and QAT fine-tuning. |
| `quantize.py` | Bit packing, packed layers, storage estimates and checkpoint loading. |
| `getFit.py` | Main compression experiment: PTQ/QAT, packing, evaluation, reload verification and W&B logging. |
| `sweep.yaml` | Grid of 16 compression experiments. |
| `quantize_test_clean.ipynb` | Colab version of the same scripts. |

## Environment and dependencies

The original notebook was run in Google Colab with CUDA and W&B **0.28.1**, as recorded in its output. Python, PyTorch, torchvision, NumPy, CUDA and GPU model versions were not recorded. The following is a proposed pinned environment, not a verified reconstruction of the original runtime: Python 3.11, PyTorch 2.6.0, torchvision 0.21.0, NumPy 2.2.6 and W&B 0.28.1. GPU training is recommended; the scripts automatically fall back to CPU. The pins have not been installation-tested here.

From the extracted project directory, on Linux/macOS (or WSL):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

On Windows PowerShell, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` instead of the first two commands. Use a PyTorch build suitable for your GPU/driver; for CUDA 12.4 on supported Linux/Windows systems, install the paired packages first with `python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124`, then install requirements.

Record the actual environment before running:

```bash
python --version
python -m pip freeze > environment.lock.txt
python -c "import torch, torchvision, numpy, wandb; print(torch.__version__, torchvision.__version__, numpy.__version__, wandb.__version__); print('CUDA:', torch.version.cuda, 'cuDNN:', torch.backends.cudnn.version()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### Google Colab

Upload this entire folder (including requirements.txt) to Google Drive as `MyDrive/MobileNetV2`. Select a GPU runtime, then mount Drive and change directory:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/MobileNetV2
```

Run the commands below in notebook cells with `!` before shell commands. To preserve the preinstalled Colab PyTorch stack, install only `!pip install wandb==0.28.1` if required and record actual versions; this is an alternative to the proposed pinned environment. The cleaned notebook uses the full requirements file; restart the runtime after changing packages if necessary. Run the module-writing cells only if you want to regenerate the scripts.

## Seed configuration

- Training and the main compression entry point default to `--seed 42`. They seed Python random, NumPy, PyTorch CPU and CUDA generators and set cuDNN deterministic=True and benchmark=False.
- The data split independently uses `split_seed=42`: 45,000 training, 5,000 validation, 10,000 test images. Changing `--seed` does not change this split.
- Training batches use random crop, horizontal flip and Cutout; validation and test do not use random augmentation.
- Keep worker count (2), versions and hardware consistent. Seeds improve reproducibility but do not guarantee identical CPU/GPU or cross-version results. Standalone PTQ/QAT helper scripts do not expose the same seeding controls; use getFit.py for reported compression runs.

## 1. Train the FP32 model

```bash
python train.py --do 0.2 --epochs 50 --lr 0.1 --batch_size 128 --momentum 0.9 --weight_decay 0.0005 --seed 42 --num_workers 2 --save_path best_model.pt
```

CIFAR-10 is downloaded into `./data`. The best validation checkpoint is saved to `best_model.pt`. Training uses SGD with Nesterov momentum and cosine annealing. Baseline training prints metrics to the console; W&B logging was disabled in the original training script and remains disabled.

## 2. Evaluate the baseline

```bash
python evaluate.py --checkpoint best_model.pt --data_dir ./data
```

Reports validation and test loss and top-1 accuracy. The architecture's dropout is read from the saved configuration.

## 3. Compress and evaluate

```bash
wandb login
python getFit.py --mode ptq --checkpoint best_model.pt --weight_bits 4 --activation_bits 8 --calibration_batches 10 --seed 42 --num_workers 2
python getFit.py --mode qat --checkpoint best_model.pt --weight_bits 4 --activation_bits 8 --epochs 5 --lr 0.001 --weight_decay 0.0005 --calibration_batches 10 --seed 42 --num_workers 2
```

Use `--wandb_mode offline` or `--wandb_mode disabled` for individual runs without online logging. PTQ calibrates on the validation loader; ten batches are requested, but only five batches of 1,000 validation images exist. QAT fine-tunes using SGD and restores the best validation epoch. Outputs are `ptq_w4_a8_packed.pt` and `qat_w4_a8_packed.pt`. By default the saved packed checkpoint is reloaded and evaluated automatically.

### Full grid sweep

```bash
wandb sweep --project MobileNetV2-compression sweep.yaml
```

Copy and execute the exact `wandb agent ENTITY/MobileNetV2-compression/SWEEP_ID` command printed by W&B. The entity and ID are generated for your account; do not reuse an old sweep ID. The grid contains PTQ/QAT × weights 2/4/6/8 bits × activations 4/8 bits (16 runs); QAT uses five epochs and the default seed 42.

## Metrics and limitations

W&B logs FP32 and quantized accuracy, accuracy drop, model/weight/activation compression ratios, tensor storage sizes, checkpoint file size and packed reload accuracy. Weights are genuinely packed into uint8 buffers but unpacked to FP32 for computation. Activation quantization is simulated in FP32; its reported compressed size is an estimate, not measured GPU peak memory. Do not interpret these results as native integer inference speedup. The test set is used for reporting and not checkpoint selection; avoid selecting sweep hyperparameters by test accuracy when making an unbiased final evaluation (the original sweep metric is preserved).

## Cleanup and validation

The training and quantization algorithms, experiment settings, sweep grid and original module boundaries are retained. Fixed the undefined dropout argument in evaluate.py, removed obsolete comments and duplicate/unused model imports, corrected the training documentation, ensured a zero-accuracy first epoch can still save a checkpoint, and printed the already-computed final test accuracy. Removed the old personal sweep ID and stale outputs from the notebook copy. Legacy training W&B CLI options remain accepted for compatibility but are inactive. Original uploaded notebook is unchanged. Python syntax was checked; full training, dependency installation and CUDA execution were not performed. No original checkpoint or dataset was supplied.
