"""
ptq.py
Post-Training Quantization (PTQ) for MobileNetV2 on CIFAR-10.

Weights:     Symmetric quantization
Activations: Asymmetric quantization

load best model -> evaluate fp32 accuracy -> attach calibration hooks -> run validation images -> collect min-nax ->
-> remove calibration hooks -> calculate scales and z -> quantize weights -> attach activation hooks -> evaulate model ->
-> pack weights( done in getFit.py) -> evaluate packed model -> run stats( compression ratio, size)

"""

import argparse
import torch
import torch.nn as nn

from data import get_loaders
from model import mobilenet
from evaluate import evaluate
from quantize import quantize_tensor, dequantize_tensor

WEIGHT_BITS = 8
ACTIVATION_BITS = 8


# ---------------------------------------------------------
# 1. Quantize model weights
# ---------------------------------------------------------

def quantize_model_weights(model, bits, verbose=True):
    """
    Quantize the weights of every Conv2d and Linear layer.

    Symmetric quantization is used for weights.

    The quantized weights are dequantized back to FP32 and copied
    into the model. This allows normal FP32 inference while letting
    me measure the accuracy loss caused by quantization.
    """

    quantized_layers = 0

    for name, layer in model.named_modules():

        # Only quantize layers that contain trainable weights.
        if isinstance(layer, (nn.Conv2d, nn.Linear)):

            # Get the original FP32 weights.
            original_weights = layer.weight.data

            # Convert the weights into quantized integer values.
            # quantize_tensor returns the quantized tensor and scale.
            quantized_weights, scale = quantize_tensor(
                original_weights,
                bits
            )

            # Convert the quantized values back to approximate FP32.
            reconstructed_weights = dequantize_tensor(
                quantized_weights,
                scale
            )

            # Replace the original weights with reconstructed weights.
            layer.weight.data.copy_(
                reconstructed_weights.to(layer.weight.dtype)
            )

            quantized_layers += 1

            if verbose:
                print(f"Quantized weights: {name}")

    if verbose:
        print(f"\nTotal weight layers quantized: {quantized_layers}")
    return quantized_layers


# ---------------------------------------------------------
# 2. Collect activation ranges for calibration
# ---------------------------------------------------------

def calibrate_activations(model, calibration_loader, device, num_batches, verbose=True):
    """
    Run representative validation images through the FP32 model.

    For every ReLU6 layer, collect:
        - Min and Max activation value

    These ranges are used to calculate fixed activation scales
    and zero-points.
    """

    activation_ranges = {}

    # Create a hook for one particular layer.
    def collect_range(layer_name):

        def hook(module, inputs, output):

            # Read the min and max values of this layer's output.
            current_min = output.detach().min().item()
            current_max = output.detach().max().item()

            # First time seeing this layer: store its range.
            if layer_name not in activation_ranges:

                activation_ranges[layer_name] = [
                    current_min,
                    current_max
                ]

            # Otherwise, expand the range if this batch has new extremes.
            else:

                activation_ranges[layer_name][0] = min(
                    activation_ranges[layer_name][0],
                    current_min
                )

                activation_ranges[layer_name][1] = max(
                    activation_ranges[layer_name][1],
                    current_max
                )

        return hook

    # Register calibration hooks on all ReLU6 layers.
    calibration_hooks = []

    for name, layer in model.named_modules():

        if isinstance(layer, nn.ReLU6):

            handle = layer.register_forward_hook(
                collect_range(name)
            )

            calibration_hooks.append(handle)

    # Run the model in evaluation mode.
    model.eval()

    with torch.no_grad():

        for batch_index, (images, _) in enumerate(calibration_loader):

            if batch_index >= num_batches:
                break

            images = images.to(device)

            # The hooks collect activation ranges during this forward pass.
            model(images)

    # Remove calibration hooks. They are no longer needed.
    for handle in calibration_hooks:
        handle.remove()

    if verbose:
        print(
            f"\nCollected activation ranges from "
            f"{len(activation_ranges)} ReLU6 layers."
        )

    return activation_ranges


# ---------------------------------------------------------
# 3. Calculate fixed activation scales and zero-points
# ---------------------------------------------------------

def calculate_activation_parameters(activation_ranges, bits):
    """
    Calculate asymmetric quantization parameters for every layer.

    The scale and zero-point are calculated once using calibration
    data and then reused during evaluation.
    """

    qmax = (2 ** bits) - 1

    activation_parameters = {}

    for name, (x_min, x_max) in activation_ranges.items():

        # Calculate the scale from the observed activation range.
        scale = (x_max - x_min) / qmax

        # Avoid division by zero if the activation range is constant.
        scale = max(scale, 1e-8)

        # Calculate the zero-point.
        zero_point = round(-x_min / scale)

        # Keep the zero-point inside the valid unsigned range.
        zero_point = max(0, min(qmax, zero_point))

        activation_parameters[name] = {
            "scale": scale,
            "zero_point": zero_point
        }

    return activation_parameters


# ---------------------------------------------------------
# 4. Apply asymmetric activation quantization
# ---------------------------------------------------------

def activation_quantization_hook(name, parameters, bits):
    """
    Create a forward hook that quantizes and dequantizes a layer's
    output using its previously calibrated scale and zero-point.
    The returned output is reconstructed in FP32.
    """

    scale = parameters["scale"]
    zero_point = parameters["zero_point"]
    qmax = (2 ** bits) - 1

    def hook(module, inputs, output):

        # Convert the FP32 activation into quantized integer levels.
        quantized_output = torch.round(
            output / scale + zero_point
        )

        # Restrict values to the valid unsigned integer range.
        quantized_output = torch.clamp(
            quantized_output,
            0,
            qmax
        )

        # Reconstruct an approximate FP32 activation.
        reconstructed_output = scale * (
            quantized_output - zero_point
        )

        # Return the reconstructed activation.
        # This replaces the original layer output.
        return reconstructed_output

    return hook


def apply_activation_quantization(model, activation_parameters, bits, verbose=True):
    """
    Register activation quantization hooks on the ReLU6 layers.

    Each layer uses the scale and zero-point obtained during
    calibration.
    """

    activation_hooks = []

    for name, layer in model.named_modules():

        if isinstance(layer, nn.ReLU6) and name in activation_parameters:

            handle = layer.register_forward_hook(
                activation_quantization_hook(
                    name,
                    activation_parameters[name],
                    bits
                )
            )

            activation_hooks.append(handle)

    if verbose:
        print(
            f"Applied activation quantization to "
            f"{len(activation_hooks)} ReLU6 layers."
        )

    return activation_hooks


# ---------------------------------------------------------
# 5. Main PTQ workflow
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Post-Training Quantization for MobileNetV2"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model.pt",
        help="Path to the trained FP32 model checkpoint"
    )

    parser.add_argument(
        "--weight_bits",
        type=int,
        default=WEIGHT_BITS
    )

    parser.add_argument(
        "--activation_bits",
        type=int,
        default=ACTIVATION_BITS
    )

    parser.add_argument(
        "--calibration_batches",
        type=int,
        default=10,
        help="Number of validation batches used for calibration"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=2
    )

    parser.add_argument(
        "--output",
        type=str,
        default="ptq_model.pt",
        help="Where to save the PTQ checkpoint"
    )

    args = parser.parse_args()

    # Select GPU when available; otherwise use CPU.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # -----------------------------------------------------
    # Load the original FP32 checkpoint
    # -----------------------------------------------------

    print("\nLoading FP32 checkpoint...")

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device
    )

    # Get the original training configuration.
    config = checkpoint.get("config", {})

    # Use the same dropout setting as training.
    dropout = config.get("do", 0.2)

    # Create the  MobileNetV2 architecture.
    model = mobilenet(do=dropout).to(device)

    # Load the trained FP32 weights
    model.load_state_dict(checkpoint["model_state"])

    model.eval()

    print("FP32 checkpoint loaded successfully.")

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    batch_size = config.get("batch_size", 128)

    train_loader, val_loader, test_loader = get_loaders(
        batch_size=batch_size,
        data_dir=args.data_dir,
        num_workers=args.num_workers
    )

    criterion = nn.CrossEntropyLoss()

    # -----------------------------------------------------
    # Evaluate original FP32 model
    # -----------------------------------------------------

    print("\nEvaluating original FP32 model...")

    fp32_val_loss, fp32_val_acc = evaluate(
        model,
        val_loader,
        criterion,
        device
    )

    fp32_test_loss, fp32_test_acc = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print("\nOriginal FP32 results:")
    print(f"Validation accuracy: {fp32_val_acc:.2f}%")
    print(f"Test accuracy:       {fp32_test_acc:.2f}%")

    # -----------------------------------------------------
    # Step 1: Calibrate activation ranges
    # -----------------------------------------------------

    print("\nStep 1: Calibrating activations...")

    activation_ranges = calibrate_activations(
        model,
        val_loader,
        device,
        args.calibration_batches
    )

    # -----------------------------------------------------
    # Step 2: Calculate activation quantization parameters
    # -----------------------------------------------------

    print("\nStep 2: Calculating activation scales and zero-points...")

    activation_parameters = calculate_activation_parameters(
        activation_ranges,
        args.activation_bits
    )

    # -----------------------------------------------------
    # Step 3: Quantize model weights
    # -----------------------------------------------------

    print("\nStep 3: Quantizing model weights...")

    quantize_model_weights( model,args.weight_bits)

    # -----------------------------------------------------
    # Step 4: Apply activation quantization
    # -----------------------------------------------------

    print("\nStep 4: Applying activation quantization...")

    activation_hooks = apply_activation_quantization(
        model,
        activation_parameters,
        args.activation_bits
    )

    # -----------------------------------------------------
    # Step 5: Evaluate PTQ model
    # -----------------------------------------------------

    print("\nStep 5: Evaluating PTQ model...")

    ptq_val_loss, ptq_val_acc = evaluate(
        model,
        val_loader,
        criterion,
        device
    )

    ptq_test_loss, ptq_test_acc = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print("\n========== PTQ RESULTS ==========")

    print("\nOriginal FP32 model:")
    print(f"Validation accuracy: {fp32_val_acc:.2f}%")
    print(f"Test accuracy:       {fp32_test_acc:.2f}%")

    print("\nQuantized PTQ model:")
    print(f"Validation accuracy: {ptq_val_acc:.2f}%")
    print(f"Test accuracy:       {ptq_test_acc:.2f}%")

    print("\nAccuracy difference:")
    print(
        f"Validation: {fp32_val_acc - ptq_val_acc:.2f} percentage points"
    )
    print(
        f"Test:       {fp32_test_acc - ptq_test_acc:.2f} percentage points"
    )

    # -----------------------------------------------------
    # Step 6: Save PTQ checkpoint
    # -----------------------------------------------------

    print("\nStep 6: Saving PTQ checkpoint...")

    # Remove hooks before saving. The hooks are registered at runtime
    # and are not stored in the model's state_dict. - actual bits will be saved at getFit.py
    for handle in activation_hooks:
        handle.remove()

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "weight_bits": args.weight_bits,
            "activation_bits": args.activation_bits,
            "activation_parameters": activation_parameters,
            "fp32_val_acc": fp32_val_acc,
            "fp32_test_acc": fp32_test_acc,
            "ptq_val_acc": ptq_val_acc,
            "ptq_test_acc": ptq_test_acc
        },
        args.output
    )

    print(f"PTQ checkpoint saved to: {args.output}")


if __name__ == "__main__":
    main()