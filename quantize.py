"""
Part 1: quantize / dequantize helpers (symmetric quant for  weights, asymmetric for  activations)
Part 2: bit packing -> N-bit integers stored N bits each in a uint8 tensor
Part 3: PackedConv2d / PackedLinear -> layers that keep ONLY the packed integers
        (plus one FP32 scale) in memory and dequantize during runtime in forward()
Part 4: memory accounting that counts the real bytes of the tensors held in memory
Part 5: activation-memory measurement (hooks, batch size 1)
Part 6: loading a packed checkpoint back into a model
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Part 1. Symmetric quant for  weights, Asymmetric for  activations
# =========================================================

def quantize_tensor(x, bits=8):
    """
    Convert decimal numbers into lower-bit integer numbers.
    x    = original tensor (weights)
    bits = how many bits we want to use
    """

    # Find the largest absolute value in the tensor.
    max_value = x.abs().max()

    # Find the largest positive integer we can represent.
    qmax = (2 ** (bits - 1)) - 1

    # Calculate scale and clamp it.
    scale = max_value / qmax
    scale = torch.clamp(scale, min=1e-8)

    # Produces integer-like values.
    q = torch.round(x / scale)

    # Clamp to the allowed integer range.
    q = torch.clamp(q, -qmax, qmax)

    return q, scale


def dequantize_tensor(q, scale):
    """
    Convert the integer values back into approximate decimals.
    """
    # Multiply each integer by the scale to recover its approximate value.
    return q * scale


def quantize_activation(x, bits=8):
    """
    Convert activation values into lower-bit integer values
    using asymmetric quantization.

    x    = activation tensor
    bits = number of bits (8, 4, 2, etc.)
    """

    # Find the smallest activation value.
    x_min = x.detach().min()

    # Find the largest activation value.
    x_max = x.detach().max()

    # Find the largest integer we can represent.
    qmax = (2 ** bits) - 1

    # Calculate scale.
    scale = (x_max - x_min) / qmax
    scale = torch.clamp(scale, min=1e-8)

    # Calculate zero point (Z).
    zero_point = torch.round(-x_min / scale)

    # Make sure the zero point is inside the allowed range.
    zero_point = torch.clamp(zero_point, 0, qmax)

    # Convert decimal activation values into integer values.
    q = torch.round(x / scale + zero_point)

    # Keep values inside the allowed integer range.
    q = torch.clamp(q, 0, qmax)

    return q, scale, zero_point


def dequantize_activation(q, scale, zero_point):
    """
    Convert quantized activation values back into approximate decimals.
    """
    return scale * (q - zero_point)


# =========================================================
# Part 2. Bit packing
# =========================================================

def pack_bits(values, bits):
    """
    Pack unsigned integers (each < 2**bits) into a flat uint8 tensor.

    Example, bits=4: two values share one byte. bits=2: four values per byte.
    Any width from 1 to 8 works (e.g. 3 bits -> 8 values in 3 bytes).

    values : integer tensor with entries in [0, 2**bits - 1]
    returns: uint8 tensor of length ceil(numel * bits / 8)
    """

    v = values.flatten().to(torch.int32)

    # Break every value into its individual bits (least-significant bit first).
    shifts = torch.arange(bits, device=v.device, dtype=torch.int32)
    bit_matrix = (v.unsqueeze(1) >> shifts) & 1            # shape (N, bits)

    # Lay all bits end to end, pad with zeros to a whole number of bytes.
    flat = bit_matrix.flatten()
    pad = (-flat.numel()) % 8
    if pad:
        flat = F.pad(flat, (0, pad))

    # Every group of 8 bits becomes one byte.
    byte_weights = (1 << torch.arange(8, device=v.device, dtype=torch.int32))
    packed = (flat.view(-1, 8) * byte_weights).sum(dim=1)
    return packed.to(torch.uint8)


def unpack_bits(packed, bits, numel):
    """Inverse of pack_bits: uint8 tensor -> int32 tensor of length numel."""

    shifts8 = torch.arange(8, device=packed.device, dtype=torch.int32)
    flat = (packed.to(torch.int32).unsqueeze(1) >> shifts8) & 1
    flat = flat.flatten()[: numel * bits]                  # drop padding bits

    shifts = torch.arange(bits, device=packed.device, dtype=torch.int32)
    return (flat.view(numel, bits) << shifts).sum(dim=1)


def quantize_to_storage(weight, bits):
    #Quantize an FP32 weight tensor and pack it.

    if not 2 <= bits <= 8:
        raise ValueError("weight bits must be between 2 and 8")

    q, scale = quantize_tensor(weight.detach().float(), bits)
    qmax = (2 ** (bits - 1)) - 1
    unsigned = (q + qmax).to(torch.int32)
    return pack_bits(unsigned, bits), scale.reshape(()).float()


def dequantize_from_storage(packed, scale, bits, shape):
    #Unpack the stored integers and rebuild the FP32 weight tensor

    numel = math.prod(shape)
    qmax = (2 ** (bits - 1)) - 1
    q = unpack_bits(packed, bits, numel).float() - qmax
    return (q * scale).view(shape)


# =========================================================
# Part 3. Layers that really hold packed weights
# =========================================================

class PackedConv2d(nn.Module):
    """
    Conv2d that stores its weight as packed N-bit integers + one FP32 scale.

    The FP32 weight does not exist in memory between calls. It is rebuilt
    for one layer at a time inside forward() and freed right after.
    """

    def __init__(self, conv, bits):
        super().__init__()
        assert conv.padding_mode == "zeros", "only zero padding is supported"

        packed, scale = quantize_to_storage(conv.weight.data, bits)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("weight_scale", scale)

        self.bits = bits
        self.weight_shape = tuple(conv.weight.shape)
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.data.clone())
        else:
            self.register_parameter("bias", None)

    def dequantized_weight(self):
        return dequantize_from_storage( self.packed_weight, self.weight_scale, self.bits, self.weight_shape)

    def forward(self, x):
        return F.conv2d(x, self.dequantized_weight(), self.bias, self.stride, self.padding, self.dilation, self.groups)


class PackedLinear(nn.Module):
    #Linear layer with packed N-bit weights

    def __init__(self, linear, bits):
        super().__init__()

        packed, scale = quantize_to_storage(linear.weight.data, bits)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("weight_scale", scale)

        self.bits = bits
        self.weight_shape = tuple(linear.weight.shape)

        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.data.clone())
        else:
            self.register_parameter("bias", None)

    def dequantized_weight(self):
        return dequantize_from_storage(
            self.packed_weight, self.weight_scale, self.bits, self.weight_shape
        )

    def forward(self, x):
        return F.linear(x, self.dequantized_weight(), self.bias)


def pack_model_weights(model, bits):
    #Replace every Conv2d / Linear in the model by a packed version, in place.
    #The original FP32 weight tensors are dropped. Returns the layer count.

    count = 0
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(model, name, PackedConv2d(child, bits))
            count += 1
        elif isinstance(child, nn.Linear):
            setattr(model, name, PackedLinear(child, bits))
            count += 1
        else:
            count += pack_model_weights(child, bits)
    return count


# =========================================================
# Part 4. Real in-memory size accounting
# =========================================================

def tensor_bytes(t):
    """Bytes actually occupied by a tensor's data."""
    return t.numel() * t.element_size()


def memory_report(model):
    """
    Sums the bytes of every tensor the model keeps in memory
    (parameters AND buffers).

    weights_bytes : conv/linear weights (FP32, or packed uint8 when packed)
    scale_bytes   : per-layer weight scales (metadata of the packed layers)
    other_bytes   : biases, BatchNorm weights/stats, etc
    """

    r = {"weights_bytes": 0, "scale_bytes": 0, "other_bytes": 0}

    for m in model.modules():
        if isinstance(m, (PackedConv2d, PackedLinear)):
            r["weights_bytes"] += tensor_bytes(m.packed_weight)
            r["scale_bytes"] += tensor_bytes(m.weight_scale)
            if m.bias is not None:
                r["other_bytes"] += tensor_bytes(m.bias)
        elif isinstance(m, (nn.Conv2d, nn.Linear)):
            r["weights_bytes"] += tensor_bytes(m.weight)
            if m.bias is not None:
                r["other_bytes"] += tensor_bytes(m.bias)
        else:
            for t in list(m.parameters(recurse=False)) + list(m.buffers(recurse=False)):
                r["other_bytes"] += tensor_bytes(t)

    r["total_bytes"] = r["weights_bytes"] + r["scale_bytes"] + r["other_bytes"]
    return r


def layer_table(model):
    """One row per packed layer: name, shape, bits, params, stored bytes, scale."""

    rows = []
    for name, m in model.named_modules():
        if isinstance(m, (PackedConv2d, PackedLinear)):
            n = math.prod(m.weight_shape)
            rows.append([name, "x".join(map(str, m.weight_shape)), m.bits, n, tensor_bytes(m.packed_weight), n * 4, float(m.weight_scale)])
    return rows


def largest_layer_dequant_bytes(model):
    """Temporary FP32 weight built for the biggest layer during forward()."""

    sizes = [math.prod(m.weight_shape) * 4 for m in model.modules()
             if isinstance(m, (PackedConv2d, PackedLinear))]
    return max(sizes) if sizes else 0


# =========================================================
# Part 5. Activation memory measurement
# =========================================================

@torch.no_grad()
def measure_activation_memory(model, activation_bits, quantized_layer_names, device, input_shape=(1, 3, 32, 32)):
    """
    Measure activation memory for ONE image (batch size 1) with forward hooks.

    Tensors counted:
      quantized : the output of every ReLU6 that has an activation quantizer -> stored with `activation_bits` bits
      kept FP32 : outputs that are NOT quantized: BatchNorm outputs not followed by a ReLU6 (linear bottleneck / projection),
                  residual sums, and the final Linear output
    """

    model.eval()

    # A BatchNorm directly followed by ReLU6 is fused with it: only the
    # ReLU6 output is stored, so that BN output is not counted separately.
    fused_bn = set()
    for m in model.modules():
        if isinstance(m, nn.Sequential):
            kids = list(m.children())
            for i in range(len(kids) - 1):
                if isinstance(kids[i], nn.BatchNorm2d) and isinstance(kids[i + 1], nn.ReLU6):
                    fused_bn.add(id(kids[i]))

    quant_elems, kept_elems = [], []

    def add_to(target):
        def hook(module, inputs, output):
            target.append(output.numel())
        return hook

    handles = []
    for name, m in model.named_modules():
        if isinstance(m, nn.ReLU6) and name in quantized_layer_names:
            handles.append(m.register_forward_hook(add_to(quant_elems)))
        elif isinstance(m, nn.BatchNorm2d) and id(m) not in fused_bn:
            handles.append(m.register_forward_hook(add_to(kept_elems)))
        elif isinstance(m, (nn.Linear, PackedLinear)):
            handles.append(m.register_forward_hook(add_to(kept_elems)))
        elif getattr(m, "use_res_connect", False):         # residual sum
            handles.append(m.register_forward_hook(add_to(kept_elems)))

    model(torch.zeros(*input_shape, device=device))
    for h in handles:
        h.remove()

    q_total, k_total = sum(quant_elems), sum(kept_elems)
    metadata = len(quant_elems) * 8

    fp32_bytes = (q_total + k_total) * 4
    packed_q_bytes = math.ceil(q_total * activation_bits / 8)
    compressed_bytes = packed_q_bytes + k_total * 4 + metadata

# return a json object with all details
    return {
        "quantized_elements": q_total,
        "kept_fp32_elements": k_total,
        "fp32_bytes": fp32_bytes,
        "compressed_bytes": compressed_bytes,
        "metadata_bytes": metadata,
        "ratio_total": fp32_bytes / compressed_bytes,
        "ratio_quantized_only": (q_total * 4) / (packed_q_bytes + metadata),
    }


# =========================================================
# Part 6. Loading a packed checkpoint
# =========================================================

def load_packed_model(path, device):
    """
    Rebuild a MobileNetV2 whose conv/linear layers are packed, then fill it
    from the saved packed checkpoint. Returns (model, checkpoint_dict).
    """

    from model import mobilenet

    ckpt = torch.load(path, map_location=device)
    model = mobilenet(do=ckpt["config"].get("do", 0.2))
    pack_model_weights(model, ckpt["weight_bits"])   # creates buffers of the right shape
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt