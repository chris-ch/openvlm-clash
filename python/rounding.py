"""The rounding that came from openllm-clash: 4-bit weights in groups, GPTQ, and simulated INT8.

Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), under the MIT licence (Copyright (c) 2025-2026
Christophe Alexandre): only the functions this project uses, with what they use themselves, unchanged.
  - search_scale, quantize_groups, encode_scales: python/quantize.py
  - STAGES, inverse_factor, gptq: python/gptq.py
  - round_blocks, attention, RoundingCache, prepare_cache, enable: python/int8.py

Weights: each row is split into groups of `group` consecutive weights that share one unsigned scale, weight = integer *
scale, with integers from -8 to 7 (-7 to 7 for the "max" method). GPTQ rounds a matrix one column at a time and adjusts
the columns still to come so that the layer's output on the calibration examples changes as little as possible.

INT8: values are rounded to integers from -127 to 127 times a scale, then used as floats.
"""
import torch
from transformers import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def search_scale(w, importance=None):
    """The scale per group (last dimension) with the least squared rounding error.

    Smaller scales clip the largest weights but round the others more finely. `importance`
    weighs the error of each column.
    """
    largest = w.abs().amax(-1, keepdim=True).clamp_min(1e-9)
    best_error = torch.full_like(largest, torch.inf)
    best_scale = largest / 7
    for divisor in torch.linspace(7, 14, 36).tolist():
        scale = largest / divisor
        error = ((w / scale).round().clamp(-8, 7) * scale - w).square()
        if importance is not None:
            error = error * importance
        error = error.sum(-1, keepdim=True)
        better = error < best_error
        best_error = torch.where(better, error, best_error)
        best_scale = torch.where(better, scale, best_scale)
    return best_scale


def quantize_groups(weight, group, method):
    """Return (integers, scales) for a matrix; scales has one column per group."""
    rows, columns = weight.shape
    w = weight.float().view(rows, columns // group, group)
    if method == "max":
        scale, lowest = w.abs().amax(-1, keepdim=True).clamp_min(1e-9) / 7, -7
    else:
        scale, lowest = search_scale(w), -8
    return (w / scale).round().clamp(lowest, 7).view(rows, columns), scale[..., 0]


def encode_scales(scales, kind):
    """Round the scales of one matrix to 8 bits; openllm-clash's python/sweep_scales.py describes the encodings."""
    top = scales.max()
    if kind == "exact":
        return scales
    if kind == "linear":
        unit = 2.0 ** torch.ceil(torch.log2(top / 255))
        return (scales / unit).round().clamp(1, 255) * unit
    if kind == "linear-free":
        unit = top / 255
        return (scales / unit).round().clamp(1, 255) * unit
    exponent_bits, mantissa_bits = map(int, kind.removeprefix("float-").split("."))
    steps = 2 ** mantissa_bits
    exponent = torch.floor(torch.log2(scales))
    value = (scales / 2 ** exponent * steps).round() / steps * 2 ** exponent
    highest = torch.floor(torch.log2(value.max()))
    lowest = highest - 2 ** exponent_bits + 1
    return value.clamp_min(2.0 ** lowest)


# Matrices in one entry see the same input. Each entry is calibrated with the earlier ones
# already quantized.
STAGES = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def inverse_factor(hessian, damping):
    """Upper Cholesky factor of the inverse Hessian, and the Hessian's diagonal."""
    diagonal = hessian.diagonal().clone()
    damped = hessian.clone()
    damped.diagonal().add_(damping * diagonal.mean())
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(damped))
    return torch.linalg.cholesky(inverse, upper=True), diagonal


def gptq(weight, factor, importance, group):
    """Quantize one matrix. Returns (integers, scales)."""
    w = weight.float().clone()
    columns = w.shape[1]
    block = max(128, group)
    integers = torch.empty_like(w)
    scales = []
    for start in range(0, columns, block):
        end = min(start + block, columns)
        part = w[:, start:end]
        errors = torch.empty_like(part)
        local = factor[start:end, start:end]
        for i in range(end - start):
            if i % group == 0:
                scale = search_scale(part[:, i:i + group], importance[start + i:start + i + group])
                scales.append(scale)
            column = part[:, i]
            q = (column / scale[:, 0]).round().clamp(-8, 7)
            integers[:, start + i] = q
            error = (column - q * scale[:, 0]) / local[i, i]
            errors[:, i] = error
            part[:, i:] -= error[:, None] * local[i, i:][None]
        w[:, end:] -= errors @ factor[start:end, end:]
    return integers, torch.cat(scales, 1)


def round_blocks(x, block, bits=8):
    """One scale per `block` consecutive values of the last dimension; 0 means one per vector."""
    top = 2 ** (bits - 1) - 1
    blocks = x.float().unflatten(-1, (-1, block or x.shape[-1]))
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-9) / top
    return ((blocks / scale).round() * scale).flatten(-2).to(x.dtype)


def attention(module, query, key, value, mask, **kwargs):
    """Attention on rounded head vectors. Cached K and V were rounded when they were stored."""
    formats = module.int8
    if formats["queries"]:
        query = round_blocks(query, 0)
    if formats["kv"] and not formats["cached"]:
        key, value = round_blocks(key, 0), round_blocks(value, 0)
    return sdpa_attention_forward(module, query, key, value, mask, **kwargs)


ALL_ATTENTION_FUNCTIONS.register("int8", attention)
ALL_MASK_ATTENTION_FUNCTIONS.register("int8", sdpa_mask)  # without it, padding would be ignored


class RoundingCache(DynamicCache):
    """Rounds K and V once, when they are stored."""

    def update(self, key, value, *args, **kwargs):
        return super().update(round_blocks(key, 0), round_blocks(value, 0), *args, **kwargs)


def prepare_cache(module, args, kwargs):
    """Before each attention layer: make sure its cache, if any, rounds what it stores."""
    cache = kwargs.get("cache")
    module.int8["cached"] = cache is not None
    if module.int8["kv"] and type(cache) is DynamicCache:
        cache.__class__ = RoundingCache


def enable(model, activations=None, queries=False, kv=False, bits=8):
    """Switch the formats on. `activations` is the block size (0: whole vector, None: off).

    Returns a function that removes the hooks again; call it before enabling other formats.
    """
    hooks = []
    for layer in model.model.layers:
        layer.self_attn.int8 = dict(queries=queries, kv=kv, cached=False)
        hooks.append(layer.self_attn.register_forward_pre_hook(prepare_cache, with_kwargs=True))
    model.config._attn_implementation = "int8"
    if activations is not None:
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                hooks.append(module.register_forward_pre_hook(
                    lambda _, args: (round_blocks(args[0], activations, bits),)))
    return lambda: [hook.remove() for hook in hooks]
