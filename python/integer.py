"""The rounding rules of the chip's integer arithmetic, which came from openllm-clash: rounding and saturation, bit for bit
as the hardware computes them.

Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), python/integer.py, under the MIT licence
(Copyright (c) 2025-2026 Christophe Alexandre): only what this project uses, with what it uses itself. Changed here:
only the functions are here; the steps that use them (the conversion to INT8, RMSNorm, the exponential) and their tables
are methods of the vision encoder's model in python/encoder.py, without the tables of SiLU and of the rotation, as this
project has its own.

Every tensor holds integers. A comment such as S16.16 gives the integer and fraction bits of the value they stand for.
Rounding is always "add half, shift right"; conversions saturate.
"""
import torch

KV_BITS = 11         # mantissa of the K and V scales; 5 exponent bits fill the 16-bit word
EXP_FRACTION = 17    # fraction bits of the softmax exponentials


def shift(x, bits):
    """x / 2**bits, rounded half up. Negative `bits` shift left."""
    if isinstance(bits, int):
        return (x + (1 << bits - 1)) >> bits if bits > 0 else x << -bits
    right = bits.clamp(0, 62)
    half = torch.where(right > 0, 1 << (right - 1).clamp_min(0), 0)
    return torch.where(bits > 0, (x + half) >> right, x << (-bits).clamp(0, 62))


def saturate(x, bits, counts=None, name=""):
    top = 2 ** (bits - 1)
    if counts is not None:
        counts[name] = counts.get(name, 0) + ((x >= top) | (x < -top)).sum()
    return x.clamp(-top, top - 1)


def bit_length(x):
    return torch.frexp(x.double())[1].long()


def rounded(x):
    return (x + 0.5).floor().long()


def shift_down(x, bits):
    """Shift without rounding, for picking the leading bits."""
    return torch.where(bits > 0, x >> bits.clamp_min(0), x << (-bits).clamp_min(0))
