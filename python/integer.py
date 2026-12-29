"""The integer arithmetic of the chip that came from openllm-clash: rounding, saturation, the conversion to INT8, the
square root of the norms and the exponential, bit for bit as its hardware computes them.

Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), python/integer.py, under the MIT licence
(Copyright (c) 2025-2026 Christophe Alexandre): only what this project uses, with what it uses itself. Changed here:
the class keeps only those steps and their tables (no weights of Qwen3-1.7B, no constructor: python/encoder.py and
python/language.py load their own), and the tables of SiLU and of the rotation are left out, as this project has its own.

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


class Integer:
    """The steps shared by the integer models of the stages. A subclass sets device, exact (steps computed without
    rounding inside), saturated (counts of saturated values) and norms, then calls tables()."""

    def tables(self):
        d = self.device
        steps = torch.arange(257, dtype=torch.float64, device=d) / 256
        self.rsqrt = torch.stack([rounded(2 ** 17 / (1 + steps).sqrt()),        # 1 to 2
                                  rounded(2 ** 17 / (2 + 2 * steps).sqrt())])   # 2 to 4
        self.exp2 = rounded(2.0 ** (20 - steps))
        # All results of exponential() up to a distance of 16, where it has long reached 0.
        self.exp_table = self.exponential(torch.arange(2 ** 20, device=d)).double()
        assert self.exp_table[-1] == 0

    # --- steps -----------------------------------------------------------------------------------

    def quantise(self, x, bits=16):
        """x (S16.16) -> INT8, scale mantissa and exponent: x is about q * mantissa / 2**exponent."""
        peak = x.abs().amax(-1, keepdim=True).clamp_min(4)
        exponent = bits + 7 - bit_length(peak)

        def mantissa(e):
            return ((peak << (e + 16)) + (127 << 15)) // (127 << 16)
        exponent = exponent - (mantissa(exponent) >= 2 ** bits).long()
        m = mantissa(exponent)
        if "quantise" in self.exact:
            return rounded(x.double() * 127 / peak).clamp(-127, 127), m, exponent
        reciprocal = 2 ** (bits + 15) // m
        return shift(x * reciprocal, bits + 15 - exponent).clamp(-127, 127), m, exponent

    def rmsnorm(self, x, name):
        weight, n = self.norms[name], x.shape[-1]
        log_n = n.bit_length() - 1
        if "rmsnorm" in self.exact:
            v = x.double() / 2 ** 16
            v = v / (v.square().mean(-1, keepdim=True) + 1e-6).sqrt() * weight / 2 ** 20
            return rounded(v * 2 ** 16)
        total = ((x * x + 512) >> 10).sum(-1, keepdim=True) + round(1e-6 * n * 2 ** 22)  # U42.22
        length = bit_length(total)
        exponent = length - 22 - log_n             # mean square = fraction (0.5 to 1) * 2**exponent
        odd = exponent & 1
        top = shift_down(total, length - 19)       # leading one, 8 index bits, 10 interpolation bits
        index, rest = (top >> 10) & 255, top & 1023
        table = self.rsqrt[1 - odd, index]
        following = self.rsqrt[1 - odd, index + 1]
        y = table - (((table - following) * rest + 512) >> 10)
        half = (exponent - 2 + odd) >> 1
        unit = saturate(shift(x * y, 8 + half), 32)                                    # S7.25
        return saturate(shift(unit * weight, 29), 32, self.saturated, "norm")          # S16.16

    def exponential(self, distance):
        """exp(-distance), S16.16 -> U1.f, by table and interpolation."""
        power = shift(distance * 94548, 14)                                            # log2(e), 18 bits
        index, rest = (power >> 10) & 255, power & 1023
        a, b = self.exp2[index], self.exp2[index + 1]
        return shift(a - (((a - b) * rest + 512) >> 10), 20 - EXP_FRACTION + (power >> 18))


def shift_down(x, bits):
    """Shift without rounding, for picking the leading bits."""
    return torch.where(bits > 0, x >> bits.clamp_min(0), x << (-bits).clamp_min(0))
