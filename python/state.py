"""The state of the linear attention in plain integers, exactly as the state unit in haskell/ calculates it.

A table has 128 rows (one for each element of the key) of 128 values (one for each element of V). A row shares one
exponent: value = m / 2^e, with m in 16 bits. All rules are in doc/state-unit.md.
"""

import torch

FRACTION = 22          # of the factors that make the new values
EXPONENT_MAX = 47      # of an empty row
FAR = 100              # exponent of a factor that is zero


def length(x: torch.Tensor) -> torch.Tensor:
    """Bits of x without its sign: -2^length <= x < 2^length. For less than 53 bits."""
    return torch.frexp(torch.where(x < 0, ~x, x).double())[1].long()


def down(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Shift right by n, which may be negative; the rest is cut off."""
    return (x << (-n).clamp(0, 63)) >> n.clamp(0, 63)


def rounded(x: torch.Tensor, n: torch.Tensor, bits: int) -> torch.Tensor:
    """round(x / 2^n), clipped to a signed number of so many bits."""
    top = 1 << (bits - 1)
    return ((((x << 1) >> n.clamp(0, 63)) + 1) >> 1).clamp(-top, top - 1)


def factor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A positive number as mantissa / 2^exponent, the mantissa in 17 bits."""
    mantissa, exponent = torch.frexp(x.double())
    mantissa = (mantissa * 2**17).round().long().clamp(max=2**17 - 1)
    exponent = 17 - exponent.long()
    return mantissa, torch.where(mantissa == 0, FAR, exponent)


class Table:
    """Any number of tables at once: m is (tables, 128, 128); exponents and lengths of the rows are (tables, 128)."""

    def __init__(self, tables: int, device) -> None:
        self.m = torch.zeros(tables, 128, 128, dtype=torch.long, device=device)
        self.e = torch.full((tables, 128), EXPONENT_MAX, device=device)
        self.length = torch.zeros(tables, 128, dtype=torch.long, device=device)

    def sums(self, vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """INT8 vector times table, in units of 1 / 2^(lowest + 16)."""
        lowest = self.e.amin(-1, keepdim=True)
        factors = down(vector << 16, self.e - lowest)
        # Less than 2^47, so floating point with 53 bits is exact.
        return (factors.double()[..., None, :] @ self.m.double())[..., 0, :].long(), lowest

    def combined(self, sums, lowest, b, v, a) -> tuple[torch.Tensor, torch.Tensor]:
        """v a - sums b, wide, and its exponent."""
        (bm, be), (am, ae) = b, a
        size = length(sums).amax(-1, keepdim=True)
        fine = lowest + 16 + be
        exponent = torch.minimum(ae + 9, fine - (size - 26).clamp(min=0))
        return v * down(am, ae - exponent) - rounded(sums, fine - exponent, 27) * bm, exponent

    def update(self, k: torch.Tensor, v: torch.Tensor, a, b, d: torch.Tensor) -> None:
        """k and v are INT8; a and b are (mantissa, exponent); d is the decay with 17 fraction bits."""
        wide, exponent = self.combined(*self.sums(k), b, v, a)
        size = length(wide).amax(-1, keepdim=True)
        drop = (size - 17).clamp(min=0)
        change, ec, size = rounded(wide, drop, 18), exponent - drop, size.clamp(11, 17)
        # The largest value that a row can have now, a little too large, gives its new exponent.
        old, new = self.e + 17 - self.length, ec - size + 10
        unit = torch.minimum(old, new)
        bound = down(d.expand_as(old), old - unit) + down(k.abs() << 10, new - unit) + 2
        bound = bound + (bound >> 13) + 1
        e = torch.minimum(15 - length(bound) + unit, self.e + 3).clamp(-40, EXPONENT_MAX)
        keep = down(d << 5, self.e - e)
        add = down(k, ec - e - FRACTION)
        m = (self.m * keep[..., None] + add[..., None] * change[..., None, :] + (1 << (FRACTION - 1))) >> FRACTION
        if m.device.type == "cpu":  # each check would make a GPU wait
            assert m.abs().max() < 2**15 and add.abs().max() < 2**26 and keep.max() < 2**26
        self.m, self.e, self.length = m, e, length(m).amax(-1)

    def read(self, q: torch.Tensor, n) -> torch.Tensor:
        """q times table times n, with 16 fraction bits."""
        zero = torch.zeros_like(q)
        far = (zero[..., :1], torch.full_like(zero[..., :1], FAR))
        wide, exponent = self.combined(*self.sums(q), n, zero, far)
        return rounded(-wide, exponent - 16, 32)


def integers(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8 with one scale per vector."""
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-9) / 127
    return (x.float() / scale).round().long(), scale


def reciprocal_length(x: torch.Tensor) -> torch.Tensor:
    squares = (x * x).sum(-1, keepdim=True).double()
    return torch.where(squares > 0, squares.clamp(min=1) ** -0.5, 0)


def token(query, key, value, beta, decay) -> dict:
    """What the unit gets for one token: from Q, K, V, beta and the decay of each table."""
    (q, _), (k, _), (v, scale) = integers(query), integers(key), integers(value)
    beta, decay, nk = beta[..., None].double(), decay[..., None].double(), reciprocal_length(k)
    return {"q": q, "k": k, "v": v, "a": factor(scale.double() * beta * nk), "b": factor(decay * beta * nk * nk),
            "d": (decay * 2**17).round().long().clamp(max=2**17), "n": factor(reciprocal_length(q) * 128**-0.5)}


def step(table: Table, t: dict) -> torch.Tensor:
    table.update(t["k"], t["v"], t["a"], t["b"], t["d"])
    return table.read(t["q"], t["n"])
