"""Write test vectors for the vector unit as the language part uses it, from the plain integers of language.py.

Numbers are written as text, one line for each field, in the formats of doc/language.md.
"""

import argparse
from pathlib import Path

import torch

from encoder_vectors import LARGEST, written
from integer import KV_BITS, rounded, saturate, shift
from language import LIMIT, STATE_EXTRA, TOLD, Language

KINDS = ("silu", "sigmoid", "softplus")


def bare() -> Language:
    """Only the arithmetic, without a model."""
    language = Language.__new__(Language)
    language.device, language.exact, language.saturated, language.norms = "cpu", set(), {}, {}
    language.tables()
    return language


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("haskell/test/vectors/language.txt"))
    arguments = parser.parse_args()
    generator, language, cases = torch.Generator().manual_seed(3), bare(), {}

    def noise(*shape) -> torch.Tensor:
        return torch.randn(*shape, dtype=torch.float64, generator=generator)

    def whole(x: torch.Tensor) -> torch.Tensor:
        return rounded(x * 2**16).clamp(-LARGEST - 1, LARGEST)

    # Every step of the tables, with a random rest, both ends, and values far beyond them.
    steps = torch.arange(-LIMIT * 32, LIMIT * 32 + 1, dtype=torch.int64) << 11  # the finest steps, 1/32
    rests = torch.randint(0, 2048, steps.shape, generator=generator)
    edges = torch.tensor([-LARGEST - 1, -(LIMIT << 16) - 1, -(LIMIT << 16), (LIMIT << 16) - 1, LIMIT << 16, LARGEST, 0, 1, -1])
    x = torch.cat((steps, steps + rests, edges, whole(noise(400) * 6)))
    x = torch.cat((x, x[: (-len(x)) % 4]))  # whole groups of four
    for kind in KINDS:
        cases[kind] = {"x": x, "y": language.function(x, kind)}

    # A function of one vector times another: SiLU(gate) * up, sigmoid(gate) * attention, SiLU(z) * norm. Some products are clipped.
    for kind in KINDS:
        values, other = whole(noise(1024) * 4), whole(noise(1024) * torch.logspace(-3, 4, 1024, dtype=torch.float64))
        values[:8], other[:8] = LARGEST, torch.tensor([LARGEST, -LARGEST - 1, 2**20, -(2**20), 1, -1, 0, 2**16])
        cases[f"gated {kind}"] = {"x": values, "other": other, "y": saturate(shift(language.function(values, kind) * other, 16), 32)}

    # Norms: 2,560 values told 2,048; heads of 256 and 128; the results of the state unit with 8 more fraction bits, whose small
    # constant comes in as one more measured group.
    for size, count, extra, scale in ((2560, 3, 0, 1.0), (256, 8, 0, 3.0), (128, 8, STATE_EXTRA, 0.002), (128, 4, STATE_EXTRA, 1e-5)):
        weight = rounded((noise(size).abs() + 0.2) * (size / TOLD.get(size, size)) ** 0.5 * 2**20)
        language.norms["given"] = weight
        values = rounded(noise(count, size) * torch.logspace(-1, 1, count, dtype=torch.float64)[:, None] * scale * 2 ** (16 + extra))
        cases[f"norm of {size}" + (f", {extra} more fraction bits, scale {scale}" if extra else "")] = {
            "size": torch.tensor(TOLD.get(size, size)), "constant": torch.tensor(Language.constant_group(TOLD.get(size, size), extra)),
            "x": values, "weight": weight, "y": language.rmsnorm(values, "given", extra)}
    written(arguments.output, cases)
    written(arguments.output.with_name("language-attention.txt"), causal(language, noise, whole))
    written(arguments.output.with_name("language-converter.txt"), squares(language, noise, whole))


def squares(language: Language, noise, whole) -> dict[str, dict]:
    """q and k of linear attention to INT8 in heads of 128, as in factors, with the sum of the squares of each head for |q| and |k|."""
    cases = {}
    for name, x in (("heads of 128", whole(noise(48, 128) * torch.logspace(-4, 3, 48, dtype=torch.float64)[:, None])),
                    ("heads of 128, extreme", torch.tensor([[LARGEST] * 128, [-LARGEST - 1] * 128, [0] * 128, [1] + [0] * 127]))):
        q, m, e = language.quantise(x[:, None])  # each head with a scale and an exponent of its own, as in factors
        cases[name] = {"size": torch.tensor(128), "blocks": torch.tensor(1), "short": torch.tensor(0), "x": x, "q": q, "m": m, "e": e,
                       "squares": (q * q).sum(-1)}
    return cases


def causal(language: Language, noise, whole) -> dict[str, dict]:
    """Causal attention as in attention_layer: the four query heads of one K and V head, at one position, look at the positions up to
    their own. Each case is one such round, with K and V of only those positions, and the results of attend_all for the whole list."""
    length, cases = 41, {}
    scale = torch.linspace(0.3, 3, length, dtype=torch.float64)[:, None, None]
    queries = noise(length, 4, 256) * scale
    keys = noise(length, 1, 256) * scale
    keys[30] = queries[30:31].sum(1) * 2  # a key that wins from position 30 on
    q = language.quantise(whole(queries))
    k, v = language.quantise(whole(keys), KV_BITS), language.quantise(whole(noise(length, 1, 256) * scale * 20), KV_BITS)
    out = language.attend_all(q, *([part.expand(-1, 4, -1) for part in x] for x in (k, v)), causal=True)  # positions, 4, 256
    for p in (0, 1, 2, 3, 4, 6, 29, 30, 40):
        case = {"y": out[p].flatten()}
        for letter, (integers, mantissa, exponent) in zip("qkv", (q, k, v), strict=True):
            if letter == "q":
                case |= {"q": integers[p], "qm": mantissa[p], "qe": exponent[p]}
            else:
                case |= {letter: integers[:p + 1], letter + "m": mantissa[:p + 1], letter + "e": exponent[:p + 1]}
        cases[f"position {p}"] = case
    return cases


if __name__ == "__main__":
    main()
