"""Write test vectors for the vector unit of the image encoder, from the plain integers of encoder.py.

Numbers are written as text, one line for each field, all in the formats of doc/encoder.md.
"""

import argparse
from pathlib import Path

import torch

from encoder import GELU_LIMIT, WIDTH, Encoder
from integer import rounded, saturate, shift

LARGEST = 2**31 - 1


def bare() -> Encoder:
    """Only the arithmetic, without a model."""
    encoder = Encoder.__new__(Encoder)
    encoder.device, encoder.exact, encoder.saturated, encoder.norms, encoder.offsets = "cpu", set(), {}, {}, {}
    encoder.tables()
    return encoder


def norm(encoder: Encoder, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, generator) -> dict:
    """The vector also comes out of an addition first, which gives its mean."""
    encoder.norms["given"], encoder.offsets["given"] = torch.nn.functional.pad(weight, (0, WIDTH)), bias
    part = torch.randint(-(2**20), 2**20, x.shape, generator=generator)
    first = saturate(x - part, 32)
    x = saturate(first + part, 32)
    return {"first": first, "second": part, "sum": x, "mean": shift(x.sum(-1), 10), "weight": weight, "bias": bias,
            "normalised": encoder.layernorm(x, "given")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("haskell/test/vectors/encoder.txt"))
    parser.add_argument("--real", type=Path, default=Path("data/results/encoder-sample.pt"), help="values of the real model, from encoder.py")
    arguments = parser.parse_args()
    generator, encoder, cases = torch.Generator().manual_seed(2), bare(), {}

    def noise(*shape) -> torch.Tensor:
        return torch.randn(*shape, dtype=torch.float64, generator=generator)

    def whole(x: torch.Tensor) -> torch.Tensor:
        return rounded(x * 2**16).clamp(-LARGEST - 1, LARGEST)

    weight, bias = rounded(noise(WIDTH) * 2**20), whole(noise(WIDTH) * 3)
    cases["ordinary"] = norm(encoder, whole(noise(3, WIDTH) * torch.tensor([[1.0], [0.02], [300]]) + torch.tensor([[0.3], [-5], [2000]])), weight, bias, generator)
    single = torch.zeros(1, WIDTH, dtype=torch.int64)
    single[0, 77] = -LARGEST
    signs = torch.where(noise(1, WIDTH) > 0, LARGEST, -LARGEST - 1)
    lopsided = torch.full((1, WIDTH), LARGEST)  # far from its mean, further than 32 bits reach
    lopsided[0, :8] = -LARGEST - 1
    cases["extreme"] = norm(encoder, torch.cat((single, signs, lopsided, torch.zeros_like(single), torch.full_like(single, -12345))), weight * 40, bias * 2000, generator)
    grid = torch.arange(-GELU_LIMIT * 32 - 3, GELU_LIMIT * 32 + 3)[:, None] * 2048 + torch.tensor([0, 1, 1024, 2047])
    given = torch.cat((grid.flatten(), whole(noise(2000) * 3), torch.tensor([LARGEST, -LARGEST - 1, 0, -1])))
    cases["gelu"] = {"x": given, "y": encoder.gelu(given)}
    angle = torch.rand(32, dtype=torch.float64, generator=generator) * 100
    cos, sin = rounded(angle.cos() * 2**14), rounded(angle.sin() * 2**14)
    q = torch.cat((whole(noise(4, 1, 64) * 3), signs[None, :, :64]))
    cases["rotation"] = {"x": q, "cos": cos, "sin": sin, "y": encoder.turn(q, cos, sin)}
    if arguments.real.exists():
        sample = torch.load(arguments.real)
        cases["real"] = norm(encoder, sample["x"], sample["weight"], sample["bias"], generator)
        cases["real gelu"] = {"x": sample["gelu"], "y": encoder.gelu(sample["gelu"])}
    text = []
    for name, case in cases.items():
        text += [f"name {name}: 0", *(f"{field}: " + " ".join(map(str, x.flatten().tolist())) for field, x in case.items()), ""]
    arguments.output.write_text("\n".join(text))
    print(f"{arguments.output}: {', '.join(cases)}; {arguments.output.stat().st_size / 1e6:.1f} MB; values that overflow, on purpose: "
          f"{ {name: int(count) for name, count in encoder.saturated.items() if count} }")


if __name__ == "__main__":
    main()
