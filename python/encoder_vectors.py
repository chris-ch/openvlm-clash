"""Write test vectors for the vector unit of the vision encoder, from the plain integers of encoder.py.

Numbers are written as text, one line for each field, all in the formats of doc/encoder.md.
"""

import argparse
from pathlib import Path

import torch

from encoder import BLOCK, GELU_LIMIT, WIDTH, Encoder, Matrix
from integer import KV_BITS, rounded, saturate, shift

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


def product(encoder: Encoder, matrix: Matrix, inputs: tuple) -> dict:
    """Rows as they lie in memory, four vectors, and the results row after row."""
    encoder.matrices = {"given": matrix}
    q, m, e = inputs
    assert len(q) == 4
    return {"columns": torch.tensor(matrix.integers.shape[1]), "beats": [beat for row in range(len(matrix.integers)) for beat in matrix.beats(row)],
            "q": q, "m": m, "amount": e - matrix.exponent, "y": encoder.times("given", inputs).T}


def matrices(encoder: Encoder, generator, sample: dict | None) -> dict[str, dict]:
    result = {}
    for columns in (256, 768, 1536, 4096, 9216):  # the last two: feed-forward networks of the encoder and of the language decoder
        integers = torch.randint(-8, 8, (6, columns), generator=generator)
        scales = torch.randint(1, 256, (6, columns // 32), generator=generator).double()
        scales[0, 0] = 255
        x = torch.randn(4, columns, dtype=torch.float64, generator=generator) * torch.logspace(-1, 2, columns // BLOCK, dtype=torch.float64).repeat_interleave(BLOCK)
        bias = torch.randn(6, dtype=torch.float64, generator=generator) * 100
        result[f"{columns} columns"] = product(encoder, Matrix(integers, scales * 2.0**-12, bias), encoder.blocks(rounded(x * 2**16)))
    # The largest possible sums of 4,096 columns, in all combinations of signs, with results that have to be clipped.
    sign = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]]).repeat(1, 2048)
    integers = torch.where(sign > 0, 7, -8)
    matrix = Matrix(integers, torch.full((4, 128), 255.0), torch.tensor([32767.0, -32768, 0, 1]))
    q = (sign * 127).unflatten(1, (-1, BLOCK))
    result["largest"] = product(encoder, matrix, (q, torch.full((4, 32), 2**16 - 1), torch.tensor([[27], [0], [13], [40]])))
    if sample:
        exponent = int(sample["exponent"])
        matrix = Matrix(sample["integers"], sample["coded"].double() * 2.0**exponent, sample["matrix bias"].double() / 2**16, exponent)
        result["real matrix"] = product(encoder, matrix, sample["inputs"])
    # Q times K: heads of 64 (encoder) and 256 (language decoder). Four queries, 5 keys, INT8 up to both ends.
    for size in (64, 256):
        q, k = (torch.randint(-127, 128, (n, size), generator=generator) for n in (4, 5))
        q[1], k[2], k[3] = 127, 127, -127
        beats = [sum((x & 255) << (8 * i) for i, x in enumerate(part)) for key in k.tolist() for part in (key[n : n + 64] for n in range(0, size, 64))]
        result[f"heads of {size}"] = {"beats": beats, "q": q, "y": k @ q.T}
    return result


def heads(encoder: Encoder, generator, sample: dict | None) -> dict[str, dict]:
    """Four queries of one head, and all positions."""
    result = {}

    def add(name: str, q, k, v) -> None:
        case = {"y": encoder.attend_all(q, k, v).flatten()}
        for letter, (integers, mantissa, exponent) in zip("qkv", (q, k, v), strict=True):
            case |= {letter: integers, letter + "m": mantissa, letter + "e": exponent}
        result[name] = case

    def rounded_heads(q, k, v) -> list:
        return [encoder.quantise(rounded(x[:, None] * 2**16).clamp(-LARGEST, LARGEST), bits) for x, bits in ((q, 16), (k, KV_BITS), (v, KV_BITS))]

    for size in (64, 256):
        def noise(count: int) -> torch.Tensor:
            return torch.randn(count, size, dtype=torch.float64, generator=generator)

        add(f"{size} ordinary", *rounded_heads(noise(4), noise(40) * torch.linspace(0.1, 3, 40)[:, None], noise(40) * torch.logspace(-2, 2, 40)[:, None]))
        add(f"{size} short", *rounded_heads(noise(4), noise(4), noise(4)))
        winner = noise(24) * 0.1
        winner[17] = 30
        add(f"{size} one winner", *rounded_heads(noise(4).abs(), winner, noise(24)))
        add(f"{size} equal", *rounded_heads(noise(4), noise(1).expand(16, size), noise(16)))
        signs = noise(8).sign()
        add(f"{size} largest", *rounded_heads(signs[:4] * 32000, signs * 0.002, signs * 32000))
        add(f"{size} tiny", *rounded_heads(noise(4) * 1e-3, noise(12) * 1e-3, noise(12) * 1e-4))
    # 40 positions, 103 times: more than one memory holds. The file has them once.
    q, k, v = rounded_heads(*(torch.randn(n, 64, dtype=torch.float64, generator=generator) for n in (4, 40, 40)))
    add("64 repeated", q, k, v)
    result["64 repeated"]["y"] = encoder.attend_all(q, *([x.repeat(103, *[1] * (x.dim() - 1)) for x in y] for y in (k, v))).flatten()
    if sample and "queries" in sample:
        add("real head", sample["queries"], sample["keys"], sample["values"])
    return result


def conversions(encoder: Encoder, noise, sample: dict | None) -> dict[str, dict]:
    """Vectors to INT8. `size` values have a scale of their own, `blocks` of them share an exponent."""
    result = {}

    def add(name: str, x: torch.Tensor, size: int, bits: int = 16) -> None:
        if size == BLOCK:
            q, m, e = encoder.blocks(x)
        else:
            q, m, e = encoder.quantise(x, bits)
        result[name] = {"size": torch.tensor(size), "blocks": torch.tensor(x.shape[-1] // size), "short": torch.tensor(int(bits != 16)), "x": x, "q": q, "m": m, "e": e}

    def whole(x: torch.Tensor) -> torch.Tensor:
        return rounded(x * 2**16).clamp(-LARGEST - 1, LARGEST)

    for size, count in ((64, 40), (256, 10)):
        for bits, title in ((16, ""), (KV_BITS, ", short")):
            add(f"heads of {size}{title}", whole(noise(count, size) * torch.logspace(-5, 4, count, dtype=torch.float64)[:, None]), size, bits)
    for width in (1024, 4096, 9216):
        add(f"vectors of {width}", whole(noise(2, width) * (noise(2, width // BLOCK) * 3).exp().repeat_interleave(BLOCK, -1)), BLOCK)
    # Zeros, the largest numbers, and all peaks around the places where the mantissa gets one bit more.
    edge = torch.zeros(6, 1024, dtype=torch.int64)
    edge[1, 5], edge[2, 700], edge[3], edge[4, ::128] = 1, -LARGEST - 1, LARGEST, torch.tensor([3, 4, 5, 127, 128, 2**20, 2**30, LARGEST])
    edge[5, 1000] = -LARGEST
    add("extreme", edge, BLOCK)
    for bits in (16, KV_BITS):
        peaks = torch.tensor([(1 << n) + d for n in (8, 15, 23, 31) for d in (-(1 << n - 8), -(1 << n - 8) + 1, -(1 << max(n - bits, 0)), -2, -1)])
        x = whole(noise(len(peaks), 64)).remainder(peaks[:, None])
        x[:, 9] = -peaks
        add(f"peaks near powers of two, {bits} bits", x, 64, bits)
    if sample and "unrounded" in sample:
        add("real", sample["unrounded"], BLOCK)
    return result


def written(path: Path, cases: dict) -> None:
    text = []
    for name, case in cases.items():
        text += [f"name {name}: 0", *(f"{field}: " + " ".join(map(str, x if isinstance(x, list) else x.flatten().tolist())) for field, x in case.items()), ""]
    path.write_text("\n".join(text))
    print(f"{path}: {', '.join(cases)}; {path.stat().st_size / 1e6:.1f} MB")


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
    sample = torch.load(arguments.real) if arguments.real.exists() else None
    cases |= matrices(encoder, generator, sample)
    if sample:
        cases["real"] = norm(encoder, sample["x"], sample["weight"], sample["bias"], generator)
        cases["real gelu"] = {"x": sample["gelu"], "y": encoder.gelu(sample["gelu"])}
    written(arguments.output, cases)
    written(arguments.output.with_name("attention.txt"), heads(encoder, generator, sample))
    written(arguments.output.with_name("converter.txt"), conversions(encoder, noise, sample))
    # The tables of the square root and the exponential, and the exponential at distances from 0 to 16 and at its edges.
    distance = torch.cat((torch.arange(0, 2**20, 5003), torch.tensor([0, 1, 2, 45426, 45427, 2**20 - 1])))
    written(arguments.output.with_name("tables.txt"), {
        "tables": {"rsqrt_1_to_2": encoder.rsqrt[0], "rsqrt_2_to_4": encoder.rsqrt[1], "exp2": encoder.exp2},
        "exponential": {"distance": distance, "y": encoder.exponential(distance)}})
    print(f"values that overflow, on purpose: { {name: int(count) for name, count in encoder.saturated.items() if count} }")


if __name__ == "__main__":
    main()
