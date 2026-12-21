"""Write test vectors for the state unit, from the plain integers of state.py.

Each case starts with an empty table and has several tokens. Numbers are written as text, one line for each field.
"""

import argparse
from pathlib import Path

import torch

from state import EXPONENT_MAX, Table, step, token

KINDS = {  # largest value of Q and K, of V, strongest decay, tokens
    "ordinary": (1, 1, 0.05, 9),
    "large": (300, 4000, 0.3, 6),
    "small": (0.01, 0.002, 0.001, 6),
    "changing": (1, 1, 6, 10),
    "extreme": (1, 1, 0, 8),
    "zeros": (1, 1, 0.1, 7),
    "fading": (1, 1, 8, 9),
}


def tokens(kind: str, generator: torch.Generator) -> list[dict]:
    size, value, strongest, count = KINDS[kind]
    result = []
    for index in range(count):
        q, k, v = (torch.randn(1, 128, generator=generator) for _ in range(3))
        beta, decay = torch.rand(1, generator=generator), torch.exp(-strongest * torch.rand(1, generator=generator))
        if kind == "changing":  # size changes a thousandfold from token to token, and one element dominates
            v, k = v * 1000 ** float(torch.randn(1, generator=generator)), k * torch.logspace(0, -3, 128)
        if kind == "fading" and index % 4:  # the old values shrink faster than an exponent may grow
            v, beta = v * 1e-5, beta * 0.01
        if kind == "extreme":  # the largest possible sums, with changing signs
            q, k, v = (torch.sign(x) if index % 2 else torch.ones_like(x) for x in (q, k, v))
            beta, decay = torch.ones(1), torch.ones(1)
        if kind == "zeros":
            q, k, v = q * (index not in (1, 6)), k * (index not in (2, 6)), v * (index not in (0, 3, 6))
        result.append(token(q * size, k * size, v * value, beta, decay))
    return result


def lines(given: list[dict]) -> list[str]:
    table = Table(1, "cpu")
    outputs = [step(table, t) for t in given]

    def line(field: str, values) -> str:
        return f"{field}: " + " ".join(str(int(x)) for x in values)

    result = [line("tokens", [len(given)])]
    for field in "qkv":
        result.append(line(field, torch.cat([t[field] for t in given]).flatten()))
    for field in "abn":
        result.append(line(field, [x for t in given for x in t[field]]))
    result += [line("d", [t["d"] for t in given]), line("results", torch.cat(outputs).flatten())]
    return [*result, line("m", table.m.flatten()), line("e", table.e.flatten()), line("length", table.length.flatten()), ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("haskell/test/vectors/state.txt"))
    parser.add_argument("--real", type=Path, default=Path("data/results/state-tokens.pt"), help="tokens of the real model, from chip35.py --state")
    arguments = parser.parse_args()
    generator = torch.Generator().manual_seed(1)
    cases = [(kind, tokens(kind, generator)) for kind in KINDS]
    if arguments.real.exists():
        cases.append(("real", torch.load(arguments.real)))
    text = [line for name, given in cases for line in lines(given)]
    arguments.output.write_text("\n".join(text))
    print(f"{arguments.output}: {len(cases)} cases ({', '.join(name for name, _ in cases)}), {arguments.output.stat().st_size / 1e6:.1f} MB; "
          f"an empty row has exponent {EXPONENT_MAX}")


if __name__ == "__main__":
    main()
