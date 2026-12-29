"""The vision encoder of Qwen3.5 in plain integers, as the planned hardware would calculate it.

All rules are in doc/encoder.md. Rounding, quantisation, the square root and the exponential are those of the chip of
openllm-clash. New are: LayerNorm (mean and bias), GELU, a scale for every 128 inputs of a matrix, attention in both
directions, and the patch embedding as two 4-bit terms.

A comment such as S16.16 gives the integer and fraction bits of a value.
"""

import argparse
import gc
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional
from transformers import AutoModelForImageTextToText, AutoProcessor, logging

from chip import VECTORS, as_rows
from rounding import quantize_groups
from integer import EXP_FRACTION, KV_BITS, bit_length, rounded, saturate, shift, shift_down
from rows import GROUP

BLOCK = 128  # inputs of a matrix with a scale of their own
HEADS, HEAD, WIDTH = 16, 64, 1024
MEASURED = 2048  # the vector unit divides the sum of the squares by this, a power of two; the weights of the norms take the factor
PIXEL = (round(2**22 / 127.5), 6)  # scale of a colour value: mantissa / 2^exponent in units of 2^-16, like all scales
GELU_LIMIT = 8  # beyond it, GELU(x) is x or 0


class Matrix:
    """4-bit weights, an 8-bit scale for every 32, one power of two for all, and a bias in S16.16."""

    def __init__(self, integers: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor, exponent: int | None = None) -> None:
        self.exponent = math.ceil(math.log2(scales.max().item() / 255)) if exponent is None else exponent
        coded = (scales.double() / 2.0**self.exponent).round().clamp(1, 255).long()
        scaled = integers.long() * coded.repeat_interleave(GROUP, -1)
        low = ((scaled + 16) & 31) - 16  # in two halves, so that sums in float32 are exact
        self.low, self.high = (half.float().unflatten(1, (-1, BLOCK)).permute(1, 2, 0) for half in (low, (scaled - low) >> 5))
        self.bias = rounded(bias.double() * 2**16)
        self.integers, self.coded = integers.to(torch.int8), coded.to(torch.uint8)

    def beats(self, row: int) -> list[int]:
        """One row as it lies in memory, in beats of 512 bits with element 0 in the lowest bits: first the scales and right
        behind them the bias, then the weights, 128 per beat."""
        weights, scales = self.integers[row].tolist(), self.coded[row].tolist()
        head = sum(scale << (8 * i) for i, scale in enumerate(scales)) | (int(self.bias[row]) & 0xFFFFFFFF) << (8 * len(scales))
        body = sum((weight & 15) << (4 * i) for i, weight in enumerate(weights))

        def cut(number: int, bits: int) -> list[int]:
            return [number >> first & (1 << 512) - 1 for first in range(0, bits, 512)]

        return cut(head, 8 * len(scales) + 32) + cut(body, 4 * len(weights))


class Encoder:
    """`model` is the unchanged one, for norms, biases and positions; `weights` the 4-bit weights of encoder35.py."""

    def __init__(self, model, weights: Path) -> None:
        self.device, self.exact, self.saturated, self.matrices, self.sample = "cuda", set(), {}, {}, {}
        self.tables()
        encoder, stored = model.model.visual, load_file(weights, device="cuda")
        for name in sorted({name.rsplit(".", 1)[0] for name in stored}):
            self.matrices[name] = Matrix(stored[name + ".integers"], stored[name + ".scales"], encoder.get_submodule(name).bias.cuda())
        norms = {name: module for name, module in encoder.named_modules() if isinstance(module, torch.nn.LayerNorm)}
        self.norms = {name: self.norm_weight(norm.weight.cuda()) for name, norm in norms.items()}
        self.offsets = {name: rounded(norm.bias.double().cuda() * 2**16) for name, norm in norms.items()}  # S16.16
        self.matrices["patch"] = self.patch_matrix(encoder.patch_embed.proj)
        self.layers, self.source = len(encoder.blocks), encoder

    @staticmethod
    def norm_weight(weight: torch.Tensor) -> torch.Tensor:
        """S12.20. Zeros stand for the values that the vector unit expects but does not get."""
        return functional.pad(rounded(weight.double() * (WIDTH / MEASURED) ** 0.5 * 2**20), (0, MEASURED - WIDTH))

    @staticmethod
    def patch_matrix(proj) -> Matrix:
        """A still picture fills both frames with the same patch, so their weights are added. A weight is the sum of two
        4-bit ones: the second holds what the first leaves over. The inputs then come twice."""
        weight = proj.weight.cuda().float().sum(2).flatten(1)
        first, scales = quantize_groups(weight, GROUP, "max")
        unit = 2.0 ** math.ceil(math.log2(scales.max().item() / 255))
        scales = (scales / unit).round().clamp(1, 255) * unit
        second, small = quantize_groups(weight - first * scales.repeat_interleave(GROUP, -1), GROUP, "max")
        # A colour value c from 0 to 255 stands for (c - 127.5) / 127.5 and enters as c - 128. The bias takes the half.
        return Matrix(torch.cat((first, second), 1), torch.cat((scales, small), 1), proj.bias.cuda().double() + weight.double().sum(1) / 255)

    def tables(self) -> None:
        # As in openllm-clash: the square root of the norms, and the exponential up to a distance of 16.
        d = self.device
        steps = torch.arange(257, dtype=torch.float64, device=d) / 256
        self.rsqrt = torch.stack([rounded(2 ** 17 / (1 + steps).sqrt()),        # 1 to 2
                                  rounded(2 ** 17 / (2 + 2 * steps).sqrt())])   # 2 to 4
        self.exp2 = rounded(2.0 ** (20 - steps))
        # All results of exponential() up to a distance of 16, where it has long reached 0.
        self.exp_table = self.exponential(torch.arange(2 ** 20, device=d)).double()
        assert self.exp_table[-1] == 0
        self.amounts = (torch.tensor(99, device=self.device), torch.tensor(-99, device=self.device))  # by which sums are shifted
        x = torch.arange(513, dtype=torch.float64, device=self.device) / 32 - GELU_LIMIT
        self.gelu_table = rounded(functional.gelu(x, approximate="tanh") * 2**16)

    # --- steps -----------------------------------------------------------------------------------

    # The conversion to INT8, RMSNorm and the exponential came from openllm-clash, unchanged.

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


    def blocks(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """INT8 with a scale for every 128 values: 16-bit mantissas and one exponent for the whole vector."""
        q, m, e = self.quantise(x.unflatten(-1, (-1, BLOCK)))
        lowest = e.amin(-2, keepdim=True)
        return q, shift(m, e - lowest)[..., 0], lowest[..., 0]

    def times(self, name: str, a) -> torch.Tensor:
        """Matrix times vectors, plus bias. S16.16"""
        matrix, (q, m, e) = self.matrices[name], a
        inputs = q.float().transpose(0, 1)  # block, position, 128
        total = 0
        for half, weight in ((5, matrix.high), (0, matrix.low)):
            total = total + ((inputs @ weight).long() << half)  # block, position, row
        total = (total * m.T[..., None]).sum(0)
        amount = e - matrix.exponent
        self.amounts = (torch.minimum(self.amounts[0], amount.min()), torch.maximum(self.amounts[1], amount.max()))
        return saturate(shift(total, amount) + matrix.bias, 32, self.saturated, name)

    def layernorm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        mean = shift(x.sum(-1, keepdim=True), 10)  # of 1,024 values
        centred = functional.pad(saturate(x - mean, 32, self.saturated, "centred"), (0, MEASURED - WIDTH))
        return saturate(self.rmsnorm(centred, name)[..., :WIDTH] + self.offsets[name], 32, self.saturated, "norm")

    def gelu(self, x: torch.Tensor) -> torch.Tensor:
        limit = GELU_LIMIT << 16
        place = (x + limit).clamp(0, 2 * limit - 1)
        index, rest = place >> 11, place & 2047
        a, b = self.gelu_table[index], self.gelu_table[index + 1]
        y = a + shift((b - a) * rest, 11)
        return torch.where(x >= limit, x, torch.where(x < -limit, 0, y))

    def turn(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: positions, heads, 64. Pairs element i with i + 32; the angle depends on row or column of the patch."""
        a, b = x.chunk(2, -1)
        return saturate(shift(torch.cat((a * cos - b * sin, b * cos + a * sin), -1), 14), 32, self.saturated, "rotary")

    def attend_all(self, q, k, v, causal: bool = False) -> torch.Tensor:
        """Every patch looks at every patch. Returns positions, heads, 64 in S16.16. Heads of 256 work too. `causal`: each position
        looks only at itself and the ones before, as in the language decoder; there may then be more keys than queries, the
        queries being the last positions."""
        root = {64: 3, 256: 4}[q[0].shape[-1]]
        (q, qm, qe), (k, km, ke), (v, vm, ve) = ([part.transpose(0, 1).double() for part in x] for x in (q, k, v))
        # Scales in integers and shifts: 2.0 ** tensor on the GPU is not always an exact power of two, and a half would then
        # round down where the hardware rounds up.
        dots = (q.float() @ k.float().mT).long()  # below 2^20
        scores = shift(dots * qm.long() * km.long().mT, (qe + 16 + root).long() + ke.long().mT)  # S16.16, product below 2^47
        scores = saturate(scores, 32, self.saturated, "score")
        n, m = scores.shape[-2:]
        hidden = torch.ones(n, m, dtype=torch.bool, device=scores.device).triu(1 + m - n) if causal else None
        distance = (scores.masked_fill(hidden, -2**40) if causal else scores).amax(-1, keepdim=True) - scores
        e = self.exp_table[distance.clamp(0, len(self.exp_table) - 1).int()]
        if causal:
            e = e.masked_fill(hidden, 0)
        weights = shift(e.long() * vm.long().mT, (EXP_FRACTION - 1 + ve).long().mT)  # U9.17
        weights = saturate(weights, 27, self.saturated, "V scale")
        total, divisor = (weights.double() @ v).long(), e.sum(-1, keepdim=True).long()  # total below 2^43
        down = bit_length(divisor) - 18
        out = shift(shift(total, down) * (2**35 // shift(divisor, down)), 35 - EXP_FRACTION + 1)
        return saturate(out, 32, self.saturated, "attention").transpose(0, 1)

    # --- encoder ---------------------------------------------------------------------------------

    def start(self, colours: torch.Tensor) -> torch.Tensor:
        """Colour values 0 to 255 of each patch: patches, 768."""
        q = (colours - 128).repeat(1, 2).unflatten(1, (-1, BLOCK))
        m, e = PIXEL
        return self.times("patch", (q, torch.full(q.shape[:2], m, device=q.device), torch.full((len(q), 1), e, device=q.device)))

    def layer(self, i: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        name = f"blocks.{i}."
        h = self.times(name + "attn.qkv", self.blocks(self.layernorm(x, name + "norm1")))
        q, k, v = h.view(len(x), 3, HEADS, HEAD).unbind(1)
        q = self.quantise(self.turn(q, cos, sin))
        k = self.quantise(self.turn(k, cos, sin), KV_BITS)
        v = self.quantise(v, KV_BITS)
        self.last = (q, k, v)
        if i == 12 and "queries" not in self.sample:
            self.sample |= {"queries": tuple(x[[0, 300, 500, 1023], 5:6] for x in q), "keys": tuple(x[:, 5:6] for x in k), "values": tuple(x[:, 5:6] for x in v)}
        out = self.attend_all(q, k, v).flatten(1)
        x = saturate(x + self.times(name + "attn.proj", self.blocks(out)), 32, self.saturated, "hidden")
        h = self.times(name + "mlp.linear_fc1", self.blocks(self.layernorm(x, name + "norm2")))
        if i == 12 and "x" not in self.sample:  # for the test of the hardware: three patches, one with the largest value
            some = torch.tensor([0, 500, int(x.abs().amax(-1).argmax())], device=x.device)
            self.sample |= {"x": x[some], "weight": self.norms[name + "norm2"][:WIDTH], "bias": self.offsets[name + "norm2"], "gelu": h[some, :WIDTH]}
        wide = self.gelu(h)
        h = self.blocks(wide)
        if i == 12 and "inputs" not in self.sample:
            self.sample["inputs"] = tuple(part[[0, 300, 500, 1023]] for part in h)
            self.sample["unrounded"] = wide[[0, 500]]
        return saturate(x + self.times(name + "mlp.linear_fc2", h), 32, self.saturated, "hidden")

    @torch.inference_mode()
    def __call__(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """Image vectors in S16.16. `pixels` as the library prepares them, in float32."""
        frames = pixels.cuda().view(len(pixels), 3, 2, -1)
        assert torch.equal(frames[:, :, 0], frames[:, :, 1]) and pixels.dtype == torch.float32
        colours = (frames[:, :, 0].double() * 127.5 + 127.5).flatten(1)
        assert (colours - colours.round()).abs().max() < 1e-3
        positions, cos, sin = self.positions(grid)
        self.inputs = (colours.round().long(), positions)  # for the test of the hardware
        x = self.start(colours.round().long()) + positions
        self.sample.setdefault("start", (x, cos, sin))
        for i in range(self.layers):
            x = self.layer(i, x, cos, sin)
        return self.merger(x)

    def merger(self, x: torch.Tensor) -> torch.Tensor:
        """Four patches after each other make one image vector."""
        h = self.layernorm(x, "merger.norm").view(-1, 4 * WIDTH)
        h = self.gelu(self.times("merger.linear_fc1", self.blocks(h)))
        return self.times("merger.linear_fc2", self.blocks(h))

    def positions(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Software prepares these once for each size of picture: learned positions in S16.16, cos and sin in S2.14."""
        from transformers.models.qwen3_5 import modeling_qwen3_5 as library

        source, grid = self.source, grid.cuda()
        indices, parts = library.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=source.num_grid_per_side, mode=source.interpolation_mode,
            align_corners=source.interpolation_align_corners, spatial_merge_size=source.spatial_merge_size, kwargs={})
        table = source.pos_embed.weight.cuda().double()
        learned = rounded((table[indices] * parts[:, :, None].double()).sum(1) * 2**16)
        places = library.get_vision_position_ids(grid, source.spatial_merge_size, kwargs={}).cuda()  # row and column
        speed = 10000.0 ** (-torch.arange(16, dtype=torch.float64, device="cuda") / 16)
        angle = (places.view(len(learned), 2, 1).double() * speed).flatten(1)[:, None]
        return learned, rounded(angle.cos() * 2**14), rounded(angle.sin() * 2**14)


def steps(encoder: Encoder) -> None:
    """Largest errors of the new steps, against exact arithmetic."""
    generator = torch.Generator("cuda").manual_seed(0)
    size = 10.0 ** torch.linspace(-1.5, 3.5, 2000, dtype=torch.float64, device="cuda")[:, None]
    x = rounded((torch.randn(2000, WIDTH, dtype=torch.float64, device="cuda", generator=generator) + 0.5) * size * 2**16)
    name = "blocks.5.norm1"
    v = x.double() / 2**16
    v = v - v.mean(-1, keepdim=True)
    exact = v / (v.square().mean(-1, keepdim=True) + 1e-6).sqrt() * encoder.norms[name][:WIDTH] / 2**20 * (MEASURED / WIDTH) ** 0.5 + encoder.offsets[name] / 2**16
    print(f"LayerNorm: {((encoder.layernorm(x, name) / 2**16 - exact).abs().amax(-1) / exact.abs().amax(-1)).max():.1e} of the largest value")
    s = torch.arange(-12 * 2**16, 12 * 2**16, 3, device="cuda")
    for kind in ("tanh", "none"):
        error = (encoder.gelu(s) / 2**16 - functional.gelu(s.double() / 2**16, approximate=kind)).abs().max()
        print(f"GELU ({'approximate, in the layers' if kind == 'tanh' else 'exact, in the merger'}): {error:.1e}")
    q, m, e = encoder.blocks(x)
    back, given = q * m[..., None] * 2.0 ** -e[..., None], x.unflatten(-1, (-1, BLOCK))
    error = ((back - given).abs().amax(-1) / given.abs().amax(-1)).max()
    print(f"a scale for every 128: {error:.1e} of the largest value of the block (half a step is 3.9e-03)")
    # The matrix product against plain 64-bit integers.
    matrix = encoder.matrices["blocks.3.mlp.linear_fc2"]
    weight = ((matrix.high.long() << 5) + matrix.low.long()).permute(2, 0, 1)
    inputs = encoder.blocks(x[:8].repeat(1, 4))
    q, m, e = inputs
    plain = torch.stack([((weight * part).sum(-1) * scale).sum(-1) for part, scale in zip(q, m, strict=True)])
    same = torch.equal(encoder.times("blocks.3.mlp.linear_fc2", inputs), saturate(shift(plain, e - matrix.exponent) + matrix.bias, 32))
    print("matrix product equal to 64-bit integers:", same)
    # Attention against exact softmax, on rounded Q, K and V.
    q, k, v = (rounded(torch.randn(256, HEADS, HEAD, dtype=torch.float64, device="cuda", generator=generator) * width * 2**16) for width in (1.2, 1.2, 1.0))
    q, k, v = encoder.quantise(q), encoder.quantise(k, KV_BITS), encoder.quantise(v, KV_BITS)
    a, b, c = ((x * m * 2.0 ** -(e + 16)).transpose(0, 1) for x, m, e in (q, k, v))
    exact = ((a @ b.mT / 8).softmax(-1) @ c).transpose(0, 1)
    print(f"attention: {(encoder.attend_all(q, k, v) / 2**16 - exact).abs().max() / exact.abs().max():.1e} of the largest value")


def save_sample(encoder: Encoder) -> None:
    """Values from layer 12, for the test of the hardware (encoder_vectors.py)."""
    matrix = encoder.matrices["blocks.12.mlp.linear_fc2"]
    rows = slice(0, 6)
    matrix_part = {"integers": matrix.integers[rows], "coded": matrix.coded[rows], "matrix bias": matrix.bias[rows], "exponent": torch.tensor(matrix.exponent)}
    values = {**encoder.sample, **matrix_part}
    torch.save({name: tuple(x.cpu() for x in value) if isinstance(value, tuple) else value.cpu() for name, value in values.items()},
               "data/results/encoder-sample.pt")


def compare(folder: Path, weights: Path, language: Path, only_steps: bool, picture: bool = False) -> None:
    import chip35
    from causes import examples, predictions
    from encoder35 import use_weights
    from scenes import loaded as unrounded

    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    source = AutoModelForImageTextToText.from_pretrained(folder, local_files_only=True, dtype=torch.float32, device_map="cpu").eval()
    encoder = Encoder(source, weights)
    steps(encoder)
    texts = examples(processor, "scenes-qwen3.5-4b-chip", enable_thinking=False)
    # Image vectors: unrounded in 32 bits, and in integers.
    visual, exact, integers = source.model.visual.cuda(), [], []
    encoder.source = visual
    if picture:  # the memory of a whole picture, for the simulation with Verilator (about 190 MB)
        from encoder_memory import written
        encoder(texts[0][0]["pixel_values"], texts[0][0]["image_grid_thw"])
        patches = len(encoder.inputs[0])
        written(encoder, Path("data/results/encoder-picture"), patches=patches, layers=encoder.layers)
        return
    if only_steps:
        encoder(texts[0][0]["pixel_values"], texts[0][0]["image_grid_thw"])
        save_sample(encoder)
        from encoder_memory import written
        written(encoder, Path("data/results/encoder-whole"), patches=8, layers=2)
        written(encoder, Path("data/results/encoder-ends"), patches=16, layers=0)
        print(f"sums of rows are shifted right by {int(encoder.amounts[0])} to {int(encoder.amounts[1])} bits")
        return
    with torch.inference_mode():
        for inputs, _ in texts:
            pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
            exact.append(visual(pixels.cuda(), grid_thw=grid.cuda()).pooler_output.cpu())
            integers.append((encoder(pixels, grid).double() / 2**16).float().cpu())
    save_sample(encoder)
    print(f"sums of rows are shifted right by {int(encoder.amounts[0])} to {int(encoder.amounts[1])} bits")
    print("values that overflow:", {name: int(count) for name, count in encoder.saturated.items() if count} or "none")
    del source, visual, encoder
    gc.collect()
    torch.cuda.empty_cache()

    model = unrounded(folder)[0]
    original = [predictions(model, *text).half().cpu() for text in texts]
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model = chip35.loaded(folder, language)
    use_weights(model, weights)
    visual = model.model.visual
    visual._forward_hooks.clear()  # the 4-bit rows are applied here instead
    chosen: dict = {}

    def replace(module, inputs, output):
        vectors = output.pooler_output if chosen["given"] is None else chosen["given"].to(output.pooler_output)
        chosen["seen"] = vectors.float().cpu()
        output.pooler_output = torch.cat([as_rows(image) for image in vectors.split(VECTORS)]) if chosen["rows"] else vectors
        return output

    visual.register_forward_hook(replace)
    settings = {"simulated, as before": (False, True), "integers": (True, True), "integers, vectors not in 4-bit rows": (True, False)}
    distances = {}
    for name, (given, rows) in settings.items():
        found, away = [], []
        for index, (text, first) in enumerate(zip(texts, original, strict=True)):
            chosen.update(given=integers[index] if given else None, rows=rows)
            second, first = predictions(model, *text), first.cuda().float()
            found.append((first.exp() * (first - second)).sum(-1).mean().item())
            away.append(((chosen["seen"] - exact[index]).norm() / exact[index].norm()).item())
        distances[name] = torch.tensor(found)
        more = distances[name] - distances["simulated, as before"]
        print(f"{name:<36} distance {distances[name].mean():.4f}, more: {more.mean():+.4f} +- {more.std() / len(more) ** 0.5:.4f}; "
              f"image vectors {100 * sum(away) / len(away):.1f}% away from the unrounded ones", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder of the unchanged model")
    parser.add_argument("--encoder", type=Path, required=True, help="4-bit weights of the encoder, from encoder35.py")
    parser.add_argument("--weights", type=Path, required=True, help="4-bit weights of the language decoder, from chip35.py")
    parser.add_argument("--steps", action="store_true", help="only the errors of the single steps")
    parser.add_argument("--picture", action="store_true", help="only the memory of a whole picture, for tools/simulator.sh")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    compare(arguments.model, arguments.encoder, arguments.weights, arguments.steps, arguments.picture)


if __name__ == "__main__":
    main()
