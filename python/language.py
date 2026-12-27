"""The language decoder of Qwen3.5-4B in plain integers, as the planned hardware would calculate it.

All rules are in doc/language.md. Rounding, the conversion to INT8, the square root, the rotation and the exponential are those
of openllm-clash; a scale for every 128 inputs of a matrix and attention with heads of 256 are those of the vision encoder
(python/encoder.py); the state of the linear attention is that of the state unit (python/state.py). New are: the norms of
2,560 values, the output gate of attention, the short convolution, the gates of the linear attention (sigmoid, softplus,
exponential), the factors for the state unit, and the gated norm behind it.

The 50 scenes run layer by layer: the weights of one layer come to the GPU, all scenes pass through it, then the next.
A comment such as S16.16 gives the integer and fraction bits of a value.
"""

import argparse
import gc
import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional
from transformers import AutoModelForImageTextToText, AutoProcessor, logging

from chip import VECTORS, as_rows, quantize_groups  # makes openllm-clash available
from encoder import BLOCK, Encoder, Matrix
from integer import EXP_FRACTION, KV_BITS, bit_length, rounded, saturate, shift, shift_down
from rows import GROUP
import state as unit

WIDTH, HEADS, KV_HEADS, HEAD = 2560, 16, 4, 256
LINEAR_HEADS, KEY_HEADS, LINEAR_HEAD = 32, 16, 128
ROTATED = 64  # of the 256 values of a head
TOLD = {2560: 2048}  # sizes the vector unit does not have: it is told a smaller one, and the weights of the norms make up for it
LIMIT = 16  # tables of SiLU, sigmoid and softplus cover -16 to 16
TABLE_STEPS = {"silu": 32, "sigmoid": 16, "softplus": 16}  # steps per unit: SiLU needs 1/32, the others 1/16
CONV_FRACTION = 12  # weights of the short convolution: S4.12
CHUNK = 256  # positions at a time through a matrix
TOGETHER = 8  # scenes at a time through a layer
STATE_EXTRA = 8  # the results of the state unit are small: they come with 16 + 8 fraction bits, which only the next norm sees


def normalised(m: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A positive m / 2^e as a factor of the state unit: a mantissa of 17 bits, rounded."""
    drop = (bit_length(m) - 17).clamp(min=0)
    m, e = shift(m, drop), e - drop
    over = m >= 2**17  # rounding up can make 18 bits
    m, e = torch.where(over, m >> 1, m), torch.where(over, e - 1, e)
    return m, torch.where(m == 0, unit.FAR, e)


class Language(Encoder):
    """`weights`: the 4-bit weights of chip35.py; `source`: the folder of the unchanged model, for norms and small weights."""

    def __init__(self, weights: Path, source: Path, exact=()) -> None:
        self.device, self.exact, self.saturated, self.matrices, self.norms, self.sample = "cuda", set(exact), {}, {}, {}, {}
        self.capture = False  # keep the state, the history of the convolution, and K and V of each layer, for the test of the hardware
        self.tables()
        self.weights = weights
        self.original = {}  # norms, the small matrices a and b, the convolution and the constants of the gates
        for path in sorted(source.glob("*.safetensors")):
            with safe_open(path, "pt") as f:
                for name in f.keys():
                    short = name.removeprefix("model.language_model.")
                    if short != name and "embed_tokens" not in name and not name.endswith("proj.weight"):
                        self.original[short] = f.get_tensor(name)
        self.layers = 1 + max(int(name.split(".")[1]) for name in self.original if name.startswith("layers."))
        self.norm("norm.weight")
        # The table of words, also the output matrix: 4-bit, an 8-bit scale for every 32, one power of two. Kept in main memory.
        with safe_open(weights, "pt") as f:
            self.words, scales = f.get_tensor("embed_tokens.integers").to(torch.int8), f.get_tensor("embed_tokens.scales")
        self.words_exponent = math.ceil(math.log2(scales.max().item() / 255))
        self.words_coded = (scales.double() / 2.0**self.words_exponent).round().clamp(1, 255).to(torch.uint8)

    def tables(self) -> None:
        super().tables()
        functions = {"silu": functional.silu, "sigmoid": torch.sigmoid, "softplus": functional.softplus}
        self.function_tables = {}
        for kind, step in TABLE_STEPS.items():
            x = torch.arange(2 * LIMIT * step + 1, dtype=torch.float64, device=self.device) / step - LIMIT
            self.function_tables[kind] = rounded(functions[kind](x) * 2**16)  # 16 fraction bits

    # --- weights ---------------------------------------------------------------------------------

    def norm(self, name: str, centred: bool = True) -> None:
        """S12.20. Qwen3.5 stores the weight of most norms as w - 1. Norms of 2,560 values get the factor of the vector unit."""
        weight = self.original[name].double().cuda() + (1 if centred else 0)
        weight = weight * (len(weight) / TOLD.get(len(weight), len(weight))) ** 0.5
        self.norms[name] = rounded(weight * 2**20)

    @staticmethod
    def two_terms(weight: torch.Tensor) -> Matrix:
        """Weights that need more than 4 bits: each the sum of two 4-bit ones, as in the patch embedding of the encoder."""
        weight = weight.cuda().float()
        first, scales = quantize_groups(weight, GROUP, "max")
        unit_ = 2.0 ** math.ceil(math.log2(scales.max().item() / 255))
        scales = (scales / unit_).round().clamp(1, 255) * unit_
        second, small = quantize_groups(weight - first * scales.repeat_interleave(GROUP, -1), GROUP, "max")
        return Matrix(torch.cat((first, second), 1), torch.cat((scales, small), 1), torch.zeros(len(weight), device="cuda"))

    def load(self, i: int) -> None:
        """The weights of layer i to the GPU, those of the layer before away."""
        self.matrices.clear()
        torch.cuda.empty_cache()
        name = f"layers.{i}."
        with safe_open(self.weights, "pt", device="cuda") as f:
            for key in sorted({k.rsplit(".", 1)[0] for k in f.keys() if k.startswith(name)}):
                integers, scales = f.get_tensor(key + ".integers"), f.get_tensor(key + ".scales")
                self.matrices[key] = Matrix(integers, scales, torch.zeros(len(integers), device="cuda"))
        for norm in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            self.norm(name + norm)
        if name + "linear_attn.A_log" in self.original:
            a = name + "linear_attn."
            self.norm(a + "norm.weight", centred=False)
            for small in ("in_proj_a", "in_proj_b"):
                self.matrices[a + small] = self.two_terms(self.original[a + small + ".weight"])
            conv = self.original[a + "conv1d.weight"].double().cuda()[:, 0]  # channels, 4
            self.conv = rounded(conv * 2**CONV_FRACTION)
            if "convolution" in self.exact:
                self.conv = conv * 2**CONV_FRACTION
            # The rate of each head, exp(A_log), as mantissa / 2^exponent with 16 bits.
            rate = self.original[a + "A_log"].double().cuda().exp()
            exponent = 15 - torch.frexp(rate)[1].long() + 1
            self.rate = (rounded(rate * 2.0**exponent), exponent)
            self.time_bias = rounded(self.original[a + "dt_bias"].double().cuda() * 2**16)  # S16.16
        else:
            for norm in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                self.norm(name + norm)

    # --- steps -----------------------------------------------------------------------------------

    def function(self, x: torch.Tensor, kind: str) -> torch.Tensor:
        """SiLU, sigmoid or softplus of x in S16.16, by a table with straight lines in between (TABLE_STEPS). 16 fraction bits."""
        if "functions" in self.exact:
            v = x.double() / 2**16
            return rounded({"silu": functional.silu, "sigmoid": torch.sigmoid, "softplus": functional.softplus}[kind](v) * 2**16)
        table, limit = self.function_tables[kind], LIMIT << 16
        place = (x + limit).clamp(0, 2 * limit - 1)
        bits = 16 - TABLE_STEPS[kind].bit_length() + 1  # 12 for steps of 1/16, 11 for 1/32
        index, rest = place >> bits, place & ((1 << bits) - 1)
        a, b = table[index], table[index + 1]
        y = a + shift((b - a) * rest, bits)
        above = x if kind in ("silu", "softplus") else torch.full_like(x, 1 << 16)
        return torch.where(x >= limit, above, torch.where(x < -limit, 0, y))

    def times(self, name: str, x: torch.Tensor, twice: bool = False) -> torch.Tensor:
        """Matrix times vectors in S16.16, CHUNK positions at a time. `twice`: the inputs come twice, for two 4-bit terms."""
        parts = []
        for part in x.split(CHUNK):
            q, m, e = self.blocks(part)
            if twice:
                q, m = q.repeat(1, 2, 1), m.repeat(1, 2)
            parts.append(super().times(name, (q, m, e)))
        return torch.cat(parts)

    @staticmethod
    def constant_group(size: int, extra: int) -> int:
        """For values with `extra` more fraction bits, the small constant under the root must be 2^(2 extra) times larger. The vector
        unit adds its own for `size` values; the rest comes in as one more measured group of values c, 0, 0, 0."""
        if not extra:
            return 0
        missing = round(1e-6 * size * 2 ** (22 + 2 * extra)) - round(1e-6 * size * 2**22)
        return math.isqrt(missing << 10)

    def rmsnorm(self, x: torch.Tensor, name: str, extra: int = 0) -> torch.Tensor:
        """RMSNorm of the vector unit of openllm-clash, which is told a size it has (TOLD), for x with 16 + `extra` fraction bits."""
        weight, size = self.norms[name], TOLD.get(x.shape[-1], x.shape[-1])
        if "rmsnorm" in self.exact:
            v = x.double() / 2 ** (16 + extra)
            return rounded(v / (v.square().mean(-1, keepdim=True) + 1e-6).sqrt() * weight / 2**20 * (size / x.shape[-1]) ** 0.5 * 2**16)
        c = self.constant_group(size, extra)
        total = ((x * x + 512) >> 10).sum(-1, keepdim=True) + round(1e-6 * size * 2**22) + ((c * c + 512) >> 10)  # U42.22
        length = bit_length(total)
        exponent = length - 22 - (size.bit_length() - 1)  # mean square = fraction (0.5 to 1) * 2**exponent
        odd = exponent & 1
        top = shift_down(total, length - 19)  # leading one, 8 index bits, 10 interpolation bits
        index, rest = (top >> 10) & 255, top & 1023
        table, following = self.rsqrt[1 - odd, index], self.rsqrt[1 - odd, index + 1]
        y = table - (((table - following) * rest + 512) >> 10)
        half = (exponent - 2 + odd) >> 1
        unit_ = saturate(shift(x * y, 8 + half), 32)  # S7.25: the extra fraction bits cancel out in the norm
        return saturate(shift(unit_ * weight, 29), 32, self.saturated, "norm")

    def reciprocal_root(self, total: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """1 / sqrt(total) for a positive integer, as mantissa / 2^exponent with 17 bits, by the table of the norms."""
        size = bit_length(total) - 1  # total = f * 2^size, 1 <= f < 2
        odd = size & 1
        top = torch.where(18 - size > 0, total << (18 - size).clamp(min=0), total >> (size - 18).clamp(min=0))  # leading one at bit 18
        index, rest = (top >> 10) & 255, top & 1023
        a, b = self.rsqrt[odd, index], self.rsqrt[odd, index + 1]
        m = (a - (((a - b) * rest + 512) >> 10)).clamp(max=2**17 - 1)
        return torch.where(total > 0, m, 0), 17 + ((size - odd) >> 1)

    # --- full attention --------------------------------------------------------------------------

    def attention_layer(self, i: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scenes: list, memories: list | None = None) -> torch.Tensor:
        """`memories`: for each scene, what its layers keep from the positions before (see `forward`); None if there are none."""
        name, n = f"layers.{i}.self_attn.", len(x)
        h = self.rmsnorm(x, f"layers.{i}.input_layernorm.weight")
        q, gate = self.times(name + "q_proj", h).view(n, HEADS, 2, HEAD).unbind(2)
        k = self.times(name + "k_proj", h).view(n, KV_HEADS, HEAD)
        v = self.times(name + "v_proj", h).view(n, KV_HEADS, HEAD)
        q, k = self.rmsnorm(q, name + "q_norm.weight"), self.rmsnorm(k, name + "k_norm.weight")
        q, k = (torch.cat((self.turn(y[..., :ROTATED], cos, sin), y[..., ROTATED:]), -1) for y in (q, k))
        q, k, v = self.quantise(q), self.quantise(k, KV_BITS), self.quantise(v, KV_BITS)
        if self.capture:
            self.sample[f"cache {i}"] = (k, v)
        out = []
        for j, scene in enumerate(scenes):  # each scene looks only at itself, and only backwards
            kept = [[part[scene] for part in y] for y in (k, v)]
            if memories is not None:
                before = memories[j].get(("k and v", i))
                if before:
                    kept = [[torch.cat((old.to(part), part)) for old, part in zip(olds, parts, strict=True)] for olds, parts in zip(before, kept, strict=True)]
                memories[j][("k and v", i)] = [[part.cpu() for part in parts] for parts in kept]
            pick = [part[scene] for part in q], *([part.repeat_interleave(HEADS // KV_HEADS, 1) for part in parts] for parts in kept)
            out.append(self.attend_all(*pick, causal=True))
        out = torch.cat(out)
        out = saturate(shift(out * self.function(gate, "sigmoid"), 16), 32, self.saturated, "gated attention")
        return saturate(x + self.times(name + "o_proj", out.flatten(1)), 32, self.saturated, "hidden")

    # --- linear attention ------------------------------------------------------------------------

    def linear_layer(self, i: int, x: torch.Tensor, scenes: list, memories: list | None = None) -> torch.Tensor:
        name, n = f"layers.{i}.linear_attn.", len(x)
        h = self.rmsnorm(x, f"layers.{i}.input_layernorm.weight")
        mixed = self.times(name + "in_proj_qkv", h)  # positions, 8,192
        if self.capture:
            self.sample[f"history {i}"] = mixed
        z = self.times(name + "in_proj_z", h).view(n, LINEAR_HEADS, LINEAR_HEAD)
        b = self.times(name + "in_proj_b", h, twice=True)
        a = self.times(name + "in_proj_a", h, twice=True)
        # Short convolution: each channel adds up its last four values, then SiLU.
        convolved = []
        for j, scene in enumerate(scenes):
            before = memories[j].get(("history", i)) if memories is not None else None
            values = functional.pad(mixed[scene], (0, 0, 3, 0)) if before is None else torch.cat((before.to(mixed), mixed[scene]))
            if memories is not None:
                memories[j][("history", i)] = values[-3:].cpu()
            convolved.append(self.convolution(values, self.conv))
        mixed = self.function(torch.cat(convolved), "silu")
        q, k, v = mixed.split((KEY_HEADS * LINEAR_HEAD, KEY_HEADS * LINEAR_HEAD, LINEAR_HEADS * LINEAR_HEAD), -1)
        q, k = (y.view(n, KEY_HEADS, LINEAR_HEAD).repeat_interleave(LINEAR_HEADS // KEY_HEADS, 1) for y in (q, k))
        v = v.view(n, LINEAR_HEADS, LINEAR_HEAD)
        beta, decay = self.gates(a, b, name)
        self.sample.setdefault("state input", []).append((q.abs().double().mean().item(), k.abs().double().mean().item(), v.abs().double().mean().item()))
        given = self.factors(q, k, v, beta, decay)
        out, table = self.sweep(given, scenes, memories, i)
        if self.capture:
            self.sample[f"state {i}"] = table
        self.sample.setdefault("state output", []).append(out.abs().double().mean().item())
        out = self.rmsnorm(out, name + "norm.weight", STATE_EXTRA)
        out = saturate(shift(out * self.function(z, "silu"), 16), 32, self.saturated, "gated norm")
        return saturate(x + self.times(name + "out_proj", out.flatten(1)), 32, self.saturated, "hidden")

    def convolution(self, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """values: positions + 3, channels, S16.16, the first three from before; weights: channels, 4, S4.12, the oldest first."""
        total = sum(values[j:j + len(values) - 3] * weights[:, j] for j in range(4))
        if total.is_floating_point():
            total = rounded(total)
        return saturate(shift(total, CONV_FRACTION), 32, self.saturated, "convolution")

    def gates(self, a: torch.Tensor, b: torch.Tensor, name: str = "") -> tuple[torch.Tensor, torch.Tensor]:
        """beta = sigmoid(b), U1.16; decay = exp(-rate softplus(a + bias)), U1.17. The sigmoid, the addition and softplus are steps of the
        vector unit; the rest is the gates block."""
        beta = self.function(b, "sigmoid")
        speed = self.function(saturate(a + self.time_bias, 32, self.saturated, "gate"), "softplus")
        if "gates" in self.exact:
            rate = self.original[name + "A_log"].double().cuda().exp()
            return beta, rounded((-rate * functional.softplus((a + self.time_bias).double() / 2**16)).exp() * 2**17)
        return beta, self.decay(speed)

    def decay(self, speed: torch.Tensor) -> torch.Tensor:
        """exp(-rate speed), U1.17, with the rate of each head as mantissa / 2^exponent; the exponents are 9 to 22."""
        m, e = self.rate
        return self.exponential(shift(speed * m, e).clamp(max=2**22)).clamp(max=2**17)

    def factors(self, q, k, v, beta, decay) -> dict:
        """What the state unit gets for each token and table: INT8 q, k, v and the factors a, b, n of doc/state-unit.md."""
        (q, _, _), (k, _, _), (v, vm, ve) = self.quantise(q), self.quantise(k), self.quantise(v)
        rq, rk = self.reciprocal_root((q * q).sum(-1, keepdim=True)), self.reciprocal_root((k * k).sum(-1, keepdim=True))
        beta, decay = beta[..., None], decay[..., None]
        if "factors" in self.exact:
            scale = vm.double() / 2.0 ** (ve + 16).double()
            beta, decay = beta.double() / 2**16, decay.double() / 2**17
            nk = unit.reciprocal_length(k)
            a, b, n = (unit.factor(y) for y in (scale * beta * nk, decay * beta * nk * nk, unit.reciprocal_length(q) * 128**-0.5 * 2**STATE_EXTRA))
            return {"q": q, "k": k, "v": v, "a0": a[0], "a1": a[1], "b0": b[0], "b1": b[1], "d": (decay * 2**17).round().long(),
                    "n0": n[0], "n1": n[1]}
        # a = scale of V times beta / |k|: the scale of V is vm / 2^(ve + 16).
        a = normalised(vm * beta, ve + 32)
        a = normalised(a[0] * rk[0], a[1] + rk[1])
        # b = decay times beta / |k|^2
        b = normalised(decay * beta, torch.full_like(decay, EXP_FRACTION + 16))
        k2 = normalised(rk[0] * rk[0], 2 * rk[1])
        b = normalised(b[0] * k2[0], b[1] + k2[1])
        # n = 1 / (|q| sqrt(128)); 46341 / 2^16 is 1 / sqrt(2)
        n = normalised(shift(rq[0] * 46341, 16), rq[1] + 3 - STATE_EXTRA)
        return {"q": q, "k": k, "v": v, "a0": a[0], "a1": a[1], "b0": b[0], "b1": b[1], "d": decay, "n0": n[0], "n1": n[1]}

    @staticmethod
    def sweep(given: dict, scenes: list, memories: list | None = None, i: int = 0) -> torch.Tensor:
        """The state unit, token after token, for the tables of all scenes at once. Results in S16.16: positions, 32, 128; and the
        tables after the last token (exact only for the longest scene). With `memories`, the tables start from those kept for
        layer i and are kept again, which needs scenes of the same length."""
        lengths = [len(range(*scene.indices(10**9))) for scene in scenes]
        longest = max(lengths)

        def padded(value: torch.Tensor, empty: int) -> torch.Tensor:  # scenes, longest, ... -> longest, scenes * 32, ...
            parts = [functional.pad(value[scene], (0, 0) * (value.dim() - 1) + (0, longest - len(value[scene])), value=empty) for scene in scenes]
            return torch.stack(parts, 1).flatten(1, 2)

        given = {key: padded(value, unit.FAR if key in ("a1", "b1", "n1") else 0) for key, value in given.items()}
        table, results = unit.Table(len(scenes) * LINEAR_HEADS, given["q"].device), []
        if memories is not None:
            assert len(set(lengths)) == 1, "the tables are exact only for scenes of the same length"
            if ("state", i) in memories[0]:
                for field in ("m", "e", "length"):
                    setattr(table, field, torch.cat([memory[("state", i)][field] for memory in memories]).to(table.m.device, torch.long))
        for t in range(longest):
            g = {key: value[t] for key, value in given.items()}
            table.update(g["k"], g["v"], (g["a0"], g["a1"]), (g["b0"], g["b1"]), g["d"])
            results.append(table.read(g["q"], (g["n0"], g["n1"])))
        if memories is not None:
            assert table.m.abs().max() < 2**31
            for j, memory in enumerate(memories):
                tables = slice(j * LINEAR_HEADS, (j + 1) * LINEAR_HEADS)
                memory[("state", i)] = {field: getattr(table, field)[tables].to("cpu", torch.int32) for field in ("m", "e", "length")}
        found = torch.stack(results).unflatten(1, (len(scenes), LINEAR_HEADS))  # longest, scenes, 32, 128
        return torch.cat([found[:len(range(*scene.indices(10**9))), index] for index, scene in enumerate(scenes)]), table

    # --- model -----------------------------------------------------------------------------------

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """S16.16 from the 4-bit rows of the table."""
        tokens = tokens.cpu()
        rows = self.words[tokens].long() * self.words_coded[tokens].long().repeat_interleave(GROUP, -1)
        return shift(rows.cuda(), -self.words_exponent - 16)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """For the positions in x (S16.16, after the last norm): every word of the vocabulary in S16.16, as floats."""
        a, result, rows = self.blocks(x), [], 16384
        for first in range(0, len(self.words), rows):
            part = Matrix.__new__(Matrix)
            scaled = self.words[first:first + rows].cuda().long() * self.words_coded[first:first + rows].cuda().long().repeat_interleave(GROUP, -1)
            low = ((scaled + 16) & 31) - 16
            part.low, part.high = (y.float().unflatten(1, (-1, BLOCK)).permute(1, 2, 0) for y in (low, (scaled - low) >> 5))
            part.exponent, part.bias = self.words_exponent, torch.zeros(len(scaled), device="cuda", dtype=torch.long)
            self.matrices["logits"] = part
            result.append((Encoder.times(self, "logits", a).double() / 2**16).float())
        del self.matrices["logits"]
        return torch.cat(result, -1)

    def rotation(self, places: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Software prepares these for each position: cos and sin in S2.14 of the 32 angles of the rotated 64 values. `places`:
        3, positions (time, row, column; the same three for words). Angle j follows the time if j % 3 is 0, the row if 1, the
        column if 2."""
        speed = 1e7 ** (-torch.arange(0, ROTATED, 2, dtype=torch.float64, device="cuda") / ROTATED)
        chosen = places.cuda().double()[torch.arange(ROTATED // 2, device="cuda") % 3]  # 32, positions
        angle = (chosen * speed[:, None]).T[:, None]  # positions, 1, 32
        return rounded(angle.cos() * 2**14), rounded(angle.sin() * 2**14)

    @torch.inference_mode()
    def __call__(self, scenes: list[dict]) -> list[torch.Tensor]:
        """Each scene: words, image vectors (float), places (3, positions) and the positions to predict. Returns the
        logarithms of the probabilities at those positions, as the predictions of causes.py."""
        x, cos, sin = [], [], []
        for scene in scenes:
            h = self.embed(scene["words"])
            h[scene["words"].cuda() == scene["image word"]] = rounded(scene["vectors"].cuda().double() * 2**16)
            c, s = self.rotation(scene["places"])
            x.append(h.cpu()), cos.append(c), sin.append(s)
        x = self.forward(x, cos, sin)
        result = []
        for h, scene in zip(x, scenes, strict=True):
            h = self.rmsnorm(h[slice(*scene["predicted"])].cuda(), "norm.weight")
            result.append(self.logits(h).log_softmax(-1))
        return result

    def forward(self, x: list, cos: list, sin: list, memories: list | None = None, together: int = TOGETHER, quiet: bool = False) -> list:
        """All layers, for each scene its x (S16.16, positions, 2,560) and the cos and sin of its places; returns x after the last
        layer. `memories`: for each scene a dict that keeps, layer by layer, what the next positions need (K and V of the normal
        layers; the history of the convolution and the tables of the state unit of the linear ones), and starts from what it holds,
        so that a scene can go on one word at a time as on the board."""
        x = list(x)
        groups = [range(first, min(first + together, len(x))) for first in range(0, len(x), together)]
        for i in range(self.layers):
            self.load(i)
            for group in groups:
                lengths = [len(x[j]) for j in group]
                ranges = [slice(sum(lengths[:n]), sum(lengths[:n + 1])) for n in range(len(lengths))]
                h = torch.cat([x[j] for j in group]).cuda()
                kept = None if memories is None else [memories[j] for j in group]
                if f"layers.{i}.linear_attn.A_log" in self.original:
                    h = self.linear_layer(i, h, ranges, kept)
                else:
                    h = self.attention_layer(i, h, torch.cat([cos[j] for j in group]), torch.cat([sin[j] for j in group]), ranges, kept)
                h = self.mlp(i, h).cpu()
                for j, span in zip(group, ranges, strict=True):
                    x[j] = h[span]
            if not quiet:
                print(f"layer {i}", end=" ", flush=True)
        if not quiet:
            print()
        self.matrices.clear()
        return x

    def mlp(self, i: int, x: torch.Tensor) -> torch.Tensor:
        name = f"layers.{i}."
        h = self.rmsnorm(x, name + "post_attention_layernorm.weight")
        gate = self.function(self.times(name + "mlp.gate_proj", h), "silu")
        up = self.times(name + "mlp.up_proj", h)
        h = saturate(shift(gate * up, 16), 32, self.saturated, "gated")
        return saturate(x + self.times(name + "mlp.down_proj", h), 32, self.saturated, "hidden")


STEPS = ("functions", "gates", "factors", "convolution", "quantise", "rmsnorm")  # can be computed exactly instead, one at a time
SAVED = "data/results/language-scenes-{}.pt"  # the reference predictions, so that a second run only repeats the integers


def distance(expected: torch.Tensor, found: torch.Tensor) -> float:
    return (expected.exp() * (expected - found)).sum(-1).mean().item()


def references(folder: Path, weights: Path, count: int | None) -> tuple[list, list, list]:
    """Predictions of the unrounded model; distances of the simulation of chip35.py, which leaves norms, gates, convolution and
    functions in floating point; and what the integers need: words, image vectors (the same as in the simulation), places."""
    import chip35
    from causes import examples, predictions
    from scenes import loaded as unrounded

    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    texts = examples(processor, "scenes-qwen3.5-4b-chip", enable_thinking=False)[:count]
    model = unrounded(folder)[0]
    original = [predictions(model, *text).half().cpu() for text in texts]
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model = chip35.loaded(folder, weights)
    seen: dict = {}
    model.model.visual.register_forward_hook(lambda module, inputs, output: seen.update(vectors=output.pooler_output.float().cpu()))
    model.model.language_model.rotary_emb.register_forward_pre_hook(lambda module, inputs: seen.update(places=inputs[1][:, 0].cpu()))
    simulated, scenes = [], []
    for text, first in zip(texts, original, strict=True):
        simulated.append(distance(first.cuda().float(), predictions(model, *text)))
        inputs, start = text
        words = inputs["input_ids"][0]
        scenes.append({"words": words, "vectors": seen["vectors"], "places": seen["places"], "image word": model.config.image_token_id,
                       "predicted": (start - 1, len(words) - 2)})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return original, simulated, scenes


def compare(folder: Path, weights: Path, count: int | None = None, exact=()) -> None:
    """Distance of the integers from the unrounded model, against the simulation of chip35.py. Both get the same image vectors."""
    path = Path(SAVED.format(count or "all"))
    if path.exists():
        saved = torch.load(path)
        original, simulated, scenes = saved["original"], saved["simulated"], saved["scenes"]
    else:
        original, simulated, scenes = references(folder, weights, count)
        torch.save({"original": original, "simulated": simulated, "scenes": scenes}, path)
        saved = None
    del saved
    print(f"{len(scenes)} scenes, {sum(len(part) for part in original)} words or parts of words; exact: {', '.join(exact) or 'nothing'}", flush=True)

    language = Language(weights, folder, exact)
    found = language(scenes)
    integers = [distance(first.cuda().float(), result) for first, result in zip(original, found, strict=True)]
    same = sum((first.cuda().argmax(-1) == result.argmax(-1)).sum().item() for first, result in zip(original, found, strict=True))
    before, after = torch.tensor(simulated), torch.tensor(integers)
    more = after - before
    print(f"simulated as before (chip35.py)   distance {before.mean():.4f} from the unrounded model")
    print(f"integers (language.py)            distance {after.mean():.4f}, more: {more.mean():+.4f} +- {more.std() / len(more) ** 0.5:.4f}, "
          f"same first choice {100 * same / sum(len(part) for part in original):.1f}%")
    print("values that overflow:", {name: int(count) for name, count in language.saturated.items() if count} or "none")
    if "state input" in language.sample:
        print("mean size of q, k, v into the state, by layer:", " ".join(f"{q:.2f}/{k:.2f}/{v:.2f}" for q, k, v in language.sample["state input"]))
        print("mean size of its results:", " ".join(f"{x:.4f}" for x in language.sample["state output"]))
    print("distance: Kullback-Leibler divergence, mean over the words of a scene, then over the scenes.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder of the unchanged model")
    parser.add_argument("--weights", type=Path, required=True, help="4-bit weights of chip35.py")
    parser.add_argument("--scenes", type=int, help="only the first so many scenes, for a quick check")
    parser.add_argument("--exact", nargs="*", default=[], choices=STEPS, help="compute these steps exactly instead")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    compare(arguments.model, arguments.weights, arguments.scenes, arguments.exact)


if __name__ == "__main__":
    main()
