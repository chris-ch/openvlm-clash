"""The memory of the planned board for a small vision encoder: real weights of the first layers and of the start and the end, the
colours of a few real patches, and what the memory holds once the encoder is done. For the test of the hardware's order of work
(haskell/test/OpenVLM/LayersSpec.hs).

Memory is counted in beats of 64 bytes, numbers are little-endian, element 0 first. The layout is in doc/encoder-order.md.
"""

from pathlib import Path

import numpy as np
import torch

from encoder import HEAD, HEADS, PIXEL, WIDTH, Encoder, Matrix
from integer import shift

PATCHES, LAYERS = 8, 2
OUT = 2560  # values of an image vector
MATRICES = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
NORMS = ("norm1", "norm2")
LAYER_BEATS = 1 + 4 * 64 + 3072 * 9 + 1024 * 9 + 4096 * 9 + 1024 * 35
ENDS = ("patch", "merger.linear_fc1", "merger.linear_fc2")
ENDS_BEATS = 1 + 2 * 64 + 1024 * 13 + 4096 * 35 + OUT * 35  # exponents, the norm of the merger, then the three matrices


def beats(data: np.ndarray) -> np.ndarray:
    """Bytes, padded to whole beats."""
    data = np.ascontiguousarray(data).view(np.uint8).ravel()
    return np.concatenate((data, np.zeros(-len(data) % 64, np.uint8))).reshape(-1, 64)


def matrix_beats(matrix: Matrix) -> np.ndarray:
    """Rows as Matrix.beats lays them out: scales and bias, then 128 weights per beat."""
    weights = matrix.integers.cpu().numpy().astype(np.uint8) & 15
    body = (weights[:, 0::2] | weights[:, 1::2] << 4).astype(np.uint8)
    head = np.concatenate((matrix.coded.cpu().numpy(), matrix.bias.cpu().numpy().astype("<i4")[:, None].view(np.uint8)), 1)
    head = np.concatenate((head, np.zeros((len(head), -head.shape[1] % 64), np.uint8)), 1)
    return np.concatenate((head, body), 1).reshape(-1, 64)


def words(x: torch.Tensor) -> np.ndarray:
    return x.cpu().numpy().astype("<i4")


class Layout:
    def __init__(self, patches: int, layers: int) -> None:
        self.patches, self.layers, self.blocks = patches, layers, -(-patches // 32)
        self.weights = 0
        self.ends = layers * LAYER_BEATS
        self.colours = self.ends + ENDS_BEATS
        self.positions = self.colours + 12 * patches
        self.hidden = self.positions + 64 * patches
        self.angles = self.hidden + 65 * patches
        self.queries = self.angles + 4 * patches
        self.keys = self.queries + 17 * patches
        self.values = self.keys + HEADS * patches
        self.key_scales = self.values + HEADS * patches
        self.value_scales = self.key_scales + HEADS * self.blocks
        self.vectors = self.value_scales + HEADS * self.blocks
        self.size = self.vectors + OUT // 16 * (patches // 4)

    def fields(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in ("patches", "layers", "weights", "ends", "colours", "positions", "hidden", "angles", "queries", "keys", "values",
                                                    "key_scales", "value_scales", "vectors", "size")}


def hidden(memory: np.ndarray, layout: Layout, x: torch.Tensor) -> None:
    for p in range(layout.patches):
        start = layout.hidden + 65 * p
        memory[start : start + 64] = beats(words(x[p]))
        memory[start + 64] = beats(words(shift(x[p].sum(), 10)[None]))[0]


def heads(memory: np.ndarray, layout: Layout, q, k, v) -> None:
    """Q of each patch with its 16 scales; K and V head by head, with scales of 16 bits."""
    for p in range(layout.patches):
        start = layout.queries + 17 * p
        memory[start : start + 16] = beats(q[0][p].cpu().numpy().astype(np.int8))
        assert q[1][p].max() < 2**16 and -32 <= q[2][p].min() and q[2][p].max() < 32
        memory[start + 16] = beats((q[1][p] | (q[2][p] & 63) << 16).cpu().numpy().astype("<u4"))[0]
    for (integers, mantissa, exponent), place, scales in ((k, layout.keys, layout.key_scales), (v, layout.values, layout.value_scales)):
        assert mantissa.max() < 2**11 and -16 <= exponent.min() and exponent.max() < 16
        for h in range(HEADS):
            memory[place + h * layout.patches : place + (h + 1) * layout.patches] = beats(integers[:, h].cpu().numpy().astype(np.int8))
            entries = (mantissa[:, h] | (exponent[:, h] & 31) << 11).cpu().numpy().astype("<u2")
            memory[scales + h * layout.blocks : scales + (h + 1) * layout.blocks] = beats(entries)


def written(encoder: Encoder, name: Path, patches: int = PATCHES, layers: int = LAYERS) -> None:
    """name.bin: the memory before; name-after.bin: after the encoder; name.txt: the layout. `patches` a multiple of 4."""
    layout, before, memory = memories(encoder, patches, layers)
    name.parent.mkdir(parents=True, exist_ok=True)
    before.tofile(name.with_suffix(".bin"))
    memory.tofile(name.parent / (name.name + "-after.bin"))
    name.with_suffix(".txt").write_text("name layout: 0\n" + "".join(f"{key}: {value}\n" for key, value in layout.fields().items()))
    print(f"{name}: {patches} patches, {layers} layers, {layout.size * 64 / 1e6:.1f} MB of memory")


def fixed(encoder: Encoder, layout: Layout, learned: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> np.ndarray:
    """The memory without a picture: the weights of the layers, of the start and of the end, and what depends only on the size of
    the picture: the learned positions and the angles of the patches."""
    memory = np.zeros((layout.size, 64), np.uint8)
    for i in range(layout.layers):
        start, block = layout.weights + i * LAYER_BEATS, f"blocks.{i}."
        exponents = np.array([encoder.matrices[block + m].exponent for m in MATRICES], np.int8)
        parts = [beats(exponents)]
        for norm in NORMS:
            parts += [beats(words(encoder.norms[block + norm][:WIDTH])), beats(words(encoder.offsets[block + norm]))]
        parts += [matrix_beats(encoder.matrices[block + m]) for m in MATRICES]
        memory[start : start + LAYER_BEATS] = np.concatenate(parts)
    exponents = np.array([encoder.matrices[m].exponent for m in ENDS], np.int8)
    assert all(0 <= PIXEL[1] - e < 64 for e in exponents[:1])  # how far the engine shifts the sums of the patch matrix
    parts = [beats(exponents), beats(words(encoder.norms["merger.norm"][:WIDTH])), beats(words(encoder.offsets["merger.norm"]))]
    memory[layout.ends : layout.colours] = np.concatenate(parts + [matrix_beats(encoder.matrices[m]) for m in ENDS])
    memory[layout.positions : layout.hidden] = beats(words(learned))
    angles = torch.stack((cos[:, 0, 0::2], sin[:, 0, 0::2], cos[:, 0, 1::2], sin[:, 0, 1::2]), -1)  # cos, sin of 2j and of 2j + 1
    memory[layout.angles : layout.queries] = beats(words(angles))
    return memory


def memories(encoder: Encoder, patches: int, layers: int) -> tuple[Layout, np.ndarray, np.ndarray]:
    """The layout, the memory before and the memory after the encoder, from the picture it last saw."""
    layout = Layout(patches, layers)
    colours, learned = (part[:patches] for part in encoder.inputs)
    x, cos, sin = (part[:patches] for part in encoder.sample["start"])
    memory = fixed(encoder, layout, learned, cos, sin)
    memory[layout.colours : layout.positions] = beats(colours.cpu().numpy().astype(np.uint8))
    one = encoder.matrices["blocks.0.attn.qkv"]
    for row in (0, 1234):  # the same layout as the beats of the test of the engine
        expected = one.beats(row)
        found = matrix_beats(one)[row * 9 : row * 9 + 9]
        assert [int.from_bytes(b.tobytes(), "little") for b in found] == expected
    assert torch.equal(x, encoder.start(colours) + learned)
    before = memory.copy()
    for i in range(layers):
        x = encoder.layer(i, x, cos, sin)
    hidden(memory, layout, x)
    if layers:
        heads(memory, layout, *encoder.last)
    memory[layout.vectors : layout.size] = beats(words(encoder.merger(x)))
    assert HEAD == 64
    return layout, before, memory
