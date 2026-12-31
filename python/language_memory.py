"""The memory of the planned board for a small language decoder: real weights of the first four layers of Qwen3.5-4B (three linear,
one normal), the words of a short text, the first rows of the word table, and what the memory holds after each of two passes. For the test of the hardware's order of
work (haskell/test/OpenVLM/LanguageLayersSpec.hs). `--only-mlp`, `--normal` and `--linear` write smaller cases for the parts of that test.

The first pass takes positions 0 to 3, the second positions 4 and 5. Between them, the state of the linear layers, the history of their
convolution, and K and V of the normal layer stay in memory, as on the board. After each pass, best-first.txt and best-second.txt
give the 20 best words of each position of the pass, among the first rows of the table, as the Candidates block gives them.

Memory is counted in beats of 64 bytes, numbers are little-endian, element 0 first. The layout is in doc/language-order.md.
"""

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from encoder import Encoder, Matrix
from encoder_memory import beats, matrix_beats, words
from integer import rounded
from language import KV_HEADS, LINEAR_HEADS, SAVED, WIDTH, Language
from state import EXPONENT_MAX

LAYERS, POSITIONS, FIRST_PASS = 4, 6, 4
CONTEXT = 64  # positions for which K and V have room
TEXT = "Describe this picture in one sentence."
LINEAR = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
NORMAL = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
WORDS = 16384  # rows of the word table in the test memory, of 248,320: enough to check the order of work, quick to simulate
PART = 16384  # rows of the word table at a time, in Python
BEST = 20
LOGIT_BITS = 24  # the best words of openllm-clash: S16.8


def is_linear(i: int) -> bool:
    return i % 4 != 3


def layer_parts(language: Language, i: int) -> list[np.ndarray]:
    """The weights of layer i in the order of the memory: the exponents of its matrices, its norms, its small constants, its matrices."""
    name = f"layers.{i}."
    if is_linear(i):
        a = name + "linear_attn."
        matrices = [language.matrices[a + m] for m in LINEAR] + [language.matrices[name + "mlp." + m] for m in MLP]
        m, e = language.rate
        assert 0 <= e.min() and e.max() < 32 and m.max() < 2**17
        constants = [beats(words(language.norms[a + "norm.weight"])), beats(language.conv.cpu().numpy().astype("<i2")),
                     beats(words(language.time_bias)), beats((m | e << 17).cpu().numpy().astype("<u4"))]
    else:
        a = name + "self_attn."
        matrices = [language.matrices[a + m] for m in NORMAL] + [language.matrices[name + "mlp." + m] for m in MLP]
        constants = [beats(words(language.norms[a + "q_norm.weight"])), beats(words(language.norms[a + "k_norm.weight"]))]
    exponents = beats(np.array([m.exponent for m in matrices], np.int8))
    norms = [beats(words(language.norms[name + n + ".weight"])) for n in ("input_layernorm", "post_attention_layernorm")]
    return [exponents, *norms, *constants, *(matrix_beats(m) for m in matrices)]


class Layout:
    def __init__(self, language: Language, chosen: list[int], context: int = CONTEXT, word_count: int = WORDS) -> None:
        self.layer_sizes = []
        for i in chosen:
            language.load(i)
            self.layer_sizes.append(sum(len(part) for part in layer_parts(language, i)))
        layers = len(chosen)
        self.first_layer, self.layers, self.linear = chosen[0], layers, sum(is_linear(i) for i in chosen)
        self.context = context
        self.weights = 0
        self.hidden = sum(self.layer_sizes)                       # x: 160 beats per position
        self.angles = self.hidden + 160 * context                  # cos and sin: 4 beats per position
        self.keys = self.angles + 4 * context                      # [normal layer][K and V head][position]: 4 beats each
        self.values = self.keys + 4 * KV_HEADS * context * (layers - self.linear)
        self.key_scales = self.values + 4 * KV_HEADS * context * (layers - self.linear)   # 32 to a beat
        self.value_scales = self.key_scales + KV_HEADS * context // 32 * (layers - self.linear)
        self.states = self.value_scales + KV_HEADS * context // 32 * (layers - self.linear)  # [linear layer][table]: 516 beats
        self.history = self.states + 516 * LINEAR_HEADS * self.linear                       # [linear layer]: 3 x 512 beats
        self.words = self.history + 3 * 512 * self.linear                               # exponent, final norm, then the rows
        self.word_count = word_count
        self.size = self.words + 1 + 160 + 22 * word_count

    def fields(self) -> dict[str, int]:
        names = ("first_layer", "layers", "weights", "hidden", "angles", "keys", "values", "key_scales", "value_scales", "states", "history", "words", "word_count", "size")
        return {"context": self.context, **{name: getattr(self, name) for name in names}, "layer_sizes": self.layer_sizes}


def run(language: Language, chosen: list[int], x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, only_mlp: bool) -> torch.Tensor:
    """The chosen layers over all positions of x at once, as language.py runs a scene. `only_mlp`: each layer is only its MLP."""
    language.capture, language.sample = True, {}
    h, scenes = x.cuda(), [slice(0, len(x))]
    for i in chosen:
        language.load(i)
        if not only_mlp:
            h = language.linear_layer(i, h, scenes) if is_linear(i) else language.attention_layer(i, h, cos, sin, scenes)
        h = language.mlp(i, h)
    return h


def word_beats(language: Language, rows: int) -> np.ndarray:
    """The exponent of the word table, the norm after the last layer, and its first rows as the engine reads any matrix."""
    parts = [beats(np.array([language.words_exponent], np.int8)), beats(words(language.norms["norm.weight"]))]
    for first in range(0, rows, PART):
        last = min(rows, first + PART)
        parts.append(matrix_beats(SimpleNamespace(integers=language.words[first:last], coded=language.words_coded[first:last],
                                                  bias=torch.zeros(last - first, dtype=torch.long))))
    return np.concatenate(parts)


def best(language: Language, x: torch.Tensor, rows: int) -> list[list[tuple[int, int]]]:
    """For each position of x (after the last layer): the BEST largest values of the first rows of the word table, S16.8, as (word,
    value); the largest first, and of equal values the word that comes first."""
    a, values = language.blocks(language.rmsnorm(x.cuda(), "norm.weight")), []
    for first in range(0, rows, PART):
        last = min(rows, first + PART)
        table = Matrix.__new__(Matrix)
        scaled = language.words[first:last].cuda().long() * language.words_coded[first:last].cuda().long().repeat_interleave(32, -1)
        low = ((scaled + 16) & 31) - 16
        table.low, table.high = (y.float().unflatten(1, (-1, 128)).permute(1, 2, 0) for y in (low, (scaled - low) >> 5))
        table.exponent, table.bias = language.words_exponent - 8, torch.zeros(last - first, device="cuda", dtype=torch.long)  # 8 fraction bits
        language.matrices["words"] = table
        values.append(Encoder.times(language, "words", a).clamp(-2 ** (LOGIT_BITS - 1), 2 ** (LOGIT_BITS - 1) - 1).cpu().numpy())
    del language.matrices["words"]
    result = []
    for row in np.concatenate(values, -1):
        order = np.lexsort((np.arange(rows), -row))[:BEST]
        result.append([(int(i), int(row[i])) for i in order])
    return result


def remembered(memory: np.ndarray, layout: Layout, language: Language, chosen: list[int], positions: int) -> None:
    """The state, the history and K and V after `positions` positions, from the last run."""
    linear = normal = 0
    for i in chosen:
        if is_linear(i):
            table = language.sample[f"state {i}"]
            for t in range(LINEAR_HEADS):
                start = layout.states + 516 * (LINEAR_HEADS * linear + t)
                assert table.m.abs().max() < 2**15 and table.length.max() < 16
                memory[start : start + 512] = beats(table.m[t].cpu().numpy().astype("<i2"))
                memory[start + 512 : start + 516] = beats(((table.e[t] & 255) | table.length[t] << 8).cpu().numpy().astype("<u2"))
            history = language.sample[f"history {i}"][-3:]  # the oldest first
            start = layout.history + 3 * 512 * linear
            memory[start : start + 3 * 512] = beats(words(history))
            linear += 1
        else:
            for (integers, mantissa, exponent), place, scales in zip(language.sample[f"cache {i}"], (layout.keys, layout.values),
                                                                    (layout.key_scales, layout.value_scales), strict=True):
                assert mantissa.max() < 2**11 and -16 <= exponent.min() and exponent.max() < 16
                for h in range(KV_HEADS):
                    head = KV_HEADS * normal + h
                    c = layout.context
                    memory[place + 4 * (head * c) : place + 4 * (head * c + positions)] = beats(integers[:, h].cpu().numpy().astype(np.int8))
                    entries = np.zeros(c, "<u2")
                    entries[:positions] = (mantissa[:, h, 0] | (exponent[:, h, 0] & 31) << 11).cpu().numpy()
                    memory[scales + head * c // 32 : scales + (head + 1) * c // 32] = beats(entries)
            normal += 1


def initial(language: Language, layout: Layout, chosen: list[int], x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> np.ndarray:
    """The memory before the first pass: weights, word table, x, cos and sin of every position, and an empty state."""
    memory = np.zeros((layout.size, 64), np.uint8)
    start = layout.weights
    for n, i in enumerate(chosen):
        language.load(i)
        parts = np.concatenate(layer_parts(language, i))
        assert len(parts) == layout.layer_sizes[n]
        memory[start : start + len(parts)] = parts
        start += len(parts)
    table = word_beats(language, layout.word_count)
    memory[layout.words : layout.words + len(table)] = table
    angles = torch.stack((cos[:, 0, 0::2], sin[:, 0, 0::2], cos[:, 0, 1::2], sin[:, 0, 1::2]), -1)  # cos, sin of 2j and of 2j + 1
    memory[layout.angles : layout.angles + 4 * len(x)] = beats(words(angles))
    memory[layout.hidden : layout.hidden + 160 * len(x)] = beats(words(x))
    empty = np.zeros(128, "<u2") | EXPONENT_MAX
    for t in range(LINEAR_HEADS * layout.linear):
        memory[layout.states + 516 * t + 512 : layout.states + 516 * t + 516] = beats(empty)
    return memory


def layout_text(layout: Layout, extra: str) -> str:
    return "name layout: 0\n" + "".join(f"{key}: {' '.join(map(str, value)) if isinstance(value, list) else value}\n"
                                         for key, value in layout.fields().items()) + extra


def written(language: Language, folder: Path, tokens: torch.Tensor, chosen: list[int], only_mlp: bool) -> None:
    layout = Layout(language, chosen)
    x = language.embed(tokens)
    places = torch.arange(POSITIONS).expand(3, -1)  # words only: time, row and column are the position
    cos, sin = language.rotation(places)
    memory = initial(language, layout, chosen, x, cos, sin)
    folder.mkdir(parents=True, exist_ok=True)
    memory.tofile(folder / "before.bin")
    before, done = None, 0
    for name, count in (("first", FIRST_PASS), ("second", POSITIONS)):
        h = run(language, chosen, x[:count], cos[:count], sin[:count], only_mlp)
        if before is not None:  # a later position changes nothing before it, so the second pass leaves the first one's results alone
            assert torch.equal(h[:len(before)], before)
        before = h
        memory[layout.hidden : layout.hidden + 160 * count] = beats(words(h))
        if not only_mlp:
            remembered(memory, layout, language, chosen, count)
        memory.tofile(folder / f"after-{name}.bin")
        lists = best(language, h[done:count], WORDS)
        (folder / f"best-{name}.txt").write_text("".join(f"{word} {value}\n" for words_ in lists for word, value in words_))
        done = count
    (folder / "layout.txt").write_text(layout_text(layout, f"positions: {POSITIONS}\nfirst: {FIRST_PASS}\n"))
    print(f"{folder}: layers {chosen[0]} to {chosen[-1]}, {POSITIONS} positions in passes of {FIRST_PASS} and {POSITIONS - FIRST_PASS}, "
          f"{layout.size * 64 / 1e6:.0f} MB of memory; overflows: {[k for k, v in language.saturated.items() if v] or 'none'}")


def scene(language: Language, folder: Path, index: int, answer: int, positions: int | None = None, layers: int | None = None,
          picture: tuple | None = None) -> None:
    """All 32 layers and the whole word table on one of the 50 scenes, as the board would run it: the prompt in passes of four
    positions, with the word table only in the last; then one pass for each of the first `answer` words of the answer, each with the
    word table. The words of the answer are those of the scene, not chosen, so that a difference cannot carry on. To look for a
    difference: only the first `positions` of the prompt, with no answer, and only the first `layers` layers. With a picture, the
    encoder still writes all its vectors, and the memory has room for them.

    `picture`: the image vectors of the integer encoder (S16.16), and the layout and the memory before and after of that encoder, from
    encoder_memory.memories. The vectors go into x as they are, in place of the saved ones; the encoder's memory follows the language
    decoder's, without its own place for the vectors: it writes them straight into x, where they are 0 before."""
    saved = SAVED.format(2) if index < 2 and Path(SAVED.format(2)).exists() else SAVED.format("all")
    chosen_scene = torch.load(saved)["scenes"][index]
    tokens, predicted = chosen_scene["words"], chosen_scene["predicted"]
    prompt = predicted[0] + 1                      # the last position of the prompt gives the first word of the answer
    answer = min(answer, predicted[1] - predicted[0])
    if positions:
        prompt, answer = positions, 0
    end = prompt + answer
    x = language.embed(tokens[:end])
    image = tokens[:end].cuda() == chosen_scene["image word"]
    if picture:
        x[image] = picture[0][:int(image.sum())].to(x)
    else:
        x[image] = rounded(chosen_scene["vectors"][:int(image.sum())].cuda().double() * 2**16)
    cos, sin = language.rotation(chosen_scene["places"][:, :end])
    chosen = list(range(layers or language.layers))
    # The encoder writes all image vectors, also those after the positions that the language decoder reads here.
    where = (tokens.cuda() == chosen_scene["image word"]).nonzero().flatten().tolist()
    room = max(end, where[-1] + 1) if picture else end
    layout = Layout(language, chosen, -(-room // 32) * 32, len(language.words))
    memory = initial(language, layout, chosen, x, cos, sin)
    extra = f"positions: {end}\n"
    if picture:
        _, places, encoder_before, encoder_after = picture
        assert where == list(range(where[0], where[0] + len(where))), "the image vectors follow each other"
        memory[layout.hidden + 160 * where[0] : layout.hidden + 160 * (where[-1] + 1)] = 0
        memory = np.concatenate((memory, encoder_before[:places.vectors]))
        fields = {**places.fields(), "vectors": layout.hidden + 160 * where[0], "size": places.vectors}
        extra += "".join(f"encoder_{key}: {value + (layout.size if key not in ('patches', 'layers', 'vectors') else 0)}\n"
                         for key, value in fields.items())
        extra += f"total: {len(memory)}\n"
        folder.mkdir(parents=True, exist_ok=True)
        beats(words(picture[0])).tofile(folder / "vectors.bin")   # x of the picture, after the encoder
    folder.mkdir(parents=True, exist_ok=True)
    memory.tofile(folder / "before.bin")
    if picture:
        memory = memory[:layout.size]
    passes = [(first, min(4, prompt - first), first + 4 >= prompt) for first in range(0, prompt, 4)]
    passes += [(p, 1, True) for p in range(prompt, end)]
    h = run(language, chosen, x, cos, sin, False)
    if picture:  # the image vectors as the encoder wrote them, then what the passes leave
        memory[layout.hidden + 160 * where[0] : layout.hidden + 160 * (where[-1] + 1)] = beats(words(picture[0]))
    memory[layout.hidden : layout.hidden + 160 * end] = beats(words(h))
    remembered(memory, layout, language, chosen, end)
    if picture:
        memory = np.concatenate((memory, encoder_after[:places.vectors]))
    memory.tofile(folder / "after.bin")
    wanted = torch.tensor([p for first, count, w in passes if w for p in range(first, first + count)])
    lists = best(language, h[wanted], layout.word_count)
    (folder / "best.txt").write_text("".join(f"{word} {value}\n" for words_ in lists for word, value in words_))
    (folder / "passes.txt").write_text("".join(f"{first} {count} {int(w)}\n" for first, count, w in passes))
    (folder / "layout.txt").write_text(layout_text(layout, extra))
    chosen_words = [lst[0][0] for lst in lists[-answer - 1:]]  # after the last position of the prompt, and after each word
    print(f"{folder}: scene {index}, {prompt} positions of prompt in {len(passes) - answer} passes, then {answer} words in a pass each; "
          f"{layout.size * 64 / 1e9:.2f} GB of memory; first choices {chosen_words}, the words of the scene {tokens[prompt:end + 1].tolist()}; "
          f"overflows: {[k for k, v in language.saturated.items() if v] or 'none'}")


def encoded(model: Path, weights: Path, index: int, layers: int | None = None) -> tuple:
    """The integer encoder of encoder.py on the picture of scene `index`, with all its layers or only the first `layers`: its image
    vectors in S16.16, and its layout and memory before and after, for `scene`."""
    from scenes import examples
    from encoder_memory import memories

    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    source = AutoModelForImageTextToText.from_pretrained(model, local_files_only=True, dtype=torch.float32, device_map="cpu").eval()
    encoder = Encoder(source, weights)
    encoder.source = source.model.visual.cuda()
    inputs = examples(processor, "scenes-qwen3.5-4b-chip", enable_thinking=False)[index][0]
    encoder(inputs["pixel_values"], inputs["image_grid_thw"])
    layout, before, after = memories(encoder, len(encoder.inputs[0]), encoder.layers if layers is None else layers)
    vectors = torch.from_numpy(after[layout.vectors : layout.size].copy().view("<i4").reshape(-1, 2560))
    del source, encoder
    gc.collect()
    torch.cuda.empty_cache()
    return vectors, layout, before, after


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("data/qwen3.5-4b"))
    parser.add_argument("--weights", type=Path, default=Path("data/qwen3.5-4b-chip/weights.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("data/results/language-memory"))
    parser.add_argument("--only-mlp", action="store_true", help="each layer only its MLP, for the first test of the sequencer; to OUTPUT-mlp")
    parser.add_argument("--normal", action="store_true", help="only layer 3, the first normal attention layer, whole; to OUTPUT-normal")
    parser.add_argument("--linear", action="store_true", help="only layer 0, a linear attention layer, whole; to OUTPUT-linear")
    parser.add_argument("--scene", type=int, help="all layers and the whole word table on this one of the 50 scenes (after make chip35-language); "
                        "to OUTPUT-scene")
    parser.add_argument("--answer", type=int, default=4, help="with --scene: words of the answer after the prompt, one pass each (78 for the whole of scene 0)")
    parser.add_argument("--positions", type=int, help="with --scene: only so many positions of the prompt, and no answer; to OUTPUT-scene-LAYERS-POSITIONS")
    parser.add_argument("--layers", type=int, help="with --scene: only so many layers")
    parser.add_argument("--picture", action="store_true", help="with --scene: the image vectors of the integer encoder, and its memory "
                        "too, for the test of both stages; to OUTPUT-picture")
    parser.add_argument("--encoder-layers", type=int, help="with --picture: only so many layers of the encoder (24), for a quick test")
    parser.add_argument("--encoder", type=Path, default=Path("data/qwen3.5-4b-chip/encoder.safetensors"), help="4-bit weights of the encoder")
    arguments = parser.parse_args()
    if arguments.scene is not None:
        part = f"-{arguments.layers or 32}-{arguments.positions}" if arguments.positions or arguments.layers else ""
        picture = encoded(arguments.model, arguments.encoder, arguments.scene, arguments.encoder_layers) if arguments.picture else None
        if arguments.encoder_layers is not None:
            part += f"-{arguments.encoder_layers}"
        name = arguments.output.name + ("-picture" if picture else "-scene") + part
        scene(Language(arguments.weights, arguments.model), arguments.output.with_name(name), arguments.scene,
              arguments.answer, arguments.positions, arguments.layers, picture)
        return
    tokens = torch.tensor(AutoTokenizer.from_pretrained(arguments.model)(TEXT)["input_ids"][:POSITIONS])
    assert len(tokens) == POSITIONS, tokens
    suffix = "-mlp" if arguments.only_mlp else "-normal" if arguments.normal else "-linear" if arguments.linear else ""
    folder = arguments.output.with_name(arguments.output.name + suffix)
    chosen = [3] if arguments.normal else [0] if arguments.linear else list(range(LAYERS))
    written(Language(arguments.weights, arguments.model), folder, tokens, chosen, arguments.only_mlp)


if __name__ == "__main__":
    main()
