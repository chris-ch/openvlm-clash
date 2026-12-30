"""Step 8 of the plan: both stages in integers, together, on the 50 scenes. The image vectors come from the integer encoder
(python/encoder.py) and go into the integer language decoder (python/language.py) as they are, without 4-bit rows, as on the board.

Two results:
- the distance from the unrounded model on the descriptions of the scenes, with three kinds of image vectors into the same integer
  language decoder: of the simulated encoder with 8-bit weights (as language.py measured it), of the simulated encoder with the chip's
  4-bit weights, and of the integer encoder. The limit, fixed before: at most +0.01, nothing overflows. The fair comparison for the
  integer arithmetic is with the 4-bit simulation: the 4-bit weights themselves were measured and accepted on 2026-12-21;
- a description of each scene, written word after word as the board writes it: the prompt at once, then one position for each word,
  each layer keeping K and V, the history of its convolution and its states; each word the best of the whole word table, as the
  Candidates block gives it (S16.8; of equal values the first). To data/results/descriptions-integers.jsonl, to be read.
"""

import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoProcessor, logging

from board_memory import vision
from scenes import examples
from encoder import Encoder
from language import SAVED, Language, distance
from language_memory import best

ENCODED = Path("data/results/encoder-integers-all.pt")  # the image vectors of the integer encoder, so that a second run is quicker
SIMULATED = Path("data/results/encoder-simulated4-all.pt")  # those of the simulated encoder with 4-bit weights
DISTANCES = Path("data/results/together-distances.pt")  # distances of each scene, by kind of image vectors
OUTPUT = Path("data/results/descriptions-integers.jsonl")
SCENES = Path("data/results/scenes-qwen3.5-4b-chip.jsonl")  # the descriptions of the scenes, read by language.py, and their names
STOPS = ("<|im_end|>", "<|endoftext|>")


def image_vectors(model: Path, weights: Path, texts: list) -> dict:
    """The integer encoder on the picture of each scene: image vectors in S16.16, and the values that overflowed."""
    if ENCODED.exists():
        return torch.load(ENCODED)
    source = vision(model)
    encoder = Encoder(source, weights)
    encoder.source = source.model.visual.cuda()
    vectors = []
    with torch.inference_mode():
        for n, (inputs, _) in enumerate(texts):
            vectors.append(encoder(inputs["pixel_values"], inputs["image_grid_thw"]).long().cpu())
            print(f"picture {n}", end=" ", flush=True)
    print()
    found = {"vectors": vectors, "saturated": {name: int(count) for name, count in encoder.saturated.items() if count}}
    del source, encoder
    gc.collect()
    torch.cuda.empty_cache()
    torch.save(found, ENCODED)
    return found


def simulated_vectors(model: Path, weights: Path, texts: list) -> list[torch.Tensor]:
    """Image vectors of the encoder as chip35.py simulates it (bfloat16, values in INT8 with a scale for every 128), with the 4-bit
    weights of the chip and without 4-bit rows, as encoder.py's comparison "integers, vectors not in 4-bit rows" leaves them."""
    if SIMULATED.exists():
        return torch.load(SIMULATED)
    from formats import round_encoder_activations, round_encoder_weights
    from encoder35 import use_weights
    import chip35  # noqa: F401  the attention of the simulated encoder

    source = vision(model)
    source.model.visual = source.model.visual.to("cuda", torch.bfloat16)
    round_encoder_activations(source, 128)
    with torch.inference_mode():
        round_encoder_weights(source)  # the patch embedding keeps 8 bits; the 4-bit weights replace all others
        use_weights(source, weights)
        found = [source.model.visual(inputs["pixel_values"].to("cuda", torch.bfloat16), grid_thw=inputs["image_grid_thw"].cuda())
                 .pooler_output.float().cpu() for inputs, _ in texts]
    del source
    gc.collect()
    torch.cuda.empty_cache()
    torch.save(found, SIMULATED)
    return found


def quality(language: Language, saved: dict, kinds: dict) -> None:
    """Distance from the unrounded model for each kind of image vectors (float, as language.py takes them). Each kind is computed
    once and kept in DISTANCES."""
    scenes, original = saved["scenes"], saved["original"]
    words = sum(len(part) for part in original)
    kept = torch.load(DISTANCES) if DISTANCES.exists() else {}
    for name, vectors in kinds.items():
        if name not in kept:
            language.saturated.clear()
            found = language(scenes if vectors is None else [dict(scene, vectors=v) for scene, v in zip(scenes, vectors, strict=True)])
            kept[name] = {"distances": torch.tensor([distance(first.cuda().float(), result) for first, result in zip(original, found, strict=True)]),
                          "same": sum((first.cuda().argmax(-1) == result.argmax(-1)).sum().item() for first, result in zip(original, found, strict=True)),
                          "overflows": {k: int(v) for k, v in language.saturated.items() if v}}
            torch.save(kept, DISTANCES)
            del found
            gc.collect()
    first = next(iter(kinds))
    for name in kinds:
        d = kept[name]["distances"]
        for other in [first, "simulated 4-bit encoder"] if name != first else []:
            if other in kept and other != name:
                more = d - kept[other]["distances"]
                print(f"    {name} against {other}: more {more.mean():+.4f} +- {more.std() / len(more) ** 0.5:.4f}")
        print(f"{name:<24} distance {d.mean():.4f}, same first choice {100 * kept[name]['same'] / words:.1f}%; "
              f"overflows in the language decoder: {kept[name]['overflows'] or 'none'}", flush=True)


@torch.inference_mode()
def described(language: Language, scenes: list, vectors: list, stops: set, limit: int, shown=None) -> list[list[int]]:
    """For each scene the words of its description, as the board would choose them, without the stop word. `shown`, if given,
    receives each new word of the first scene instead of the progress of all of them."""
    memories = [{} for _ in scenes]
    x, cos, sin, places = [], [], [], []
    for scene, v in zip(scenes, vectors, strict=True):
        prompt = scene["predicted"][0] + 1  # the last position of the prompt gives the first word of the answer
        words = scene["words"][:prompt]
        h = language.embed(words)
        h[words.cuda() == scene["image word"]] = v.cuda().long()
        c, s = language.rotation(scene["places"][:, :prompt])
        x.append(h.cpu()), cos.append(c), sin.append(s), places.append(scene["places"][:, prompt - 1])
        assert torch.equal(scene["places"][:, prompt], places[-1] + 1), "after the prompt, each word is one place further"
    assert len({len(h) for h in x}) == 1, "the states are exact for prompts of the same length"
    last = [h[-1:] for h in language.forward(x, cos, sin, memories, quiet=shown is not None)]
    answers, active = [[] for _ in scenes], list(range(len(scenes)))
    while active:
        lists = best(language, torch.cat([last[j] for j in active]), len(language.words))
        still = []
        for j, candidates in zip(active, lists, strict=True):
            word = candidates[0][0]
            if word not in stops:
                answers[j].append(word)
                if shown is not None and j == 0:
                    shown(word)
                if len(answers[j]) < limit:
                    still.append(j)
        active = still
        if not active:
            break
        new = [language.embed(torch.tensor([answers[j][-1]])).cpu() for j in active]
        rotations = [language.rotation((places[j] + len(answers[j]))[:, None]) for j in active]
        out = language.forward(new, [c for c, _ in rotations], [s for _, s in rotations], [memories[j] for j in active],
                               together=len(active), quiet=True)
        for j, h in zip(active, out, strict=True):
            last[j] = h
        if shown is None:
            print(f"word {max(len(a) for a in answers)}: {len(active)} scenes go on", flush=True)
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("data/qwen3.5-4b"), help="folder of the unchanged model")
    parser.add_argument("--weights", type=Path, default=Path("data/qwen3.5-4b-chip/weights.safetensors"), help="4-bit weights of the language decoder")
    parser.add_argument("--encoder", type=Path, default=Path("data/qwen3.5-4b-chip/encoder.safetensors"), help="4-bit weights of the encoder")
    parser.add_argument("--scenes", type=int, help="only the first so many scenes, for a quick check (descriptions only)")
    parser.add_argument("--words", type=int, default=120, help="most words of a description, as host/describe.py")
    parser.add_argument("--no-distance", action="store_true", help="only the descriptions")
    parser.add_argument("--no-descriptions", action="store_true", help="only the distance")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()

    processor = AutoProcessor.from_pretrained(arguments.model, local_files_only=True)
    texts = examples(processor, SCENES.stem, enable_thinking=False)
    encoded = image_vectors(arguments.model, arguments.encoder, texts)
    vectors = encoded["vectors"][:arguments.scenes]
    print("values that overflow in the encoder:", encoded["saturated"] or "none", flush=True)
    simulated = None if arguments.no_distance or arguments.scenes else simulated_vectors(arguments.model, arguments.encoder, texts)
    saved = torch.load(SAVED.format("all"))
    language = Language(arguments.weights, arguments.model)
    if not arguments.no_distance and arguments.scenes is None:
        quality(language, saved, {"simulated 8-bit encoder": None, "simulated 4-bit encoder": simulated,
                                  "integer encoder": [v.double() / 2**16 for v in vectors]})
    if arguments.no_descriptions:
        return
    del saved["original"]
    gc.collect()

    tokenizer = processor.tokenizer
    stops = {tokenizer.convert_tokens_to_ids(word) for word in STOPS}
    language.saturated.clear()
    answers = described(language, saved["scenes"][:len(vectors)], vectors, stops, arguments.words)
    print("values that overflow in the language decoder:", {k: int(v) for k, v in language.saturated.items() if v} or "none")
    lines = []
    for line, words in zip(SCENES.read_text().splitlines(), answers):
        scene = json.loads(line)
        text = tokenizer.decode(words)
        lines.append(json.dumps({"id": scene["id"], "description": text, "words": len(words), "ended": len(words) < arguments.words}))
        print(f"{scene['id']}: {text}\n")
    OUTPUT.write_text("".join(line + "\n" for line in lines))
    print(f"{OUTPUT}: {len(lines)} descriptions")

if __name__ == "__main__":
    main()
