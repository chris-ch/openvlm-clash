"""One picture to its description, or to the answer to a question, by Qwen3.5-4B in the integers of the chip: the integer encoder
(encoder.py) gives the image vectors, the integer language decoder (language.py) reads the prompt at once and then writes one word
after the other, each the best of the whole word table, as the board does. Needs the GPU, and the 4-bit weights of
`make chip35-model` and `make chip35-encoder`.

With --expected FOLDER it also saves what the board must find for this picture (`make board-expected`, for the report of the
package): the colours that go into the encoder (colours.bin), the image vectors that come out of it (vectors.bin, as the encoder
writes them into the memory) and the rows of the words of the answer (words.txt, without the stop word).
"""

import argparse
import contextlib
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, logging

from board_memory import vision
from descriptions import STOPS, described
from encoder import Encoder
from encoder_memory import beats, words as integers
from formats import SIDE, VECTORS, load_image
from language import Language
from scenes import DESCRIBE

GRID = 16  # image vectors along each side of the picture


def places(words: torch.Tensor, image_word: int) -> torch.Tensor:
    """Time, row and column of each position, and of one more, as host/prompt.py gives them: the words before the picture count
    up, the image vectors keep the time of the first and take their row and column, the words after go on from the largest."""
    first = int((words == image_word).nonzero()[0])
    after = len(words) - first - VECTORS + 1
    found = [(p, p, p) for p in range(first)]
    found += [(first, first + v // GRID, first + v % GRID) for v in range(VECTORS)]
    found += [(first + GRID + p,) * 3 for p in range(after)]
    return torch.tensor(found).T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture", type=Path)
    parser.add_argument("--question", default=DESCRIBE)
    parser.add_argument("--json", action="store_true", help="one line of JSON instead of the text")
    parser.add_argument("--words", type=int, default=120, help="most words of the answer, as on the board")
    parser.add_argument("--model", type=Path, default=Path("data/qwen3.5-4b"), help="folder of the unchanged model")
    parser.add_argument("--weights", type=Path, default=Path("data/qwen3.5-4b-chip/weights.safetensors"), help="4-bit weights of the language decoder")
    parser.add_argument("--encoder", type=Path, default=Path("data/qwen3.5-4b-chip/encoder.safetensors"), help="4-bit weights of the encoder")
    parser.add_argument("--expected", type=Path, help="folder for what the board must find: colours, image vectors, words")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    began = time.monotonic()

    processor = AutoProcessor.from_pretrained(arguments.model, local_files_only=True)
    image = load_image(arguments.picture).resize((SIDE, SIDE), Image.Resampling.BICUBIC)
    question = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": arguments.question}]}
    inputs = processor.apply_chat_template(
        [question], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False,
        processor_kwargs={"images_kwargs": {"do_resize": False}})

    tokenizer = processor.tokenizer
    written: list[int] = []
    printed = ""
    out = sys.stdout  # the answer goes here, while the model library's output goes to stderr

    def shown(word: int) -> None:
        """Each word as soon as it is chosen, as the board writes it; nothing while a character is incomplete."""
        nonlocal printed
        written.append(word)
        text = tokenizer.decode(written).lstrip()
        if not arguments.json and not text.endswith("\ufffd"):
            print(text[len(printed):], end="", flush=True, file=out)
            printed = text

    status = (lambda line: None) if arguments.json else (lambda line: print(line, file=sys.stderr, flush=True))
    # Whatever the model library prints goes to stderr, so that the answer alone is on stdout.
    with contextlib.redirect_stdout(sys.stderr):
        answer, colours, vectors = work(arguments, processor, inputs, status, shown)
    if arguments.expected:
        arguments.expected.mkdir(parents=True, exist_ok=True)
        beats(colours.cpu().numpy().astype(np.uint8)).tofile(arguments.expected / "colours.bin")
        beats(integers(vectors)).tofile(arguments.expected / "vectors.bin")
        (arguments.expected / "words.txt").write_text("".join(f"{word}\n" for word in answer))
    text = tokenizer.decode(answer).strip()
    seconds = time.monotonic() - began
    if arguments.json:
        print(json.dumps({"picture": str(arguments.picture), "question": arguments.question, "answer": text, "words": len(answer),
                          "seconds": round(seconds)}, ensure_ascii=False))
    else:
        print(text[len(printed):] + f"\n\n[{len(answer)} words; {seconds:.0f} s on this PC]")


def work(arguments, processor, inputs, status, shown) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    """The words of the answer, without the stop word; the colours that went into the encoder, and its image vectors."""
    status("The picture, through the integer encoder ...")
    source = vision(arguments.model)
    encoder = Encoder(source, arguments.encoder)
    encoder.source = source.model.visual.cuda()
    with torch.inference_mode():
        vectors = encoder(inputs["pixel_values"], inputs["image_grid_thw"]).long().cpu()
    colours = encoder.inputs[0].cpu()
    del source, encoder
    gc.collect()
    torch.cuda.empty_cache()

    words = inputs["input_ids"][0]
    image_word = json.loads((arguments.model / "config.json").read_text())["image_token_id"]
    assert int((words == image_word).sum()) == VECTORS, "a picture of 512 by 512 pixels gives 256 image vectors"
    scene = {"words": words, "places": places(words, image_word), "image word": image_word, "predicted": (len(words) - 1, len(words))}
    status(f"The prompt, {len(words)} positions, through the integer language decoder ...")
    language = Language(arguments.weights, arguments.model)
    stops = {processor.tokenizer.convert_tokens_to_ids(word) for word in STOPS}
    status("The answer, one word after the other:\n")
    return described(language, [scene], [vectors], stops, arguments.words, shown)[0], colours, vectors


if __name__ == "__main__":
    main()
