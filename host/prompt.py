"""The question as the language decoder takes it: its words, where the image vectors go, and the place of every position, from the
files that come with Qwen3.5-4B (tokenizer.json and chat_template.jinja). No model library is needed, so that it runs on the board;
a test compares it with the processor of the model library on the PC.
"""
import json
from dataclasses import dataclass
from pathlib import Path

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from chip import ROOT

MODEL = ROOT / "data" / "qwen3.5-4b"
SIDE = 512                # the picture is made this size, then cut into patches of 16
MERGE = 2                 # 2 by 2 patches give one image vector
GRID = SIDE // 16 // MERGE  # image vectors along each side: 16
VECTORS = GRID * GRID     # 256


@dataclass(frozen=True)
class Prompt:
    words: list[int]                         # rows of the word table, one per position; the image word where a vector goes
    places: list[tuple[int, int, int]]       # time, row and column of each position, for the rotation
    image: range                             # the positions that take the image vectors

    def place(self, position: int) -> tuple[int, int, int]:
        """Also for positions after the prompt: words of the answer follow the last place."""
        if position < len(self.places):
            return self.places[position]
        last = max(max(p) for p in self.places) + 1 + position - len(self.places)
        return last, last, last


class Text:
    def __init__(self, folder: Path = MODEL) -> None:
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        config = json.loads((folder / "config.json").read_text())
        self.image_word = config["image_token_id"]
        self.stop_words = {self.tokenizer.token_to_id("<|im_end|>"), self.tokenizer.token_to_id("<|endoftext|>")}
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        environment.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)
        self.template = environment.from_string((folder / "chat_template.jinja").read_text())

    def prompt(self, question: str) -> Prompt:
        """One picture, then the question, as the model's chat expects them, without thinking, up to where the answer starts."""
        messages = [dict(role="user", content=[dict(type="image"), dict(type="text", text=question)])]
        text = self.template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
        words = []
        for word in self.tokenizer.encode(text, add_special_tokens=False).ids:
            words += [word] * (VECTORS if word == self.image_word else 1)
        first = words.index(self.image_word)
        assert words[first:first + VECTORS] == [self.image_word] * VECTORS and words.count(self.image_word) == VECTORS
        # The words before count up; the image vectors keep the time of the first and take their row and column; the words after
        # go on from the largest place so far.
        places = [(p, p, p) for p in range(first)]
        places += [(first, first + v // GRID, first + v % GRID) for v in range(VECTORS)]
        after = first + GRID
        places += [(after + p, after + p, after + p) for p in range(len(words) - first - VECTORS)]
        return Prompt(words, places, range(first, first + VECTORS))

    def stream(self):
        """A function that returns the new text for each word: nothing while a character is incomplete."""
        stream = DecodeStream(skip_special_tokens=True)
        return lambda word: stream.step(self.tokenizer, word) or ""
