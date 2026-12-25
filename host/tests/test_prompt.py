import json
from pathlib import Path

import pytest

from prompt import MODEL, VECTORS, Text

# The question of the 50 scenes (python/scenes.py), and what the processor of the model library made of it for the first two scenes
# (from data/results/language-scenes-2.pt): the words of the prompt, the places of the prompt and of the answer, and the answer.
DESCRIBE = "Describe this image in two or three sentences. Mention only what you can clearly see."
SCENES = json.loads((Path(__file__).parent / "scenes.json").read_text())

pytestmark = pytest.mark.skipif(not (MODEL / "tokenizer.json").exists(), reason="needs the files of Qwen3.5-4B (make setup-qwen35)")


@pytest.fixture(scope="module")
def text():
    return Text()


def test_the_prompt_is_that_of_the_model_library(text):
    prompt = text.prompt(DESCRIBE)
    for scene in SCENES:
        assert prompt.words == scene["words"]
        assert [list(prompt.place(p)) for p in range(len(scene["places"]))] == scene["places"]
    assert len(prompt.image) == VECTORS and all(prompt.words[p] == text.image_word for p in prompt.image)


def test_the_answer_ends_with_a_stop_word_and_reads_back(text):
    for scene in SCENES:
        answer = scene["answer"]
        assert answer[-2] in text.stop_words
        stream = text.stream()
        written = "".join(stream(word) for word in answer[:-2])
        assert written == text.tokenizer.decode(answer[:-2]) and len(written) > 50
