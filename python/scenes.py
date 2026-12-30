"""The 50 general scenes: describe them and answer one question about each with Qwen3.5-4B, unchanged or in small numbers. The
answers are saved; reading them is the test. The other scripts read the descriptions back as examples, with `examples`, and
compare the predictions of the unchanged model with theirs, with `predictions`.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, logging

from formats import SIDE, load_image

DESCRIBE = "Describe this image in two or three sentences. Mention only what you can clearly see."
SHORT = " Answer in a few words."
BATCH = 8
GIB = 2**30


def loaded(folder: Path):
    """The unchanged model, its weights in 8 bits to fit a GPU of 8 GB; the vision encoder and the output matrix stay in 16."""
    compression = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["vision_tower", "visual", "multi_modal_projector", "lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, device_map="cuda", quantization_config=compression)
    return model.eval(), AutoProcessor.from_pretrained(folder, local_files_only=True)


def examples(processor, source: str, **template) -> list[tuple[dict, int]]:
    """Question, image and description of each scene, from data/results/<source>.jsonl, and where the description begins."""
    result = []
    for line in (Path("data/results") / f"{source}.jsonl").read_text().splitlines():
        scene = json.loads(line)
        image = load_image(Path("data/images") / f"{scene['id']}.jpg").resize((SIDE, SIDE), Image.Resampling.BICUBIC)
        question = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": DESCRIBE}]}
        answer = {"role": "assistant", "content": [{"type": "text", "text": scene["description"]}]}

        def prepared(conversation: list, **options):
            return processor.apply_chat_template(
                conversation, tokenize=True, return_dict=True, return_tensors="pt",
                processor_kwargs={"images_kwargs": {"do_resize": False}}, **template, **options)

        start = prepared([question], add_generation_prompt=True)["input_ids"].shape[1]
        complete = prepared([question, answer])
        assert torch.equal(complete["input_ids"][:, :start], prepared([question], add_generation_prompt=True)["input_ids"])
        result.append((dict(complete), start))
    return result


@torch.inference_mode()
def predictions(model, inputs: dict, start: int) -> torch.Tensor:
    """Logarithms of the probabilities, from the first word of the description to the end of the answer."""
    inputs = {name: value.to("cuda", torch.bfloat16 if value.is_floating_point() else None) for name, value in inputs.items()}
    # The last token is a line break after the end of the answer.
    return model(**inputs, use_cache=False).logits[0, start - 1 : -2].float().log_softmax(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/qwen3.5-4b"), help="folder of the model")
    parser.add_argument("--check", action="store_true", help="only three trial images, to see that everything works")
    parser.add_argument("--chip35", type=Path, help="4-bit weights from chip35.py: answer as new hardware would")
    parser.add_argument("--state", type=int, default=16, help="with --chip35: bits for the state of the linear attention")
    parser.add_argument("--encoder4", type=Path, help="with --chip35: 4-bit weights for the vision encoder, from encoder35.py")
    parser.add_argument("--encoder8", nargs="?", const="vector", choices=("vector", "128", "weights"),
                        help="the vision encoder in 8 bits: one scale per vector, one for every 128 values, or only the weights")
    parser.add_argument("--batch", type=int, default=BATCH, help="images at a time; another number changes the last digits, so the wording")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()

    if arguments.check:
        questions = {"trial-01": "Is there a person?", "trial-03": "What colour is the forklift?", "trial-05": "Is this inside?"}
        scenes = [{"id": name, "question": question} for name, question in questions.items()]
    else:
        scenes = [json.loads(line) for line in Path("images/scenes.jsonl").read_text().splitlines()]
    name = arguments.model.name
    if arguments.chip35:
        import chip35  # only when needed: it loads more

        model, processor = chip35.loaded(arguments.model, arguments.chip35), AutoProcessor.from_pretrained(arguments.model, local_files_only=True)
        name += "-chip"
        if arguments.state != 16:
            chip35.use_state(chip35.State(arguments.state))
            name += f"-state{arguments.state}"
        if arguments.encoder4:
            from encoder35 import use_weights

            use_weights(model, arguments.encoder4)
            name += "-encoder4"
    else:
        model, processor = loaded(arguments.model)
    if arguments.encoder8:
        from formats import round_encoder_activations, round_encoder_weights

        round_encoder_weights(model)
        if arguments.encoder8 != "weights":
            round_encoder_activations(model, 128 if arguments.encoder8 == "128" else 0)
        name += "-encoder8" + ("" if arguments.encoder8 == "vector" else f"-{arguments.encoder8}")
    # 512 by 512 pixels give 256 image vectors, as on the chip.
    fixed = {"do_resize": False}
    batch = arguments.batch
    if batch != BATCH:
        name += f"-batch{batch}"

    processor.tokenizer.padding_side = "left"

    def ask_all(images: list[Image.Image], questions: list[str], longest: int) -> tuple[list[str], int]:
        answers = []
        for first in range(0, len(images), batch):
            conversations = [
                [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
                for image, question in zip(images[first : first + batch], questions[first : first + batch], strict=True)
            ]
            inputs = processor.apply_chat_template(
                conversations, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                enable_thinking=False,
                processor_kwargs={"images_kwargs": fixed, "text_kwargs": {"padding": True}},
            ).to("cuda", dtype=torch.bfloat16)
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=longest, do_sample=False)
            new = output[:, inputs["input_ids"].shape[1] :]
            answers += [text.strip() for text in processor.batch_decode(new, skip_special_tokens=True)]
        return answers, int((inputs["input_ids"][0] == model.config.image_token_id).sum())

    images = [load_image(Path("data/images") / f"{scene['id']}.jpg").resize((SIDE, SIDE), Image.Resampling.BICUBIC) for scene in scenes]
    start = time.perf_counter()
    descriptions, vectors = ask_all(images, [DESCRIBE] * len(scenes), 200)
    answers, _ = ask_all(images, [scene["question"] + SHORT for scene in scenes], 40)
    rows = [
        {"id": scene["id"], "description": description, "answer": answer}
        for scene, description, answer in zip(scenes, descriptions, answers, strict=True)
    ]
    seconds = time.perf_counter() - start
    print(f"{name}: {len(rows)} scenes in {seconds:.0f} s, {vectors} image vectors, "
          f"{torch.cuda.max_memory_allocated() / GIB:.2f} GiB at most, {torch.cuda.memory_allocated() / GIB:.2f} GiB weights")
    if arguments.check:
        print(*rows, sep="\n")
        return
    path = Path("data/results") / f"scenes-{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


if __name__ == "__main__":
    main()
