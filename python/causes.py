"""Which number format of the chip changes Qwen3-VL most?

Every setting reads the same descriptions, written by the unchanged model for the 50 general scenes. At each word its
prediction is compared with that of the unchanged model.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, logging

from chip import (
    SIDE, round_activations, round_encoder_activations, round_encoder_weights, round_image_vectors, round_weights,
)
from describe import load_image
from rounding import round_blocks
from scenes import DESCRIBE


def round_image_vectors_8(module, inputs, output):
    """8 bits, one scale per vector."""
    output.pooler_output = round_blocks(output.pooler_output, 0)
    output.deepstack_features = [round_blocks(vectors, 0) for vectors in output.deepstack_features]
    return output


def examples(processor, source: str = "scenes-qwen3-vl-2b", **template) -> list[tuple[dict, int]]:
    """Question, image and description, and where the description begins."""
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder of the unchanged model")
    parser.add_argument("--weights", type=Path, required=True, help="4-bit weights from chip.py")
    parser.add_argument("--activations", action="store_true", help="instead, take the INT8 values apart")
    parser.add_argument("--encoder", action="store_true", help="instead, the vision encoder in 8 bits")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()

    model = AutoModelForImageTextToText.from_pretrained(
        arguments.model, local_files_only=True, dtype=torch.bfloat16, device_map="cuda").eval()
    scenes = examples(AutoProcessor.from_pretrained(arguments.model, local_files_only=True))
    reference = [predictions(model, *scene).half().cpu() for scene in scenes]
    print(f"{len(scenes)} scenes, {sum(len(part) for part in reference)} words or parts of words")
    print(f"{'':44}{'distance':>10}{'+-':>8}{'same first choice':>20}")

    def measure(name: str, int8: bool, images=None, matrices: tuple[str, ...] = (), block: int = 0, **formats) -> None:
        ends = [round_activations(model, **formats)] if int8 else []
        for path, module in model.named_modules():
            if "visual" not in path and path.endswith(matrices or ("none",)):
                ends.append(module.register_forward_pre_hook(lambda _, inputs: (round_blocks(inputs[0], block),)).remove)
        if images:
            ends.append(model.model.visual.register_forward_hook(images).remove)
        distances, same = [], []
        for scene, expected in zip(scenes, reference, strict=True):
            expected, found = expected.cuda().float(), predictions(model, *scene)
            distances.append((expected.exp() * (expected - found)).sum(-1).mean())
            same.append((expected.argmax(-1) == found.argmax(-1)).float())
        for end in ends:
            end()
        distance = torch.stack(distances)
        print(f"{name:44}{distance.mean():10.4f}{distance.std() / len(distance) ** 0.5:8.4f}{100 * torch.cat(same).mean():19.1f}%", flush=True)

    if arguments.activations:
        measure("queries", True, activations=None, kv=False)
        measure("KV cache", True, activations=None, queries=False)
        measure("into Q, K, V", False, matrices=("q_proj", "k_proj", "v_proj"))
        measure("into the attention output", False, matrices=("o_proj",))
        measure("into gate and up", False, matrices=("gate_proj", "up_proj"))
        measure("into down", False, matrices=("down_proj",))
        measure("into the output matrix", False, matrices=("lm_head",))
        measure("into down, a scale for every 128", False, matrices=("down_proj",), block=128)
        return
    if arguments.encoder:
        round_encoder_weights(model)
        measure("vision encoder: weights in 8 bits", False)
        finer = {
            "one scale per vector": (0, 0), "only into the matrices": (0, None), "only Q, K and V": (None, 0),
            "a scale for every 128": (128, 0), "a scale for every 32": (32, 32),
        }
        for name, blocks in finer.items():
            end = round_encoder_activations(model, *blocks)
            assert model.model.visual.blocks[0].attn.config._attn_implementation == "int8-encoder"
            measure(f"and activations, {name}", False)
            end()
        round_weights(model, arguments.weights)
        measure("everything, encoder: only weights in 8 bits", True, round_image_vectors)
        for name in ("one scale per vector", "a scale for every 128", "a scale for every 32"):
            end = round_encoder_activations(model, *finer[name])
            measure(f"everything, {name}", True, round_image_vectors)
            end()
        return
    measure("unchanged, again", False)
    measure("image vectors in 4 bits", False, round_image_vectors)
    measure("image vectors in 8 bits", False, round_image_vectors_8)
    measure("activations and KV cache in 8 bits", True)
    table = model.lm_head.weight
    exact = table.detach().cpu().clone()
    round_weights(model, arguments.weights, "embed_tokens")
    measure("embedding table in 4 bits", False)
    with torch.no_grad():
        table.copy_(exact)
    round_weights(model, arguments.weights, "layers")
    measure("weights of the layers in 4 bits", False)
    round_weights(model, arguments.weights)
    measure("all weights in 4 bits", False)
    measure("weights and activations", True)
    measure("weights, activations, image vectors in 4", True, round_image_vectors)
    measure("weights, activations, image vectors in 8", True, round_image_vectors_8)
    print("distance: Kullback-Leibler divergence from the unchanged model, mean over the scenes, with its standard error.")


if __name__ == "__main__":
    main()
