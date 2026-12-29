"""Put the vision encoder of Qwen3.5 into 4-bit weights, with an 8-bit scale for every 32 of them (GPTQ).

All matrices of the 24 layers and of the merger after them. The patch embedding keeps 8 bits. The examples are our
building-site images; the 50 general scenes are not among them.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor, logging

from chip import DAMPING, SIDE, Stop
from rounding import encode_scales, gptq, inverse_factor
from describe import load_image
from rows import GROUP

LAYER = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
MERGER = ("linear_fc1", "linear_fc2")


def restored(integers: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return integers * encode_scales(scales, "linear").repeat_interleave(GROUP, -1)


@torch.no_grad()
def use_weights(model, weights: Path) -> None:
    stored, encoder = load_file(weights, device="cuda"), model.model.visual
    names = {name for name, module in encoder.named_modules() if isinstance(module, torch.nn.Linear)}
    assert names == {name.rsplit(".", 1)[0] for name in stored}
    for name in names:
        encoder.get_submodule(name).weight.copy_(restored(stored[name + ".integers"], stored[name + ".scales"]))


@torch.no_grad()
def quantise(encoder, images: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    result, states, captured = {}, [], {}

    def capture(module, arguments, options):
        captured["hidden"], captured["options"], captured["arguments"] = arguments[0], options, arguments[1:]
        raise Stop

    hook = encoder.blocks[0].register_forward_pre_hook(capture, with_kwargs=True)
    for image in images:
        try:
            encoder(image["pixel_values"], grid_thw=image["image_grid_thw"])
        except Stop:
            states.append(dict(captured))
    hook.remove()

    def run(layer, state) -> torch.Tensor:
        return layer(state["hidden"], *state["arguments"], **state["options"])

    parts = [(f"blocks.{index}", layer, LAYER) for index, layer in enumerate(encoder.blocks)]
    for prefix, layer, names in [*parts, ("merger", encoder.merger, MERGER)]:
        start = time.perf_counter()
        if prefix == "merger":
            for state in states:
                state["arguments"], state["options"] = (), {}
        for name in names:
            matrix = layer.get_submodule(name)
            size, seen = matrix.weight.shape[1], [0]
            hessian = torch.zeros(size, size, device="cuda")

            def accumulate(module, arguments, size=size, hessian=hessian, seen=seen):
                x = arguments[0].float().view(-1, size)
                hessian.addmm_(x.T, x)
                seen[0] += len(x)

            hook = matrix.register_forward_pre_hook(accumulate)
            for state in states:
                run(layer, state)
            hook.remove()
            integers, scales = gptq(matrix.weight, *inverse_factor(hessian / seen[0], DAMPING), GROUP)
            result[f"{prefix}.{name}.integers"] = integers.to(torch.int8).cpu().contiguous()
            result[f"{prefix}.{name}.scales"] = scales.float().cpu().contiguous()
            before = matrix.weight.float()
            matrix.weight.copy_(restored(integers, scales))
            change = (matrix.weight.float() - before).norm() / before.norm()
            print(f"{prefix}.{name}: {seen[0]} inputs, weights changed by {100 * change:.1f}%", flush=True)
        for state in states:
            state["hidden"] = run(layer, state)
        print(f"{prefix}: {time.perf_counter() - start:.0f} s", flush=True)
    return result


def compare(folder: Path, encoder: Path, weights: Path) -> None:
    """How much do 4 bits change the predictions, against 8 bits? All else is rounded in both cases."""
    import chip35
    from causes import examples as scenes, predictions
    from scenes import loaded as unrounded

    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    texts = scenes(processor, "scenes-qwen3.5-4b-chip", enable_thinking=False)
    model = unrounded(folder)[0]
    original = [predictions(model, *text).half().cpu() for text in texts]
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model, distances = chip35.loaded(folder, weights), {}
    for bits in (8, 4):
        if bits == 4:
            use_weights(model, encoder)
        found, same = [], 0
        for text, first in zip(texts, original, strict=True):
            first, second = first.cuda().float(), predictions(model, *text)
            found.append((first.exp() * (first - second)).sum(-1).mean().item())
            same += (first.argmax(-1) == second.argmax(-1)).sum().item()
        distances[bits] = torch.tensor(found)
        print(f"encoder weights in {bits} bits: distance {distances[bits].mean():.4f} from the unrounded model, "
              f"same first choice {100 * same / sum(len(part) for part in original):.1f}%", flush=True)
    more = distances[4] - distances[8]
    print(f"more with 4 bits: {more.mean():.4f} +- {more.std() / len(more) ** 0.5:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder of the unchanged model")
    parser.add_argument("--output", type=Path, required=True, help="file for the 4-bit weights of the encoder")
    parser.add_argument("--compare", type=Path, help="instead, compare them with 8 bits; 4-bit weights of the language decoder")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    if arguments.compare:
        compare(arguments.model, arguments.output, arguments.compare)
        return
    processor = AutoProcessor.from_pretrained(arguments.model, local_files_only=True)
    names = [json.loads(line)["id"] for line in Path("images/list.jsonl").read_text().splitlines()]
    images = [
        processor.image_processor(
            load_image(Path("data/images") / f"{name}.jpg").resize((SIDE, SIDE), Image.Resampling.BICUBIC),
            do_resize=False, return_tensors="pt",
        ).to("cuda", dtype=torch.bfloat16)
        for name in names
    ]
    model = AutoModelForImageTextToText.from_pretrained(
        arguments.model, local_files_only=True, dtype=torch.bfloat16, device_map="cpu").eval()
    save_file(quantise(model.model.visual.cuda(), images), arguments.output)
    print(f"{arguments.output}: {arguments.output.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
