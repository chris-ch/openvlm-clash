"""How well do image vectors fit the format in which the chip reads its embedding table?

A row has 4-bit values and an 8-bit scale for every 32 of them. All rows share one exponent (a power of two).
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, logging

from describe import load_image

GROUP = 32
# Rows of the table that go to the GPU together.
CHUNK = 4000


def best_scales(values: torch.Tensor) -> torch.Tensor:
    """For every group, the best of several scales."""
    groups = values.double().unflatten(-1, (-1, GROUP))
    peak = groups.abs().amax(-1, keepdim=True)
    least = torch.full_like(peak, torch.inf)
    best = peak.clone()
    for part in torch.linspace(0.6, 1.1, 26).tolist():
        scale = (peak * part / 7.5).clamp_min(1e-12)
        error = ((groups / scale).round().clamp(-8, 7) * scale - groups).square().sum(-1, keepdim=True)
        best = torch.where(error < least, scale, best)
        least = torch.minimum(error, least)
    return best


def squared_error(values: torch.Tensor, largest: torch.Tensor) -> torch.Tensor:
    """After rounding to rows whose exponent is just large enough for the scale `largest`."""
    unit = 2.0 ** torch.ceil(torch.log2(largest / 255))
    scale = (best_scales(values) / unit).round().clamp(1, 255) * unit
    groups = values.double().unflatten(-1, (-1, GROUP))
    return ((groups / scale).round().clamp(-8, 7) * scale - groups).square().sum()


def first_tensor(value) -> torch.Tensor:
    return first_tensor(value[0]) if isinstance(value, (tuple, list)) else value


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="folder of the model")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()

    processor = AutoProcessor.from_pretrained(arguments.model, local_files_only=True).image_processor
    model = AutoModelForImageTextToText.from_pretrained(arguments.model, local_files_only=True, dtype=torch.bfloat16).eval()
    table = model.get_input_embeddings().weight.float()
    # Only the image part goes to the GPU.
    model.model.language_model = model.lm_head = None
    model.cuda()

    internvl = model.config.model_type == "internvl"
    side, fixed = (448, {"crop_to_patches": False}) if internvl else (512, {"do_resize": False})
    scenes = [json.loads(line) for line in Path("images/scenes.jsonl").read_text().splitlines()]
    sets: dict[str, list[torch.Tensor]] = {}
    for scene in scenes:
        file = next(Path("data/images").glob(scene["id"] + ".*"))
        inputs = processor(images=[load_image(file).resize((side, side))], return_tensors="pt", **fixed)
        extra = {} if internvl else {"image_grid_thw": inputs["image_grid_thw"].cuda()}
        output = model.model.get_image_features(inputs["pixel_values"].cuda().bfloat16(), **extra)
        # Qwen3-VL has three more sets, to be added after its first three layers.
        found = [output.pooler_output, *(getattr(output, "deepstack_features", None) or [])]
        for i, vectors in enumerate(found):
            name = "image vectors" if i == 0 else f"extra set {i}"
            sets.setdefault(name, []).append(first_tensor(vectors).float().reshape(-1, table.shape[1]))

    chunks = [chunk.cuda() for chunk in table.split(CHUNK)]
    total = sum(chunk.double().square().sum() for chunk in chunks)
    largest = torch.stack([best_scales(chunk).max() for chunk in chunks]).max()

    def table_error(limit: torch.Tensor) -> float:
        return 100 * (sum(squared_error(chunk, limit) for chunk in chunks) / total).sqrt().item()

    print(f"{arguments.model.name}, {len(scenes)} images. Errors are relative to the size of the vectors.")
    print(f"{'':16}{'typical':>9}{'largest':>9}{'own':>9}{'table':>9}{'8 bits':>9}")
    print(f"{'embedding table':16}{table.square().mean().sqrt():9.3f}{table.abs().max():9.2f}{table_error(largest):8.1f}%")
    largest_image = largest
    for name, parts in sets.items():
        values = torch.cat(parts)
        size = values.double().square().sum()
        own = best_scales(values).max()
        largest_image = torch.maximum(largest_image, own)
        step = values.abs().amax(-1, keepdim=True) / 127
        errors = (squared_error(values, own), squared_error(values, largest), ((values / step).round() * step - values).double().square().sum())
        print(f"{name:16}{values.square().mean().sqrt():9.3f}{values.abs().max():9.2f}"
              + "".join(f"{100 * (error / size).sqrt().item():8.1f}%" for error in errors))
    print("own: with its own exponent. table: with the exponent of the embedding table. 8 bits: one scale per vector.")
    print(f"Embedding table with an exponent that also fits the images: {table_error(largest_image):.1f}%")


if __name__ == "__main__":
    main()
