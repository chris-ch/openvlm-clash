"""The memory of the board before the first picture, for the software in host/: the weights of all 32 layers of the language decoder, the
whole word table, the weights of all 24 layers of the vision encoder, and what depends only on the size of the picture (the learned
positions and the angles of the 1,024 patches). Everything that changes with each picture is left 0: the software writes it.

Writes model.bin and layout.txt into the output folder. The layout is that of language_memory.scene with a picture: the language
decoder first, then the encoder's memory without its own place for the image vectors, which it writes straight into x. Its field
encoder_vectors is 0 here, because the place in x depends on the prompt; the software sets it.
"""

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from encoder import Encoder
from encoder_memory import Layout as EncoderLayout
from encoder_memory import fixed
from language import WIDTH, Language
from language_memory import Layout, initial, layout_text

SIDE = 32  # patches along each side of the picture of 512 pixels


def vision(model: Path) -> SimpleNamespace:
    """Only the vision encoder of the model, in float32: 0.3 GB, where the whole model would take 16 GB."""
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    visual = Qwen3_5VisionModel._from_config(config.vision_config, dtype=torch.float32).eval()
    files = set(json.loads((model / "model.safetensors.index.json").read_text())["weight_map"].values())
    state = {}
    for name in files:
        with safe_open(model / name, "pt") as f:
            state |= {key.removeprefix("model.visual."): f.get_tensor(key).float() for key in f.keys() if key.startswith("model.visual.")}
    visual.load_state_dict(state, strict=True)
    return SimpleNamespace(model=SimpleNamespace(visual=visual))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("data/qwen3.5-4b"))
    parser.add_argument("--weights", type=Path, default=Path("data/qwen3.5-4b-chip/weights.safetensors"))
    parser.add_argument("--encoder", type=Path, default=Path("data/qwen3.5-4b-chip/encoder.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("data/board"))
    parser.add_argument("--context", type=int, default=416, help="positions for K and V: the prompt (287) and the longest answer")
    arguments = parser.parse_args()
    assert arguments.context % 32 == 0

    language = Language(arguments.weights, arguments.model)
    chosen = list(range(language.layers))
    layout = Layout(language, chosen, arguments.context, len(language.words))
    nothing = torch.zeros((0, WIDTH), dtype=torch.long), torch.zeros((0, 1, 32), dtype=torch.long)
    memory = initial(language, layout, chosen, nothing[0], nothing[1], nothing[1])
    arguments.output.mkdir(parents=True, exist_ok=True)
    memory.tofile(arguments.output / "model.bin")
    del language, memory
    gc.collect()
    torch.cuda.empty_cache()

    source = vision(arguments.model)
    encoder = Encoder(source, arguments.encoder)
    encoder.source = source.model.visual.cuda()
    learned, cos, sin = encoder.positions(torch.tensor([[1, SIDE, SIDE]]))
    places = EncoderLayout(SIDE * SIDE, encoder.layers)
    with open(arguments.output / "model.bin", "ab") as file:
        fixed(encoder, places, learned, cos, sin)[:places.vectors].tofile(file)
    total = layout.size + places.vectors

    fields = {**places.fields(), "vectors": 0, "size": places.vectors}
    extra = "".join(f"encoder_{key}: {value + (layout.size if key not in ('patches', 'layers', 'vectors') else 0)}\n"
                    for key, value in fields.items())
    (arguments.output / "layout.txt").write_text(layout_text(layout, extra + f"total: {total}\n"))
    print(f"{arguments.output}: {total * 64 / 1e9:.2f} GB, room for {arguments.context} positions")


if __name__ == "__main__":
    main()
