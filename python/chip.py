"""Put Qwen3-VL into the number formats of the chip, simulated on the GPU.

Weights get 4 bits, with an 8-bit scale for every 32 of them (GPTQ). Activations, queries and the KV cache get 8 bits,
image vectors 4-bit rows. The vision encoder stays in 16 bits, or gets 8 bits for the ARM processor. Rounding and INT8
come from openllm-clash.

GPTQ needs examples of what the model works on: questions about the building-site images, answered by the unchanged
model. The 50 general scenes are not among them.
"""

import argparse
import json
import sys
import time
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor, logging
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from describe import load_image
from rows import GROUP, best_scales

sys.path.append("../Qwen3-1.7B.clash/python")
from gptq import STAGES, gptq, inverse_factor  # noqa: E402
from int8 import enable, round_blocks  # noqa: E402
from quantize import encode_scales, quantize_groups  # noqa: E402

QUESTIONS = (
    "What is happening in this picture?",
    "List the objects in this image, with their colours and where they are.",
    "Is there any text, person or vehicle here? Answer in one or two sentences.",
)
SIDE = 512
VECTORS = 256
BATCH = 8
DAMPING = 0.01
EMBEDDING_CHUNK = 8192


def as_rows(vectors: torch.Tensor) -> torch.Tensor:
    """The vectors of one image in 4-bit rows, with an exponent of their own."""
    scales = encode_scales(best_scales(vectors), "linear")
    groups = vectors.double().unflatten(-1, (-1, GROUP))
    return ((groups / scales).round().clamp(-8, 7) * scales).flatten(-2).to(vectors.dtype)


def round_image_vectors(module, inputs, output):
    def all_rows(vectors: torch.Tensor) -> torch.Tensor:
        return torch.cat([as_rows(image) for image in vectors.split(VECTORS)])

    output.pooler_output = all_rows(output.pooler_output)
    output.deepstack_features = [all_rows(vectors) for vectors in output.deepstack_features]
    return output


def matrices(model) -> dict[str, torch.nn.Parameter]:
    return {name: value for name, value in model.model.language_model.named_parameters() if value.dim() == 2}


@torch.no_grad()
def round_weights(model, weights: Path, part: str = "") -> None:
    """Take the 4-bit weights of all matrices whose name contains `part`."""
    stored = load_file(weights)
    targets = matrices(model)
    assert {name.rsplit(".", 1)[0] for name in stored} == set(targets)
    for name, target in ((name, target) for name, target in targets.items() if part in name):
        scales = encode_scales(stored[name + ".scales"], "linear")
        target.copy_(stored[name + ".integers"] * scales.repeat_interleave(GROUP, -1))
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight


def round_activations(model, activations: int | None = 0, queries: bool = True, kv: bool = True):
    """INT8 for activations, queries and the KV cache, as in openllm-clash. Returns a function that ends it."""
    language = model.model.language_model
    parts = SimpleNamespace(model=language, config=language.config, modules=lambda: chain(language.modules(), [model.lm_head]))
    remove = enable(parts, activations=activations, queries=queries, kv=kv)

    def end() -> None:
        remove()
        enable(parts)()

    return end


@torch.no_grad()
def round_encoder_weights(model) -> None:
    """8-bit weights for the vision encoder, one scale for every row."""
    for module in model.model.visual.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv3d)):
            module.weight.copy_(round_blocks(module.weight.flatten(1), 0).view_as(module.weight))


def encoder_attention(module, query, key, value, attention_mask, **options):
    if module.block is not None:
        query, key, value = (round_blocks(vectors, module.block) for vectors in (query, key, value))
    return sdpa_attention_forward(module, query, key, value, attention_mask, **options)


ALL_ATTENTION_FUNCTIONS.register("int8-encoder", encoder_attention)


def round_encoder_activations(model, matrices: int | None = 0, attention: int | None = 0):
    """INT8 for the input of every matrix in the vision encoder, and for Q, K and V. The number is how many values share
    a scale: 0 is one per vector, None leaves 16 bits. Norms, GELU and softmax stay in floating point, as they would on
    an ARM processor. Returns a function that ends the rounding."""
    encoder = model.model.visual
    hooks = [] if matrices is None else [
        module.register_forward_pre_hook(lambda _, inputs: (round_blocks(inputs[0], matrices),))
        for module in encoder.modules() if isinstance(module, torch.nn.Linear)]
    before = encoder.config._attn_implementation
    for block in encoder.blocks:
        block.attn.block = attention
        block.attn.config._attn_implementation = "int8-encoder"

    def end() -> None:
        for hook in hooks:
            hook.remove()
        for block in encoder.blocks:
            block.attn.config._attn_implementation = before

    return end


def apply_formats(model, weights: Path) -> None:
    """Make the model behave as on the chip."""
    round_weights(model, weights)
    model.model.visual.register_forward_hook(round_image_vectors)
    round_activations(model)


@torch.inference_mode()
def examples(model, processor, saved: Path, **template) -> list[dict[str, torch.Tensor]]:
    """One question, image and answer each, ready for the model. The answers are kept in `saved`; once they exist, the
    model is not needed. `template` goes to the chat template."""
    processor.tokenizer.padding_side = "left"
    names = [json.loads(line)["id"] for line in Path("images/list.jsonl").read_text().splitlines()]
    images = [load_image(Path("data/images") / f"{name}.jpg").resize((SIDE, SIDE), Image.Resampling.BICUBIC) for name in names]
    pairs = [(image, question) for question in QUESTIONS for image in images]

    def prepared(conversations: list, **options):
        return processor.apply_chat_template(
            conversations, tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"images_kwargs": {"do_resize": False}, "text_kwargs": {"padding": True}}, **options, **template,
        ).to("cuda", dtype=torch.bfloat16)

    def asked(image: Image.Image, question: str) -> dict:
        return {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}

    if not saved.exists():
        texts = []
        for first in range(0, len(pairs), BATCH):
            inputs = prepared([[asked(*pair)] for pair in pairs[first : first + BATCH]], add_generation_prompt=True)
            output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
            texts += processor.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(texts, ensure_ascii=False, indent=1))
    return [
        dict(prepared([[asked(*pair), {"role": "assistant", "content": [{"type": "text", "text": text}]}]]))
        for pair, text in zip(pairs, json.loads(saved.read_text()), strict=True)
    ]


class Stop(Exception):
    pass


@torch.no_grad()
def quantise(model, inputs: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    language, result = model.model.language_model, {}

    def store(name: str, target: torch.Tensor, integers: torch.Tensor, scales: torch.Tensor) -> None:
        result[name + ".integers"], result[name + ".scales"] = integers.to(torch.int8).cpu(), scales.float().cpu()
        target.copy_(integers * scales.repeat_interleave(GROUP, -1))

    # The embedding table is rounded plainly, as in openllm-clash. Row by row, so the pieces are independent.
    table = language.embed_tokens.weight
    pieces = []
    for rows in table.split(EMBEDDING_CHUNK):
        integers, scales = quantize_groups(rows, GROUP, "max")
        rows.copy_(integers * scales.repeat_interleave(GROUP, -1))
        pieces.append((integers.to(torch.int8).cpu(), scales.cpu()))
    integers, scales = zip(*pieces, strict=True)
    result["embed_tokens.weight.integers"], result["embed_tokens.weight.scales"] = torch.cat(integers), torch.cat(scales)

    # What the first layer receives, for each example.
    captured: dict = {}

    def capture_model(module, args, kwargs):
        captured["mask"], captured["extra"] = kwargs["visual_pos_masks"], kwargs["deepstack_visual_embeds"]

    def capture_layer(module, args, kwargs):
        captured["hidden"], captured["options"] = args[0], kwargs
        raise Stop

    hooks = [language.register_forward_pre_hook(capture_model, with_kwargs=True),
             language.layers[0].register_forward_pre_hook(capture_layer, with_kwargs=True)]
    states = []
    for example in inputs:
        try:
            model.model(**example, use_cache=False)
        except Stop:
            states.append(dict(captured))
    for hook in hooks:
        hook.remove()

    def run(layer, state) -> torch.Tensor:
        output = layer(state["hidden"], **state["options"])
        return output[0] if isinstance(output, tuple) else output

    count = sum(state["hidden"].shape[1] for state in states)
    print(f"{len(states)} examples, {count} positions", flush=True)
    for index, layer in enumerate(language.layers):
        start = time.perf_counter()
        for stage in STAGES:
            source = layer.get_submodule(stage[0])
            size = source.weight.shape[1]
            hessian = torch.zeros(size, size, device="cuda")

            def accumulate(module, args, size=size, hessian=hessian):
                x = args[0].float().view(-1, size)
                hessian.addmm_(x.T, x)

            hook = source.register_forward_pre_hook(accumulate)
            for state in states:
                run(layer, state)
            hook.remove()
            factor, importance = inverse_factor(hessian / count, DAMPING)
            for name in stage:
                target = layer.get_submodule(name).weight
                store(f"layers.{index}.{name}.weight", target, *gptq(target, factor, importance, GROUP))
        for state in states:
            state["hidden"] = run(layer, state)
            if index < len(state["extra"]):
                state["hidden"] = language._deepstack_process(state["hidden"], state["mask"], state["extra"][index])
        print(f"layer {index}: {time.perf_counter() - start:.0f} s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder of the unchanged model")
    parser.add_argument("--output", type=Path, required=True, help="file for the 4-bit weights")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()

    model = AutoModelForImageTextToText.from_pretrained(
        arguments.model, local_files_only=True, dtype=torch.bfloat16, device_map="cuda").eval()
    processor = AutoProcessor.from_pretrained(arguments.model, local_files_only=True)
    inputs = examples(model, processor, arguments.output.with_name("examples.json"))
    torch.cuda.empty_cache()
    # From here on the language decoder sees image vectors as on the chip.
    model.model.visual.register_forward_hook(round_image_vectors)
    result = quantise(model, inputs)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(result, arguments.output)
    print(f"{arguments.output}: {arguments.output.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
