"""What the code for Qwen3.5-4B shares: loading a picture, the 4-bit rows of the image vectors, the vision encoder in 8 bits as a
simulation on the GPU, and the examples for GPTQ. Rounding and INT8 came from openllm-clash (python/rounding.py).

GPTQ needs examples of what the model works on: questions about the building-site images, answered by the unchanged
model. The 50 general scenes are not among them.
"""

import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from rounding import encode_scales, round_blocks

QUESTIONS = (
    "What is happening in this picture?",
    "List the objects in this image, with their colours and where they are.",
    "Is there any text, person or vehicle here? Answer in one or two sentences.",
)
SIDE = 512
VECTORS = 256
BATCH = 8
DAMPING = 0.01
GROUP = 32  # values of a row that share a scale


def load_image(path: Path) -> Image.Image:
    # Photos from telephones store their rotation separately.
    return ImageOps.exif_transpose(Image.open(path.expanduser())).convert("RGB")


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


def as_rows(vectors: torch.Tensor) -> torch.Tensor:
    """The vectors of one image in 4-bit rows, with an exponent of their own."""
    scales = encode_scales(best_scales(vectors), "linear")
    groups = vectors.double().unflatten(-1, (-1, GROUP))
    return ((groups / scales).round().clamp(-8, 7) * scales).flatten(-2).to(vectors.dtype)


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
