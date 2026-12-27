"""Put Qwen3.5 into small numbers, as new hardware would hold them, simulated on the GPU.

Every fourth layer has normal attention, the others linear attention: instead of a cache, a state of fixed size that
every token updates.

- Weights: 4 bits, with an 8-bit scale for every 32 of them (GPTQ). The few that steer the state, and the short
  convolution, get 8 bits
- 8 bits with a scale for every 128 values: the input of every matrix, as in the engine of the vision encoder (--inputs compares
  it with one scale per vector)
- 8 bits, one scale per vector: Q, K and V in both kinds of attention, the KV cache
- The state of the linear attention: 16 bits, or as many as asked for, one scale for every 128 values
- Image vectors: 4-bit rows. Vision encoder: 8 bits, one scale for every 128 values
- Not simulated: norms, gates, the convolution's sums and the functions (sigmoid, softplus, exp) stay in floating point

The model does not fit a GPU of 8 GB. So the weights are found layer by layer, and later kept as integers.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional
from transformers import AutoModelForImageTextToText, AutoProcessor, logging
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.models.qwen3_5 import modeling_qwen3_5 as library

from chip import DAMPING, VECTORS, Stop, as_rows, examples, round_encoder_activations, round_encoder_weights
from chip import encode_scales, gptq, inverse_factor, quantize_groups, round_blocks  # from openllm-clash
from rows import GROUP
import state as integer

ROWS = 8192  # of the embedding table at a time
INTEGERS = "unit"  # the state as the state unit in haskell/ calculates it
STATE_BITS = (24, 16, 12, 10, 8, INTEGERS)  # compared by --state
TRANSITION = (("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",))
# Matrices in one entry see the same input. Each entry is calibrated with the earlier ones already rounded.
STAGES = {
    "full_attention": (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("self_attn.o_proj",), *TRANSITION),
    "linear_attention": (("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"), ("linear_attn.out_proj",), *TRANSITION),
}
SMALL = ("linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.conv1d")
INPUTS = {"block": 128}  # values with a scale of their own at the input of a matrix; 0: the whole vector

ALL_MASK_ATTENTION_FUNCTIONS.register("int8-encoder", sdpa_mask)  # without it, padding would be ignored


class Matrix(torch.nn.Module):
    """A matrix kept as 4-bit integers and scales. The input is rounded to 8 bits."""

    def __init__(self, integers: torch.Tensor, scales: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("integers", integers)
        self.register_buffer("scales", encode_scales(scales, "linear").to(torch.bfloat16))  # 8 bits: exact

    def rows(self, chosen) -> torch.Tensor:
        return self.integers[chosen] * self.scales[chosen].repeat_interleave(GROUP, -1)

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        vectors = round_blocks(vectors, INPUTS["block"])
        parts = [functional.linear(vectors, self.rows(slice(first, first + ROWS))) for first in range(0, len(self.integers), ROWS)]
        return torch.cat(parts, -1)


class Table(torch.nn.Module):
    """The embedding table, which shares its rows with the output matrix."""

    def __init__(self, matrix: Matrix) -> None:
        super().__init__()
        self.matrix = matrix

    @property
    def weight(self) -> torch.Tensor:  # the library asks for its type and device
        return self.matrix.scales

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.matrix.rows(tokens)


class State:
    """The rule of linear attention, one token at a time as in hardware, on rounded vectors and a rounded state."""

    def __init__(self, bits: int | None = 16, vectors: bool = True) -> None:
        self.bits, self.vectors, self.calls = bits, vectors, 0

    def __call__(self, query, key, value, g, beta, initial_state=None, output_final_state=False, **_):
        self.calls += 1
        if self.vectors:
            query, key, value = (round_blocks(x, 0) for x in (query, key, value))
        repeats = value.shape[2] // key.shape[2]
        query, key = (library.l2norm(x.float()).repeat_interleave(repeats, 2) for x in (query, key))
        query, value, beta, decay = query * query.shape[-1] ** -0.5, value.float(), beta.float(), g.float().exp()
        if initial_state is None:
            state = value.new_zeros(value.shape[0], value.shape[2], key.shape[-1], value.shape[-1])
        else:
            state = initial_state.float()
        results = []
        for q, k, v, b, d in zip(*(x.unbind(1) for x in (query, key, value, beta, decay)), strict=True):
            state = state * d[..., None, None]
            change = (v - (k[..., None, :] @ state).squeeze(-2)) * b[..., None]
            state = state + k[..., None] * change[..., None, :]
            if self.bits:
                state = round_blocks(state, 0, self.bits)
            results.append((q[..., None, :] @ state).squeeze(-2))
        return torch.stack(results, 1).to(torch.bfloat16), state if output_final_state else None


class IntegerState:
    """The same rule in plain integers, as the state unit in haskell/ calculates it."""

    def __init__(self) -> None:
        self.calls, self.sample = 0, []

    def __call__(self, query, key, value, g, beta, initial_state=None, output_final_state=False, **_):
        self.calls += 1
        repeats = value.shape[2] // key.shape[2]
        query, key = (x.repeat_interleave(repeats, 2) for x in (query, key))
        assert initial_state is None and not output_final_state, "only for whole texts, as in --state"
        table = integer.Table(value.shape[0] * value.shape[2], value.device)
        results = []
        for inputs in zip(*(x.unbind(1) for x in (query, key, value, beta, g.float().exp())), strict=True):
            given = integer.token(*(x.flatten(0, 1) for x in inputs))
            results.append(integer.step(table, given))
            if self.calls == 12 and len(results) <= 24:  # one table of a layer in the middle, for the test of the hardware
                self.sample.append({name: tuple(y[5:6].cpu() for y in x) if isinstance(x, tuple) else x[5:6].cpu() for name, x in given.items()})
        result = torch.stack(results, 1).unflatten(0, (value.shape[0], value.shape[2])).movedim(2, 1)
        return (result / 2**16).to(torch.bfloat16), None


def use_state(state: State) -> None:
    library.torch_chunk_gated_delta_rule = library.torch_recurrent_gated_delta_rule = state


def round_image_vectors(module, inputs, output):
    output.pooler_output = torch.cat([as_rows(image) for image in output.pooler_output.split(VECTORS)])
    return output


def kind(layer) -> str:
    return "linear_attention" if hasattr(layer, "linear_attn") else "full_attention"


def round_small(layer) -> None:
    for name in SMALL:
        if kind(layer) == "linear_attention":
            weight = layer.get_submodule(name).weight
            weight.copy_(round_blocks(weight.flatten(1), 0).view_as(weight))


@torch.no_grad()
def loaded(folder: Path, weights: Path):
    """The model as on new hardware, on the GPU."""
    model = AutoModelForImageTextToText.from_pretrained(folder, local_files_only=True, dtype=torch.bfloat16, device_map="cpu").eval()
    language, stored = model.model.language_model, load_file(weights)

    def matrix(name: str) -> Matrix:
        return Matrix(stored.pop(name + ".integers"), stored.pop(name + ".scales"))

    for index, layer in enumerate(language.layers):
        for name in (name for stage in STAGES[kind(layer)] for name in stage):
            parent, child = name.split(".")
            setattr(layer.get_submodule(parent), child, matrix(f"layers.{index}.{name}"))
        round_small(layer)
    table = matrix("embed_tokens")
    language.embed_tokens, model.lm_head = Table(table), table
    assert not stored, f"not used: {list(stored)[:3]}"
    model.cuda()

    round_encoder_weights(model)
    round_encoder_activations(model, 128)
    model.model.visual.register_forward_hook(round_image_vectors)
    for layer in language.layers:
        if kind(layer) == "full_attention":
            layer.self_attn.block = 0
        else:
            for name in ("in_proj_a", "in_proj_b"):
                layer.linear_attn.get_submodule(name).register_forward_pre_hook(lambda _, inputs: (round_blocks(inputs[0], INPUTS["block"]),))
    language.config._attn_implementation = "int8-encoder"
    use_state(State())
    return model


@torch.no_grad()
def quantise(model, inputs: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """The model is in main memory; one layer at a time comes to the GPU."""
    language, result = model.model.language_model, {}

    def store(name: str, integers: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        result[name + ".integers"], result[name + ".scales"] = integers.to(torch.int8).cpu().contiguous(), scales.float().cpu().contiguous()
        return integers * encode_scales(scales, "linear").repeat_interleave(GROUP, -1)

    table = language.embed_tokens.weight
    integers, scales = zip(*(quantize_groups(rows.cuda(), GROUP, "max") for rows in table.split(ROWS)), strict=True)
    integers = torch.cat([part.to(torch.int8).cpu() for part in integers])
    table.data = store("embed_tokens", integers, torch.cat(scales).cpu()).to(torch.bfloat16)

    captured: dict = {}

    def capture(module, arguments, options):
        captured["hidden"], captured["options"] = arguments[0], options
        raise Stop

    hook = language.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    for part in (model.model.visual, language.embed_tokens, language.rotary_emb):
        part.cuda()
    states = []
    for example in inputs:
        try:
            model.model(**example, use_cache=False)
        except Stop:
            states.append(dict(captured))
    hook.remove()
    for part in (model.model.visual, language.embed_tokens):
        part.cpu()
    torch.cuda.empty_cache()

    # The options of the first layer hold the mask for its own kind of attention only. Nothing is padded here, so a
    # causal attention without mask is the same.
    for state in states:
        assert state["options"].get("attention_mask") is None or state["options"]["attention_mask"].all()
        state["options"]["attention_mask"] = None

    def run(layer, state) -> torch.Tensor:
        output = layer(state["hidden"], **state["options"])
        return output[0] if isinstance(output, tuple) else output

    count = sum(state["hidden"].shape[1] for state in states)
    print(f"{len(states)} examples, {count} positions", flush=True)
    for index, layer in enumerate(language.layers):
        start = time.perf_counter()
        layer.cuda()
        round_small(layer)
        for stage in STAGES[kind(layer)]:
            source = layer.get_submodule(stage[0])
            size = source.weight.shape[1]
            hessian = torch.zeros(size, size, device="cuda")

            def accumulate(module, arguments, size=size, hessian=hessian):
                x = arguments[0].float().view(-1, size)
                hessian.addmm_(x.T, x)

            hook = source.register_forward_pre_hook(accumulate)
            for state in states:
                run(layer, state)
            hook.remove()
            factor, importance = inverse_factor(hessian / count, DAMPING)
            for name in stage:
                target = layer.get_submodule(name).weight
                target.copy_(store(f"layers.{index}.{name}", *gptq(target, factor, importance, GROUP)))
            del hessian, factor
        for state in states:
            state["hidden"] = run(layer, state)
        layer.cpu()
        torch.cuda.empty_cache()
        print(f"layer {index} ({kind(layer)}): {time.perf_counter() - start:.0f} s", flush=True)
    return result


def compare_states(folder: Path, weights: Path, settings: list) -> None:
    """How much do fewer bits in the state change the predictions? All else is rounded in every case.

    Any small change flips roundings elsewhere and moves the predictions. 24 bits, practically exact, show how much.
    """
    from causes import examples as scenes, predictions
    from scenes import loaded as unrounded

    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    texts = scenes(processor, "scenes-qwen3.5-4b-chip", enable_thinking=False)
    model = unrounded(folder)[0]
    original = [predictions(model, *text).half().cpu() for text in texts]
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def distance(expected: torch.Tensor, found: torch.Tensor) -> float:
        return (expected.exp() * (expected - found)).sum(-1).mean().item()

    model = loaded(folder, weights)
    exact, to_original, same = [], {bits: [] for bits in settings}, {bits: 0 for bits in settings}
    to_exact: dict[int, list] = {bits: [] for bits in settings}
    for text, first in zip(texts, original, strict=True):
        first = first.cuda().float()
        use_state(State(None))
        expected = predictions(model, *text)
        exact.append(distance(first, expected))
        for bits in settings:
            state = IntegerState() if bits == INTEGERS else State(bits)
            use_state(state)
            found = predictions(model, *text)
            assert state.calls == 24, state.calls
            to_exact[bits].append(distance(expected, found))
            to_original[bits].append(distance(first, found))
            if bits == INTEGERS and text is texts[0]:
                torch.save(state.sample, "data/results/state-tokens.pt")
            same[bits] += (first.argmax(-1) == found.argmax(-1)).sum().item()
    count, before = sum(len(part) for part in original), torch.tensor(exact)
    print(f"{len(texts)} scenes, {count} words or parts of words")
    print(f"State not rounded: distance {before.mean():.4f} from the unrounded model")
    print(f"{'bits':>4}{'from unrounded state':>22}{'from unrounded model':>22}{'more':>9}{'+-':>8}{'same first choice':>19}")
    for bits in settings:
        found = torch.tensor(to_original[bits])
        more = found - before
        print(f"{bits:>4}{torch.tensor(to_exact[bits]).mean():22.4f}{found.mean():22.4f}{more.mean():9.4f}"
              f"{more.std() / len(more) ** 0.5:8.4f}{100 * same[bits] / count:18.1f}%")
    print("distance: Kullback-Leibler divergence; more: than with a state that is not rounded.")


def compare_inputs(folder: Path, weights: Path) -> None:
    """Matrix inputs with one scale per vector, or one for every 128 values as in the engine of the vision encoder. All else as before."""
    from causes import examples as scenes, predictions
    from scenes import loaded as unrounded

    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    texts = scenes(processor, "scenes-qwen3.5-4b-chip", enable_thinking=False)
    model = unrounded(folder)[0]
    original = [predictions(model, *text).half().cpu() for text in texts]
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def distance(expected: torch.Tensor, found: torch.Tensor) -> float:
        return (expected.exp() * (expected - found)).sum(-1).mean().item()

    model = loaded(folder, weights)
    found, same = {0: [], 128: []}, {0: 0, 128: 0}
    for text, first in zip(texts, original, strict=True):
        first = first.cuda().float()
        for block in found:
            INPUTS["block"] = block
            use_state(State(16))
            result = predictions(model, *text)
            found[block].append(distance(first, result))
            same[block] += (first.argmax(-1) == result.argmax(-1)).sum().item()
    INPUTS["block"] = 128
    count = sum(len(part) for part in original)
    before, after = torch.tensor(found[0]), torch.tensor(found[128])
    more = after - before
    print(f"{len(texts)} scenes, {count} words or parts of words")
    for name, block, values in (("one scale per vector", 0, before), ("one scale for every 128", 128, after)):
        print(f"{name:<26} distance {values.mean():.4f} from the unrounded model, same first choice {100 * same[block] / count:.1f}%")
    print(f"more with every 128: {more.mean():+.4f} +- {more.std() / len(more) ** 0.5:.4f}")
    print("distance: Kullback-Leibler divergence, mean over the words of a scene, then over the scenes.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder of the unchanged model")
    parser.add_argument("--output", type=Path, required=True, help="file for the 4-bit weights")
    parser.add_argument("--examples", action="store_true", help="only write the example answers, with the weights in 8 bits")
    parser.add_argument("--state", nargs="*", type=lambda x: x if x == INTEGERS else int(x),
                        help=f"instead, compare the state in fewer bits, or \"{INTEGERS}\"; without a list: {STATE_BITS}")
    parser.add_argument("--inputs", action="store_true", help="instead, compare matrix inputs with a scale per vector and per 128 values")
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()

    if arguments.inputs:
        compare_inputs(arguments.model, arguments.output)
        return
    if arguments.state is not None:
        compare_states(arguments.model, arguments.output, arguments.state or list(STATE_BITS))
        return
    processor = AutoProcessor.from_pretrained(arguments.model, local_files_only=True)
    saved = arguments.output.with_name("examples.json")
    if arguments.examples:
        from scenes import loaded as unrounded

        examples(unrounded(arguments.model)[0], processor, saved, enable_thinking=False)
        print(f"{len(json.loads(saved.read_text()))} example answers")
        return
    assert saved.exists(), "run with --examples first"
    inputs = examples(None, processor, saved, enable_thinking=False)
    model = AutoModelForImageTextToText.from_pretrained(
        arguments.model, local_files_only=True, dtype=torch.bfloat16, device_map="cpu").eval()
    model.model.visual.register_forward_hook(round_image_vectors)
    save_file(quantise(model, inputs), arguments.output)
    print(f"{arguments.output}: {arguments.output.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
