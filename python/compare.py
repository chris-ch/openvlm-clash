"""Ask every way of answering about every image, and compare the answers with images/list.jsonl.

The ways, for InternVL3.5-1B and -2B:
- choose: the model picks the event itself
- form: the model fills in what it sees, and a fixed rule picks the event
- Qwen3: the model describes the image in text, and Qwen3-1.7B picks the event from the text
The questions were tuned on the trial images only."""

import argparse
import gc
import json
import re
from collections.abc import Callable
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

from describe import Describer, load_image

EVENTS = ["fire_or_smoke", "missing_helmet", "blocked_exit", "open_gate", "person", "vehicle", "other", "none"]
URGENCIES = ["none", "low", "high"]

RULES = """Choose the first event of this list that is clearly visible:
- fire_or_smoke: flames or smoke
- missing_helmet: a person doing building work with a bare head, cap or hat instead of a helmet
- blocked_exit: objects standing in front of an exit door
- open_gate: a gate that stands open
- person: a person
- vehicle: a car, van, lorry, forklift or digger
- other: something else that is wrong
- none: nothing of the above

Urgency: high if somebody can get hurt, low if it is worth a look, none if it is normal.

Answer only with JSON in this form:
{"event": "...", "urgency": "...", "description": "one short sentence"}"""

IMAGE_QUESTION = "This image comes from a camera at a building site, warehouse or entrance.\n" + RULES

FORM_QUESTION = """Look at this image and fill in this form. Answer with one line of plain JSON, without a code block:
{"description": "one short sentence", "fire_or_smoke": "yes or no", "people": "number of people you can see, \
0 if nobody", "bare_heads": "number of people without a helmet", "vehicle": "yes or no", \
"gate": "open, closed or no gate", "boxes_blocking_a_door": "yes or no"}"""

DESCRIBE_QUESTION = (
    "Describe this image in a few sentences. Say whether there are people and what they wear on their heads, vehicles, "
    "gates and whether they are open or closed, exits and whether something stands in front of them, and fire or smoke. "
    "Mention only what is clearly visible."
)

TEXT_QUESTION = (
    "This text describes the image of a camera at a building site, warehouse or entrance:\n\n{description}\n\n" + RULES
)


def load(text: str) -> tuple[dict, bool]:
    """The JSON object in the text, and whether the text was nothing but that object."""
    try:
        answer = json.loads(text)
        return (answer, True) if isinstance(answer, dict) else ({}, False)
    except json.JSONDecodeError:
        pass
    found = re.search(r"\{.*?\}", text, re.S)
    try:
        return (json.loads(found.group()) if found else {}), False
    except json.JSONDecodeError:
        return {}, False


def chosen(text: str) -> tuple[str | None, str | None, bool]:
    """Event, urgency, and whether the answer was valid without help."""
    answer, plain = load(text)
    event, urgency = answer.get("event"), answer.get("urgency")
    return event, urgency, plain and event in EVENTS and urgency in URGENCIES and "description" in answer


def derived(text: str) -> tuple[str | None, str | None, bool]:
    """The same from a form. The rules are those of images/README.md; the form does not know what is normal at night."""
    form, plain = load(text)
    people, bare = str(form.get("people")), str(form.get("bare_heads"))
    allowed = {"fire_or_smoke": ["yes", "no"], "vehicle": ["yes", "no"], "boxes_blocking_a_door": ["yes", "no"],
               "gate": ["open", "closed", "no gate"]}
    valid = plain and people.isdigit() and bare.isdigit() and all(form.get(k) in v for k, v in allowed.items())
    if not form:
        return None, None, False
    if form.get("fire_or_smoke") == "yes":
        return "fire_or_smoke", "high", valid
    if people.isdigit() and bare.isdigit() and int(people) > 0 and int(bare) > 0:
        return "missing_helmet", "high", valid
    if form.get("boxes_blocking_a_door") == "yes":
        return "blocked_exit", "high", valid
    if form.get("gate") == "open":
        return "open_gate", "low", valid
    if people.isdigit() and int(people) > 0:
        return "person", "none", valid
    return ("vehicle" if form.get("vehicle") == "yes" else "none"), "none", valid


def release() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def rewritten(folder: Path, descriptions: list[str]) -> list[str]:
    """Qwen3 turns each description into JSON, without its thinking mode."""
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, dtype=torch.bfloat16, device_map="cuda")
    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": TEXT_QUESTION.replace("{description}", description)}],
            add_generation_prompt=True, enable_thinking=False, tokenize=False,
        )
        for description in descriptions
    ]
    answers = []
    for start in range(0, len(prompts), 8):
        inputs = tokenizer(prompts[start : start + 8], padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        new = output[:, inputs["input_ids"].shape[1] :]
        answers += [text.strip() for text in tokenizer.batch_decode(new, skip_special_tokens=True)]
    del model
    release()
    return answers


def report(way: str, entries: list[dict], answers: list[str], read: Callable = chosen) -> list[dict]:
    rows = []
    for entry, text in zip(entries, answers, strict=True):
        event, urgency, valid = read(text)
        rows.append({"way": way, "id": entry["id"], "expected": entry["event"], "event": event, "valid": valid,
                     "expected_urgency": entry["urgency"], "urgency": urgency, "text": text})
    eventful = [r for r in rows if r["expected"] != "none"]
    urgent = [r for r in rows if r["expected_urgency"] == "high"]
    ordinary = [r for r in rows if r["expected"] == "none"]

    def count(some: list[dict], test: Callable[[dict], bool]) -> str:
        return f"{sum(map(test, some))} of {len(some)}"

    print(f"\n== {way}")
    print(f"right event      {count(rows, lambda r: r['event'] == r['expected'])}")
    print(f"missed events    {count(eventful, lambda r: r['event'] == 'none')}, urgent {count(urgent, lambda r: r['event'] == 'none')}")
    print(f"invented events  {count(ordinary, lambda r: r['event'] != 'none')}")
    print(f"right urgency    {count(rows, lambda r: r['urgency'] == r['expected_urgency'])}")
    print(f"valid JSON       {count(rows, lambda r: r['valid'])}")
    for r in rows:
        if r["event"] != r["expected"]:
            print(f"  {r['id']:13} {r['expected']:14} -> {r['event']!s:14} {' '.join(r['text'].split())[:170]}")
    return rows


def single(folder: Path, weights: Path, entries: list[dict], images: list) -> list[dict]:
    from chip import apply_formats  # only when needed: it loads more

    describer = Describer(folder)
    rows = []
    for state in ("unchanged", "chip"):
        if state == "chip":
            apply_formats(describer.model, weights)
        rows += report(f"{state} choose", entries, describer.ask_all(images, IMAGE_QUESTION))
        rows += report(f"{state} form", entries, describer.ask_all(images, FORM_QUESTION), derived)
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=["trial", "test"], default="trial")
    parser.add_argument("--models", type=Path, default=Path("data"), help="folder with the InternVL models")
    parser.add_argument("--qwen", type=Path, required=True, help="folder of Qwen3-1.7B")
    parser.add_argument("--single", type=Path, help="only this model, unchanged and with the weights from --chip")
    parser.add_argument("--chip", type=Path, help="4-bit weights from chip.py")
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    arguments = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()

    lines = Path("images/list.jsonl").read_text().splitlines()
    entries = [e for e in map(json.loads, lines) if e["id"].startswith("trial") == (arguments.set == "trial")]
    images = [load_image(Path("data/images") / f"{e['id']}.jpg") for e in entries]
    if arguments.single:
        rows = single(arguments.single, arguments.chip, entries, images)
        write(arguments.results / f"{arguments.set}-{arguments.single.name}.jsonl", rows)
        return
    rows = []
    descriptions = {}
    for size in ("1b", "2b"):
        describer = Describer(arguments.models / f"internvl3.5-{size}")
        rows += report(f"{size} choose", entries, describer.ask_all(images, IMAGE_QUESTION))
        rows += report(f"{size} form", entries, describer.ask_all(images, FORM_QUESTION), derived)
        descriptions[size] = describer.ask_all(images, DESCRIBE_QUESTION)
        del describer
        release()
    answers = rewritten(arguments.qwen, descriptions["1b"] + descriptions["2b"])
    for size, found in (("1b", answers[: len(entries)]), ("2b", answers[len(entries) :])):
        some = report(f"{size} Qwen3", entries, found)
        rows += [r | {"described": d} for r, d in zip(some, descriptions[size], strict=True)]

    write(arguments.results / f"{arguments.set}.jsonl", rows)


if __name__ == "__main__":
    main()
