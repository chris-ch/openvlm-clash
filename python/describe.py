"""Ask one vision-language model one question about one image; report the answer, time and GPU memory."""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, logging

GIB = 2**30
# Of an image for Qwen3-VL, in pixels. Larger photos would need too much GPU memory.
LONGEST_SIDE = 1536


@dataclass
class Answer:
    text: str
    image_vectors: int
    prompt_tokens: int  # including the image vectors
    new_tokens: int
    first_token_seconds: float  # vision encoder, reading the prompt, and one token
    total_seconds: float
    peak_bytes: int  # GPU memory held by PyTorch, weights included


class Describer:
    """A model in 16 bits on the GPU. The answers are greedy, so they can be repeated."""

    def __init__(self, folder: Path) -> None:
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            folder, local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
        ).eval()

    def ask(self, image: Image.Image, question: str, tiles: int = 1, max_new_tokens: int = 400) -> Answer:
        # One tile is the whole image squeezed into 448 x 448, which gives 256 vectors. With more, the library cuts
        # the image into up to that many tiles and adds an overview.
        # Qwen3-VL has no tiles: it keeps the shape of the image and uses more vectors for a larger one.
        images_kwargs = {"crop_to_patches": tiles > 1, "max_patches": tiles}
        if self.model.config.model_type == "qwen3_vl":
            image = image.copy()
            image.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
            images_kwargs = {}
        content = [{"type": "image", "image": image}, {"type": "text", "text": question}]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"images_kwargs": images_kwargs},
        ).to("cuda", dtype=torch.bfloat16)

        torch.cuda.reset_peak_memory_stats()
        _, first_token_seconds = self._generate(inputs, 1)
        output, total_seconds = self._generate(inputs, max_new_tokens)
        prompt_tokens = inputs["input_ids"].shape[1]
        new = output[0, prompt_tokens:]
        return Answer(
            text=self.processor.decode(new, skip_special_tokens=True).strip(),
            image_vectors=int((inputs["input_ids"] == self.model.config.image_token_id).sum()),
            prompt_tokens=prompt_tokens,
            new_tokens=len(new),
            first_token_seconds=first_token_seconds,
            total_seconds=total_seconds,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )

    def ask_all(self, images: list[Image.Image], question: str, max_new_tokens: int = 200, batch: int = 8) -> list[str]:
        """The same question about many images, 256 vectors each. All prompts are equally long, so nothing is padded."""
        texts = []
        fixed = {"crop_to_patches": False}
        if self.model.config.model_type == "qwen3_vl":
            images = [image.resize((512, 512), Image.Resampling.BICUBIC) for image in images]
            fixed = {"do_resize": False}
        for start in range(0, len(images), batch):
            conversations = [
                [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
                for image in images[start : start + batch]
            ]
            inputs = self.processor.apply_chat_template(
                conversations,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"images_kwargs": fixed},
            ).to("cuda", dtype=torch.bfloat16)
            output, _ = self._generate(inputs, max_new_tokens)
            new = output[:, inputs["input_ids"].shape[1] :]
            texts += [text.strip() for text in self.processor.batch_decode(new, skip_special_tokens=True)]
        return texts

    def _generate(self, inputs, max_new_tokens: int) -> tuple[torch.Tensor, float]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        return output, time.perf_counter() - start


def load_image(path: Path) -> Image.Image:
    # Photos from telephones store their rotation separately.
    return ImageOps.exif_transpose(Image.open(path.expanduser())).convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="folder of the model")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--tiles", type=int, default=1, help="most tiles to cut the image into (default: 1)")
    parser.add_argument("--chip", type=Path, help="4-bit weights from chip.py: answer as the board would, from 256 image vectors")
    arguments = parser.parse_args()

    # Hides progress bars, and a warning that the output matrix is not shared with the embedding table: we know.
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    image = load_image(arguments.image)
    start = time.perf_counter()
    describer = Describer(arguments.model)
    loading_seconds = time.perf_counter() - start
    if arguments.chip:
        from chip import apply_formats, round_encoder_activations, round_encoder_weights  # only when needed: it loads more

        apply_formats(describer.model, arguments.chip)
        round_encoder_weights(describer.model)
        round_encoder_activations(describer.model, 128)  # the format proposed for the ARM processor
        print(describer.ask_all([image], arguments.question)[0])
        return
    describer.ask(image, arguments.question, arguments.tiles, max_new_tokens=2)  # the first run is slower: not counted
    answer = describer.ask(image, arguments.question, arguments.tiles)

    print(f"model     {arguments.model.name}")
    print(f"image     {arguments.image} ({image.width} x {image.height})")
    print(f"question  {arguments.question}")
    print(f"answer    {answer.text}")
    print(f"tokens    {answer.prompt_tokens} in, of which {answer.image_vectors} from the image; {answer.new_tokens} out")
    print(f"time      {answer.total_seconds:.2f} s, first token after {answer.first_token_seconds:.2f} s"
          f" (loading the model: {loading_seconds:.1f} s)")
    print(f"memory    {answer.peak_bytes / GIB:.2f} GiB at most, held by PyTorch")


if __name__ == "__main__":
    main()
