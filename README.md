# OpenVLM Clash

From an image to a structured answer in text, on a small FPGA board, without a cloud.

> **Status: paused** since 2026-12-21, until the language chip of openllm-clash runs on a real board. Then the goal is a photo describer: it takes a
> picture, describes it without a cloud, and takes the next one, about every 2 minutes (estimate). It is not meant for alarms or video. No hardware
> was designed here yet.

## What we found

The question was whether a vision-language model of about 2 billion parameters, small enough for an AMD Kria KR260, understands images well
enough. The language part was meant to run on the chip design of [openllm-clash](https://github.com/chris-ch/openllm-clash), which
runs Qwen3-1.7B on that board in simulation. Everything below was measured on a laptop, not on a board.

- **Good:** InternVL3.5-2B and Qwen3-VL-2B understand most scenes. They answered 44 and 47 of 50 simple questions correctly, and nearly always saw
  whether a person or a fire was there.
- **Not good enough for a device that works alone:** 21 and 16 of their 50 descriptions contained a mistake; at most 10 were allowed. On 32 images of building sites,
  warehouses and entrances, no way of asking passed the limits. They judge states badly, such as an open gate or a blocked door.
- **More detail helps:** at full resolution, which should take the board minutes per image, Qwen3-VL-2B answered 49 of 50 questions, and 14
  descriptions had a mistake. Checked with the same care, the reduced images gave 22, not the 16 first counted.
- **The number formats of the chip show no visible loss:** with simulated 4-bit weights and INT8, Qwen3-VL-2B answered 47 of 50
  questions, and 20 descriptions had a mistake, against those 22.
- **The image encoder in 8 bits may cost some quality:** in the best 8-bit format, 47 of 50 questions were right and 25 descriptions had a mistake; 23 were allowed.
- **The chip would need small changes** to accept images, judging from its code, and one large one: the image encoder.
- **Larger models:** of two with 4 billion parameters, Qwen3-VL-4B was hardly better than the 2B (20 against 23 descriptions with a mistake, judged together). Qwen3.5-4B was
  clearly better (14, twice), but needs a kind of layer that the chip does not have. The smaller Qwen3.5-2B had 20.
  In simulated 4-bit weights and 8-bit values Qwen3.5-4B shows no visible loss. On paper, new hardware for it fits the KR260 and needs 35 to 65 s per image. With the image encoder on the FPGA too, it would be about 30 s. Its least certain part is [built and tested](doc/state-unit.md) in simulation and fits easily. Models above that do not fit the 4 GB of the board; we did not test them.

The tests are small, and the descriptions were judged by an AI assistant; see the results for the limits. All tests can be repeated with `make`.

| Document | Contents |
| --- | --- |
| [Plan](doc/plan.md) | Steps, and what decides whether to go on |
| [Results](doc/results.md) | Findings, measurements and decisions |
| [State unit](doc/state-unit.md) | Hardware for the linear attention of Qwen3.5: arithmetic and order of work |
| [Image encoder](doc/encoder.md) | Integer arithmetic for the image encoder of Qwen3.5; its four calculating blocks are built |
| [Order of work in the encoder](doc/encoder-order.md) | The sequencer that drives those blocks from the colours to the image vectors; built, and bit-exact in simulation for a whole encoder of two layers and 8 patches. Placed by Vivado: 37% of the LUTs at 250 MHz, about 4.3 s per picture (estimate) |
| [Start prompt](doc/start-prompt.md) | How to take over in a new Claude Code session |

## Try it

`make setup` once, then ask about any image. Everything runs on your own computer:

```sh
make describe IMAGE=~/photo.jpg QUESTION="Is there a person?"
```

The answers come from Qwen3-VL-2B, at the image's own resolution. In our test 14 of 50 descriptions still contained a mistake. To repeat the tests, `make setup-tests` downloads the
other models; the test images have to be fetched from the links in `images/`.

Run `make` to list the commands. The hardware tests (`make hardware-test`) also need Docker and openllm-clash next to this project. The Python parts need [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 8 GB.

## Licence

[MIT](LICENSE). The models have their own licences. Much of the work is done with Claude, an AI assistant by Anthropic.
