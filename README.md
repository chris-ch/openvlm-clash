# OpenVLM Clash

From an image to a structured answer in text, on a small FPGA board, without a cloud.

## What it is for

A small box with a camera. You put it somewhere: a workshop, a field, a warehouse, a shop window. Every minute or two it looks, and
tells you in plain words what it sees. You can also ask it a question about the scene: "Is the gate open?", "How many boxes are on
the shelf?", "Is anything blocking the path?", and it answers in a form other software can use directly.

The pictures never leave the box. No internet, no subscription, nobody else sees what it sees. It does not recognise or identify
people.

It suits watching things that change slowly. It is not an alarm or a video camera: it takes about half a minute to think about
each picture.

## Where the work stands

> **Status:** board work waits until the language chip of openllm-clash runs on a real board (expected in February 2027). The goal is a photo describer
> with **Qwen3.5-4B**: it takes a picture, describes it without a cloud, and takes the next one. One picture every 2 minutes is good enough for some uses;
> the processing time is about 30 s per picture (estimate). It is not meant for alarms or video. **The image encoder is built** for the FPGA: bit-exact for a
> whole picture in simulation, 4.08 s per picture in simulated cycles, and placed by Vivado at 250 MHz. The language part's arithmetic is checked in integers
> on 50 scenes, and **its calculating blocks are built**, bit-exact against Python. **Its sequencer is built:** the whole language part is bit-exact
> in simulation (Verilator) on one scene, 152 ms per word in simulated cycles. About 26 s per picture, from those cycles.

## What remains before the board

Without a board, in this order ([details](doc/plan.md#what-remains-before-the-real-board)):

1. ~~Small changes to three blocks built for the encoder: the vector unit, attention, and the conversion to INT8.~~ Done; attention needed none.
2. ~~Two small new blocks for the language part: the short convolution and the gates.~~ Done.
3. **The language sequencer:** done. The whole language part (32 layers, the word table, the 20 best words) is bit-exact in Verilator
   on one scene: 10.3 s for the prompt and 152 ms per word of the answer, in simulated cycles at 250 MHz.
4. Both halves together in simulation (Verilator), from a picture to its description; then size and speed with Vivado.
5. The chip for the board, with the memory ports of openllm-clash, and the software on the ARM processor.

Needed from elsewhere: openllm-clash running on the real board, and Linux kept to about 1.5 GB of the 4 GB (both halves need about 2.4 GB, estimate).
Both halves together, placed and routed by Vivado: 67% of the LUTs, 94% of the block RAM, **200 MHz**, about 19 s per picture (estimate).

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
- **For Qwen3-VL-2B, the image encoder in 8 bits may cost some quality:** in the best 8-bit format, 47 of 50 questions were right and 25 descriptions had a mistake; 23 were allowed.
- **Larger models:** of two with 4 billion parameters, Qwen3-VL-4B was hardly better than the 2B (20 against 23 descriptions with a mistake, judged together). Qwen3.5-4B was
  clearly better (14, twice), but needs a kind of layer that the chip does not have. The smaller Qwen3.5-2B had 20.
  In simulated 4-bit weights and 8-bit values Qwen3.5-4B shows no visible loss. Models above that do not fit the 4 GB of the board; we did not test them.
- **Decided: Qwen3.5-4B, on new hardware, with the image encoder on the FPGA too.** On paper, the language part fits the KR260 and needs 35 to 65 s per image;
  with the encoder on the FPGA, the whole picture takes about 30 s (estimate). Its least certain part, the state unit, is [built and tested](doc/state-unit.md) in simulation and fits easily.
- **The image encoder of Qwen3.5-4B survives 4-bit weights:** 18 descriptions with a mistake, against 19 with 8-bit weights.
- **The image encoder is built** in Clash: the matrix engine, the attention, the vector operations, the conversion to INT8 and the sequencer that drives them. A whole picture in
  simulation (Verilator) is bit-exact with the integers in Python and takes 1,019 million cycles: **4.08 s at 250 MHz**, against 7 to 9 s estimated on paper. Placed by Vivado:
  42,585 LUTs (36%) and 617 DSPs (49%) of the KR260. Whether the language part fits beside it is not checked yet: added up with its paper estimate, the DSPs are too many.
- **The language part takes its matrix inputs with a scale for every 128 values,** like the encoder: the distance from the unrounded model falls from 0.1373 to 0.0945.
- **The language part in the integers of the hardware passes** on the 50 scenes: 0.0966 against 0.0946 simulated, nothing overflows. The vector unit of the
  encoder now serves both halves; attention needed no change; the short convolution and the gates are new. All are bit-exact against Python and each
  reaches 250 MHz alone in Vivado. Added up on paper with the rest, the shared design needs about 65% of the DSPs.

The tests are small, and the descriptions were judged by an AI assistant; see the results for the limits. All tests can be repeated with `make`.

| Document | Contents |
| --- | --- |
| [Plan](doc/plan.md) | Steps, and what decides whether to go on |
| [Results](doc/results.md) | Findings, measurements and decisions |
| [State unit](doc/state-unit.md) | Hardware for the linear attention of Qwen3.5: arithmetic and order of work |
| [Image encoder](doc/encoder.md) | Integer arithmetic for the image encoder of Qwen3.5; its four calculating blocks are built |
| [Language part](doc/language.md) | Integer arithmetic for the language part of Qwen3.5; checked on the 50 scenes; its blocks are built; its sequencer runs both kinds of layer and gives the 20 best words |
| [Order of work in the encoder](doc/encoder-order.md) | The sequencer that drives those blocks from the colours to the image vectors; built, and bit-exact in simulation for a whole picture (Verilator). Placed by Vivado: 36% of the LUTs at 250 MHz (up to 256 MHz); 4.08 s per picture in simulated cycles |
| [Order of work in the language part](doc/language-order.md) | Which block works when in a pass, where values wait, and about 27 s per picture (estimate); built in Clash for the layers, bit-exact on real weights |
| [One design for both halves](doc/design.md) | How the encoder and the language part share the FPGA, on paper; the order of the remaining work |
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
