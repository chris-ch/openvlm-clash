# OpenVLM Clash

**A picture goes in, a short description or a JSON answer comes out: on a small FPGA board, with no cloud, and with the
hardware written in Haskell.**

This project turns the vision-language model [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) into a hardware design for the
AMD Kria KR260, a board of about $350. Both stages of the model run on the board's FPGA: the vision encoder that turns the
picture into vectors, and the language decoder that reads them and writes the answer. The hardware is written in
[Clash](https://clash-lang.org/), which compiles Haskell to Verilog. On these pages, "the chip" means the FPGA with this design
loaded.

<p align="center">
  <a href="https://commons.wikimedia.org/wiki/File:Martin_Annis_Crossing_(1).jpg"><img
    src="https://upload.wikimedia.org/wikipedia/commons/thumb/9/92/Martin_Annis_Crossing_%281%29.jpg/960px-Martin_Annis_Crossing_%281%29.jpg"
    width="480" alt="A path covered with autumn leaves leads to a railway level crossing, with a sign at the top and tall buildings behind"></a>
</p>

> A quiet railroad crossing at Martin Annis Crossing is shown, with a paved walkway leading to the tracks and a signpost
> displaying the crossing name. The scene is set in an urban environment with tall apartment buildings visible in the background,
> surrounded by bare trees and fallen leaves on the ground.

<p align="center">
  <sub>The chip's description of this picture, word for word, on the simulated board: 58 words in 38.5 s of chip time.
  Picture: "Martin Annis Crossing (1)" by Peacearth, <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</sub>
</p>

> **Status, 30 December 2026: ready for a first board, not yet run on one.** Everything is built and checked in simulation,
> bit for bit against our model in Python, and the bitstream meets its clock. The sister project
> [openllm-clash](https://github.com/chris-ch/openllm-clash), whose first blocks this chip started from, runs on a real KR260.
>
> **Do you have a KR260?** Please try it: see the [tester's guide](doc/board-testers.md) and the
> [ready-made package](https://github.com/chris-ch/openvlm-clash/releases/tag/v0.1.1). Even the memory test alone helps.

## What it is for

A small box with a camera. You put it somewhere: a workshop, a field, a warehouse, a shop window. Every minute or two it looks,
and tells you in plain words what it sees. You can also ask a question about the scene, such as "Is the gate open?" or "Is
anything blocking the path?", and get an answer that other software can use directly.

The pictures never leave the box: no internet, no subscription, nobody else sees what it sees. It does not recognise or
identify people. It suits things that change slowly: it is not an alarm or a video camera, since it takes about 40 seconds
per picture.

## Results

| | | |
| --- | --- | --- |
| One description of 58 words | **38.5 s** | Measured on the simulated board |
| Of which | 6.5 s for the picture, 17.2 s for reading it and the question, 14.7 s for the words | Estimated from the cycles of each step |
| Picture | 512 × 512 pixels, 256 image vectors | |
| Numbers | 4-bit weights, 8-bit activations, integers only | |
| Descriptions with a mistake | **18 of 50**, above our target of at most 10. Unchanged, Qwen3.5-4B had 14 where Qwen3-VL-2B had 23, judged together | Measured in Python on the version closest to the chip: 4-bit weights in both stages, 8-bit activations, in floating point. Judged by an AI assistant (Claude) |
| The chip's integers | Change nothing visible: on the 50 test scenes, the model's guesses for the next word moved less than the limit we set before, and less than the test can tell apart from chance | Measured in Python |
| Clock | 166.7 MHz | Met after place and route |
| LUTs | 88,818 (76%) | After place and route |
| DSPs | 819 (66%) | After place and route |
| Block RAM, UltraRAM | 134.5 (93%), 44 (69%) | After place and route |
| Power of the FPGA chip | 4.6 W | Vivado's estimate |

The times come from the clock cycles of the simulated board, whose memory brings 64 bytes in every cycle. On the real board the
memory is shared with Linux and may be slower; [`./openvlm memory-test`](doc/board.md#the-memory-test) measures it there.

## How it works

```text
 ARM processor, Linux, Python                       FPGA, Haskell/Clash
+------------------------------+   picture,       +-------------------------------------+
| JPEG to colours and patches  |   question       | encoder sequencer   language        |
| question to words and back   | ---------------> |                     sequencer       |
| choice of the next word      |                  |      shared blocks:                 |
| text or JSON out             | <--------------- | matrix engine (4-bit weights),      |
+------------------------------+  20 best words   | attention, state unit, vector unit, |
                                                  | convolution, gates, converter       |
                                                  +-------------------------------------+
                                                                    |
                                                  DDR4 memory: weights, image vectors, cache
```

The two stages take turns on one set of calculating blocks, each driven by its own sequencer. Three of every four layers of the
language decoder have linear attention, with a state of fixed size instead of a cache; the state unit is the block built for
them. The ARM processor starts each step through a few registers and reads back the 20 best words.

| Document | Contents |
| --- | --- |
| [Plan](doc/plan.md) | What is done, and what comes next on the board |
| [Results](doc/results.md) | Every measurement, analysis and decision, with its date |
| [One design for both stages](doc/design.md) | How the encoder and the language decoder share the FPGA |
| [Vision encoder](doc/encoder.md), [its order of work](doc/encoder-order.md) | Integer arithmetic, and the sequencer that drives the blocks |
| [Language decoder](doc/language.md), [its order of work](doc/language-order.md) | The same for the language part |
| [State unit](doc/state-unit.md) | Hardware for the linear attention of Qwen3.5 |
| [The chip for the board](doc/board.md) | Memory ports, registers, the memory test, and how the software drives the chip |
| [Board guide](doc/board-setup.md) | From the box to a description on the KR260 |
| [Tester's guide](doc/board-testers.md) | Try it on your own KR260, without building anything |

## How the model was chosen

Smaller models came first, all measured on a laptop with 50 general scenes and 32 pictures of building sites, warehouses and
entrances ([results](doc/results.md)):

- InternVL3.5-2B and Qwen3-VL-2B answered most simple questions, but 16 to 21 of their 50 descriptions had a mistake, against
  at most 10 allowed. They judge states such as an open gate badly.
- **Qwen3.5-4B made clearly fewer mistakes**, and shows no visible loss with 4-bit weights and 8-bit activations. It needs
  linear attention, which openllm-clash's chip did not have, so new hardware was designed for it.
- **But it misses our own target.** About 14 to 22 of 50 descriptions contain a mistake in its unchanged form, depending on the
  run, and 18 in the version closest to the chip: better than the others, but above our target of 10. Most are single wrong
  details in an otherwise correct description: an object that is not there, misread text, a wrong count or colour.

The tests are small, and the descriptions were judged by an AI assistant; see the results for the limits. The code of the
earlier models was removed on 2026-12-30; their tests can be repeated at commit 4ce9b8b.

## Getting started

Run everything from the repository root; `make` alone lists all targets. The Haskell tools run in a container, so the host
needs only Docker and `make` for them. The Python parts need [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 8 GB.
Vivado 2025.2 is needed only for place and route.

```shell
make image                     # build the container with GHC and Clash, once
make hardware-test             # the hardware tests, against vectors from the Python model
make host-test                 # the software for the ARM processor

make setup                     # the Python packages and Qwen3.5-4B (9 GB)
make chip35-model              # round its language decoder to 4-bit weights
make chip35-encoder            # the same for its vision encoder
make describe IMAGE=~/photo.jpg  # your own picture, in the chip's integers (QUESTION="..." for another question)
make board-memory              # the board's memory before the first picture (2.5 GB)

make hardware-board-simulator  # the whole board in Verilator
make chip35-language-memory ARGS="--scene 0 --picture --layers 4 --positions 264 --encoder-layers 1"
make board-check               # that case through the simulated board, compared with Python (about 30 minutes, estimate)
make memory-test               # the memory test on the simulated board
make bitstream                 # the chip for the KR260, about 2 h 30 min
make hardware-netlist-simulator netlist-case
make check-netlist             # that chip as Vivado synthesised it, against Python (about 5 hours)
make bitstream-memory-test     # the memory test for the KR260
make board-expected            # Python's results for the street picture, for the board's report
make board-package             # everything the board needs, then: make board-copy BOARD=ubuntu@<address>
make board-report-test         # its ./openvlm report without a board, correct and with four faults
make board-download            # the same as a download for testers
```

## Repository

| Folder | Contents |
| --- | --- |
| [`haskell/src/OpenVLM`](haskell/src/OpenVLM) | The hardware |
| [`haskell/test`](haskell/test) | Its tests, with vectors from the Python model |
| [`host`](host) | The software on the ARM processor: picture, words, driving the chip, text or JSON out |
| [`python`](python) | Model tests, quantisation and the exact integer model |
| [`board`](board) | Set-up and commands on the board |
| [`tools`](tools) | Simulation with Verilator, Vivado scripts, packaging |
| [`images`](images) | The test pictures: their links, authors and free licences (the files are downloaded) |

## Board

The target is the **AMD Kria KR260** (`xck26-sfvc784-2LV-c`): 117,120 LUTs, 1,248 DSPs, 144 block RAMs, 64 UltraRAMs, 4 GB of
DDR4 and an ARM processor that runs Linux. Vivado 2025.2 supports this part without a licence, up to and including the
bitstream. The KV260 carries the same K26 module, but nobody has tried this design on it.

## Author

Created by Christophe Alexandre ([chris-ch](https://github.com/chris-ch)). Questions, test reports and ideas are welcome in the
[issues](https://github.com/chris-ch/openvlm-clash/issues).

## Licence

[MIT](LICENSE). Qwen3.5-4B has its own licence (Apache 2.0), from the Qwen team; this project is not affiliated with or endorsed
by the Qwen team or AMD. Much of the code was written with Claude, an AI assistant by Anthropic.
