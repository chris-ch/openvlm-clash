# Plan

> **Paused from 2026-12-21 to 2026-12-29,** until openllm-clash ran on the real board. It did on 2026-12-29, see
> [what it tells us](results.md#openllm-clash-on-a-real-board-what-it-tells-us).

## What remains before the real board

Status on 2026-12-30. openllm-clash runs on the real board, so the board stage can begin; it needs a KR260 for this chip.
This project no longer depends on openllm-clash: what it needed is copied here, with its fix for wide products in Vivado 2025.2.

**Done, without a board:**
- the model chosen (Qwen3.5-4B) and its small number formats tested on 50 scenes;
- the integer arithmetic of both stages, checked on the 50 scenes: [encoder.md](encoder.md), [language.md](language.md);
- the vision encoder built in hardware: bit-exact for a whole picture in Verilator, 4.08 s at 250 MHz, 36% of the LUTs;
- the state unit, the largest new block of the language decoder, built and measured alone;
- one design for both stages, on paper: [design.md](design.md);
- the language sequencer, and both stages on one set of blocks: a picture to its first words bit-exact in Verilator, 3,752 million
  cycles; placed and routed by Vivado at 200 MHz, 67% of the LUTs;
- the chip for the board, with memory ports and registers first copied from openllm-clash, now our own: a bitstream at
  166.7 MHz, 76% of the LUTs, no DSP slice that may have lost a register (2026-12-30),
  38.5 s for a description of 58 words on the simulated board (the 22.5 s said before were the picture up to its first words):
  [board.md](board.md).

**Still to do here, without a board, in this order:**

| | Work | Size | Done when |
| --- | --- | --- | --- |
| 1 | ~~Vector unit: one table for four functions, a product of two vectors, the constant of a norm~~ done 2026-12-22 | small: a change to a built block | bit-exact against `language.py`; the 50 scenes again with norms of 2,560 told 2,048 |
| 2 | ~~Attention with a last position; conversion with the sums of the squares~~ done 2026-12-22: attention needed no change | small | bit-exact tests |
| 3 | ~~Short convolution and gates~~ done 2026-12-22 | small, two new blocks | bit-exact tests, size with Vivado |
| 4 | ~~The language sequencer~~ done 2026-12-24 | the largest step, like the encoder's sequencer | one layer of each kind bit-exact in Clash, then the whole language decoder on one scene in Verilator |
| 5 | ~~Both stages on the shared blocks~~ done 2026-12-24, at 200 MHz | medium | a picture to its first words bit-exact in Verilator (a whole description takes about 5 hours to simulate, estimate); Vivado: it fits, at 250 MHz |
| 6 | ~~The chip for the board~~ done 2026-12-25, at 166.7 MHz (200 did not route) | medium | the bitstream builds and meets 200 MHz |
| 7 | ~~Software on the ARM processor~~ done 2026-12-25, in host/: picture to colours and positions, question to words, driving the chip, the next word from the 20 best, text or JSON out | medium; much from openllm-clash | from a JPEG file to a description, against the simulated chip |
| 8 | ~~Quality: the integer encoder and the integer language decoder together on the 50 scenes, and their descriptions read~~ done 2026-12-25: +0.0027 ± 0.0027 for the integers, scene 0 the board's 58 words, see [results](results.md#both-halves-in-integers-together) | small | the same limits as before |
| 9 | **Estimated 2026-12-25; decided by the user: to be decided after measuring the memory on the board** ([results](results.md#reconfiguring-the-fpga-between-the-two-halves-the-estimate)): 37.7 s with the encoder alone at 200 MHz, 32.4 s with both at 200, 25.3 s with 8 positions per pass of the prompt too; the board's memory speed decides. Was: one bitstream for each stage, the FPGA reconfigured between the encoder and the language decoder. Each stage then has the whole device: perhaps 200 MHz again, and passes of 16 positions instead of 4 for the prompt. A picture in perhaps 25 s instead of 38 (estimate, to be worked out first) | medium | an estimate from the measured cycles first, then the user decides |

**Left for later, without hardware changes first** (estimates of 2026-12-26; the user waits for the board before any of them):
- a smaller picture, 384 × 384 instead of 512: 144 image positions instead of 256, about 27 s instead of 38.5; quality to test first;
- short JSON answers for one real use: about 28 s with 20 words; the use and its pictures to choose;
- the language decoder's slow path (short convolution, 180 MHz alone): needed for any design at 200 MHz;
- 3-bit weights: about a quarter less to read per pass; quality to test first, then a change to the matrix engine;
- valid JSON by choice of words: the software allows only the words that fit the format; to decide, what it does when none of
  the chip's 20 best fits (today `--json` only wraps the free description);
- a light detector of motion or objects that decides when to ask the model.

**Needed from elsewhere:**
- ~~openllm-clash on the real board~~ done 2026-12-29: its memory ports, Linux and the way of loading a bitstream, proven there;
- Linux kept below 0x5800_0000 (about 1.4 GB), because the chip's memory takes the upper window and the last 640 MB of the lower one.

**The largest risks before the board:**
- ~~the memory is two windows of 2 GB, not one~~ solved 2026-12-25 in our board: the weights in the upper window, the rest in the
  lower one from 0x5800_0000, checked bit-exact on the simulated board ([results](results.md#the-two-windows-of-memory-in-our-board));
  the bitstream built again with them, still 166.7 MHz;
- the memory of the board: our memory ports send all writes through one of the four ports, as openllm-clash's do, and both
  stages write more than its model; the ports now place the bursts in the two windows themselves, not proven on a board.

**Then on the board:**
- measure the time per picture (38.5 s for 58 words on the simulated board), the encoder alone, and the memory shared with the
  ARM processor: `./openvlm memory-test` checks it and measures its speed for long and short reads;
- set the sampling period from the measured time, by the [rule](results.md#how-often-can-the-board-look) (target to decide:
  1 minute, or 2);
- choose one use with slow changes, and test it on its own pictures with limits agreed before, more than 50 if possible.

## How we got here

The details, with every measurement, are in [results](results.md).

1. **Does a small model see well enough?** (2026-12-21) InternVL3.5-1B and -2B on 32 pictures of building sites: no way of
   asking reached the agreed limits; states such as open gates are not seen. The goal became a general device that describes
   any scene, tested on 50 general scenes.
2. **Does it survive 4 bits?** (2026-12-21) Qwen3-VL-2B in the chip's formats: 4 more descriptions with a mistake than unchanged.
   The plan then was openllm-clash's chip with image vectors as input and the vision encoder on the ARM processor.
3. **A better model on new hardware** (decided 2026-12-21): Qwen3.5-4B makes clearly fewer mistakes. Its formats tested on the 50
   scenes, then the vision encoder (2026-12-22), the language decoder (2026-12-24) and both on one set of blocks, built here in
   Clash and bit-exact in Verilator; the chip for the board (2026-12-25); independent of openllm-clash (2026-12-29).
