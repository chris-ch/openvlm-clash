# Plan

> **Paused from 2026-12-21 to 2026-12-29,** until openllm-clash ran on the real board. It did on 2026-12-29, see
> [what it tells us](results.md#openllm-clash-on-a-real-board-what-it-tells-us).

## What remains before the real board

Status on 2026-12-29. openllm-clash runs on the real board, so the board stage can begin; it needs a KR260 for this chip.

**Done, without a board:**
- the model chosen (Qwen3.5-4B) and its small number formats tested on 50 scenes;
- the integer arithmetic of both stages, checked on the 50 scenes: [encoder.md](encoder.md), [language.md](language.md);
- the vision encoder built in hardware: bit-exact for a whole picture in Verilator, 4.08 s at 250 MHz, 36% of the LUTs;
- the state unit, the largest new block of the language decoder, built and measured alone;
- one design for both stages, on paper: [design.md](design.md);
- the language sequencer, and both stages on one set of blocks: a picture to its first words bit-exact in Verilator, 3,752 million
  cycles; placed and routed by Vivado at 200 MHz, 67% of the LUTs;
- the chip for the board, with the memory ports and registers of openllm-clash: a bitstream at 166.7 MHz, 74% of the LUTs,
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
- 3-bit weights: about a quarter less to read per pass; quality to test first, then a change to the matrix engine.

**Needed from elsewhere:**
- openllm-clash on the real board: its memory ports, Linux and the way of loading a bitstream, proven there;
- Linux kept below 0x5800_0000 (about 1.4 GB), because the chip's memory takes the upper window and the last 640 MB of the lower one.

**The largest risks before the board:**
- ~~the memory is two windows of 2 GB, not one~~ solved 2026-12-25 in our board: the weights in the upper window, the rest in the
  lower one from 0x5800_0000, checked bit-exact on the simulated board ([results](results.md#the-two-windows-of-memory-in-our-board));
  the bitstream built again with them, still 166.7 MHz;
- the memory of the board, above: openllm-clash sends all writes through one of its four ports, and both stages write more than its model.

**Then on the board:** measure the time per picture and the real delays of the memory; set the period (target to decide: 1 minute, or 2);
test one use on its own pictures.

## Next: a photo describer

Take a picture, describe it, take the next one. No cloud, no video, no alarms. Model: Qwen3-VL-2B in the chip's formats, 256 image vectors.

**Decided instead, 2026-12-21: Qwen3.5-4B, on new hardware.** It makes clearly fewer mistakes, see [results](results.md#qwen35-2b-and-the-best-model-a-second-time). Before
any hardware:

- [x] Does it survive 4-bit weights and INT8 on the 50 scenes? Yes, with the state in 16 bits: 16 descriptions with a mistake, unrounded 22
- [x] How many bits does the state of the linear attention need? 12 are enough, 8 are not. Proposed: 16, see [results](results.md#how-many-bits-does-the-state-need)
- [x] Estimate the size of the new hardware on the FPGA: about half of the LUTs and two thirds of the DSPs and block RAMs, on paper, see
      [results](results.md#how-large-would-the-hardware-for-qwen35-4b-be)
- [x] Build the state unit alone in Clash and place it with Vivado: 7,526 LUTs instead of the estimated 12,000, 300 MHz, see
      [results](results.md#the-state-unit-built-and-measured)
- [x] Estimate on paper what it takes to run the vision encoder on the FPGA: 7 to 9 s instead of 15 to 40 s, for about 9,000 LUTs more, see
      [results](results.md#what-would-the-image-encoder-need-on-the-fpga). **Decided: it goes on the FPGA**
- [x] Test the encoder of Qwen3.5-4B with 4-bit weights on the 50 scenes: it passes, 18 descriptions with a mistake against 19 with 8 bits, see
      [results](results.md#does-the-image-encoder-survive-4-bit-weights)
- [x] Write down the encoder's integer arithmetic ([encoder.md](encoder.md)) and check it on the 50 scenes: as good as the simulation, nothing overflows, see
      [results](results.md#the-image-encoder-in-integers)
- [x] Build the new vector operations in Clash (LayerNorm with mean and bias, GELU), test them bit for bit, and place them with Vivado: 4,607 LUTs, 300 MHz,
      see [results](results.md#the-vector-unit-of-the-image-encoder-built-and-measured)
- [x] The matrix engine with a scale for every 128 inputs and a bias: 12,159 LUTs, 276 DSPs, 300 MHz, see
      [results](results.md#the-matrix-engine-built-and-measured)
- [x] Attention for the encoder, heads of 64, every patch looks at every patch: 8,490 LUTs, 288 DSPs, 300 MHz, 0.8 s per picture, see
      [results](results.md#the-attention-built-and-measured)
- [x] Conversion to INT8 with a scale for every 64, 128 or 256 values, without pauses: 2,300 LUTs, 8 DSPs, 300 MHz, see
      [results](results.md#the-conversion-to-int8-built-and-measured)
- [x] The order of work for one layer, on paper: two halves per layer, about 4 s per picture, see [encoder-order.md](encoder-order.md)
- [x] Build that order of work, and run a small encoder (few patches, two layers) in simulation against the integers in Python: bit-exact for two layers of 8 patches, 7% slower than
      calculated, about 4.2 s per picture (estimate), see [results](results.md#the-order-of-work-in-the-encoder-built-and-simulated)
- [x] The steps at the start (patches, positions) and at the end (four patches merged into one image vector), then a whole small encoder in simulation: bit-exact for two layers of
      8 patches, from the colours to the image vectors; about 4.3 s per picture (estimate), see [results](results.md#the-start-and-the-end-of-the-encoder-built-and-simulated)
- [x] Size of the sequencer on the FPGA, with Vivado: the whole encoder takes 61,444 LUTs (52%) and 623 DSPs, the sequencer alone about 18,000 LUTs instead of 3,000 to 5,000;
      161 MHz instead of 250, see [results](results.md#the-whole-encoder-placed-with-vivado)
- [x] Make the sequencer smaller and reach 250 MHz: 43,028 LUTs (37%) for the whole encoder, 253 MHz, see
      [results](results.md#the-sequencer-made-smaller-and-faster-250-mhz)
- [x] A whole picture in simulation, with Verilator: bit-exact, 1,018,914,723 cycles, 4.08 s at 250 MHz, see
      [results](results.md#a-whole-picture-simulated-with-verilator)
- [x] Test the language decoder of Qwen3.5-4B with a scale for every 128 values instead of one for each vector, on the laptop: better, distance 0.0945 instead of
      0.1373, see [results](results.md#the-language-part-with-a-scale-for-every-128-values)
- [x] More timing margin at 250 MHz: slack +0.097 ns (256 MHz), 42,585 LUTs, bit-exact, see
      [results](results.md#more-timing-margin-at-250-mhz)

Still to do, rewritten on 2026-12-22 for Qwen3.5-4B with the vision encoder on the FPGA:

- [x] openllm-clash runs on the real board (in that project, 2026-12-29)
- [x] Check on paper that the vision encoder and the language decoder fit on the KR260 together: as two separate stages no (111% of the DSPs); sharing the matrix engine, the
      attention and the conversion to INT8, about 61% of the LUTs, 64% of the DSPs and 84% of the block RAM (estimate), see
      [results](results.md#do-the-image-encoder-and-the-language-part-fit-on-the-kr260-together)
- [x] Write down the integer arithmetic of the language decoder ([language.md](language.md)) and check it on the 50 scenes: distance 0.0862 against 0.0946 for
      the simulation before, nothing overflows, see [results](results.md#the-language-part-in-integers)
- [x] One design for both stages, on paper: two sequencers take turns on the blocks of the encoder, which need small changes; two small new blocks; about
      2.4 GB of memory, so Linux has to keep to 1.5 GB, see [design.md](design.md)
- [x] Vector unit: one table for GELU, SiLU, sigmoid and softplus; a product of two vectors; the small constant of a norm. The 50 scenes again with
      the norms of 2,560 told 2,048 and SiLU in steps of 1/32: +0.0020, it passes; 287 MHz alone, see
      [results](results.md#the-vector-unit-for-both-halves-built-and-measured)
- [x] Attention with a last position: not needed, K and V go only up to the position of the round; the conversion gives the sums of the
      squares. Bit-exact, converter 279 MHz, see [results](results.md#causal-attention-and-the-sums-of-the-squares-built-and-tested)
- [x] The short convolution and the gates: bit-exact, 346 and 274 MHz alone, see [results](results.md#the-short-convolution-and-the-gates-built-and-measured)
- [x] The order of work in the language decoder, on paper: about 27 s per picture (estimate), no guessing at first, see [language-order.md](language-order.md)
- [x] The language sequencer: one layer of each kind, then the whole language decoder, bit-exact against `language.py`. In parts, each tested on its own:
  - [x] a. The memory of a small language decoder for the test: real weights of the first four layers (three linear, one normal), a few positions in
        two passes, and what the memory holds afterwards, from `language.py` (`python/language_memory.py`)
  - [x] b. The frame of a pass and the MLP, which every layer has: x in and out, norm, gate and up, SiLU(gate) x up, down: bit-exact on four
        real layers, two passes, see [results](results.md#the-frame-of-a-pass-and-the-mlp-of-the-language-sequencer-bit-exact)
  - [x] c. The normal attention layer: Q, K, V, their norms and rotation, K and V into the cache, causal attention, the gate: bit-exact
        on layer 3 alone, two passes, see [results](results.md#the-normal-attention-layer-in-the-language-sequencer-bit-exact)
  - [x] d. The linear layer: the convolution with its history, the gates, the state unit with the state in and out of DRAM, the gated norm:
        bit-exact on layer 0 alone, two passes, see [results](results.md#the-linear-attention-layer-in-the-language-sequencer-bit-exact).
        The four layers whole as well, see [results](results.md#the-linear-attention-layer-in-the-language-sequencer-bit-exact)
  - [x] e. The word table and the 20 best words at the end of a pass: bit-exact on layer 3 alone with the first 16,384 rows, two passes,
        see [results](results.md#the-word-table-and-the-20-best-words-in-the-language-sequencer-bit-exact)
  - [x] f. The whole language decoder on one scene in Verilator: all 32 layers, the whole word table, 287 positions of prompt and 4 words of
        answer: bit-exact, 152 ms per word and 10.3 s for the prompt (cycles at 250 MHz), see
        [results](results.md#the-whole-language-part-in-verilator-on-one-scene)
- [x] Both stages on the shared blocks, in Verilator, then the size with Vivado. In parts:
  - [x] a. The language decoder alone through Vivado at 250 MHz: its measured size and speed, in place of the estimate (`make hardware-size UNIT=language`).
        58% of the LUTs, 75% of the block RAM, 180 MHz, see [results](results.md#both-halves-on-one-set-of-blocks)
  - [x] b. The shared blocks out of both sequencers: each sequencer gives the inputs of the engine, attention, converter, vector unit and memory
        ports and takes their outputs. Nothing else changes: the tests stay bit-exact, with the same cycles. Done
  - [x] c. In Python, one picture from its colours to its words in integers: the integer encoder's image vectors go into the integer language
        decoder, and the memory of both stages before and after (`make chip35-language-memory ARGS="--scene 0 --picture"`, 67 s)
  - [x] d. One chip with both sequencers and one set of blocks, multiplexers chosen by the sequencer that works; the encoder writes its
        image vectors straight into the x of the language decoder. In Verilator: a picture to its words, bit-exact against c.
        3,752 million cycles, 15.0 s at 250 MHz, see [results](results.md#both-halves-on-one-set-of-blocks)
  - [x] e. That chip through Vivado at 250 MHz. First try: placed, but the wires too full to route. With the store of the
        engine's inputs shared: placed and routed, 69% of the LUTs, 94% of the block RAM, **165 MHz** (about 23 s for a picture),
        see [results](results.md#both-halves-on-one-set-of-blocks)
  - [x] f. A faster clock, bit-exact: registers after the reads of the feeders' memories, the language decoder's groups in two
        cycles, more effort from Vivado. **201 MHz** (slack +0.025 ns at 200 MHz), 67% of the LUTs; about 18.8 s for a picture
        (estimate), see [results](results.md#both-halves-on-one-set-of-blocks)
- [x] Design on paper how the image vectors reach the language decoder: their format in memory, and the order of the steps. Done in step 5: the
      encoder writes them straight into x, in S16.16; openllm-clash did not need to change
- [x] Build the remaining blocks of the language decoder of Qwen3.5-4B (the state unit is built and measured alone): the short convolution, the gates, the wider vectors.
      Done in step 4
- [ ] On the board: measure the encoder (4.08 s per picture in simulation), the language decoder, and the real delays of the memory shared with the ARM processor
- [ ] Set the sampling period from the measured time, by the [rule](results.md#how-often-can-the-board-look). First target: 2 minutes
- [ ] Choose one use with slow changes, and test it on its own pictures with limits agreed before, with more than 50 pictures if possible

The list written before, for Qwen3-VL-2B with the vision encoder on the ARM processor, is replaced by the one above:

- [x] openllm-clash runs on the real board (2026-12-29)
- [x] Number format for the vision encoder: 8 bits, with a scale for every 128 values. 25 descriptions with a mistake where 23 were allowed; finer
      values do not help further, see [results](results.md#with-finer-values-in-the-encoder)
- [ ] Measure the vision encoder on the ARM processor. All periods depend on this number, today an estimate of 15 to 40 s
- [ ] Agree with openllm-clash on the changes: image vectors as input, and a step that adds rows after the first three layers
- [ ] Set the sampling period from the measured time, by the [rule](results.md#how-often-can-the-board-look). First target: 2 minutes
- [ ] Choose one use with slow changes, and test it on its own pictures with limits agreed before. Include the 8-bit vision
      encoder, with more than 50 pictures if possible
- [ ] Only if a use needs it: the vision encoder on the chip, for shorter periods or more detail

The steps below are the history of the first question.

## Step 1: does a small model see well enough?

Compare InternVL3.5-1B and InternVL3.5-2B on the laptop, unchanged and in 16 bits. No hardware work before this is answered.

- [x] Download both models (`make setup`, about 7 GB)
- [x] Describe one image with each model, and note time and memory
- [x] Collect about 30 free images of building sites, warehouses and entrances, by day and by night. Include ordinary
      scenes in which nothing is wrong, about a third. *32, in `images/list.jsonl`*
- [x] Write down the right answer for every image **before** any model sees it
- [x] Fix the question and the answer format on a few **other** images, then leave them alone
- [x] Run both models on all images, and log the results

**Answer format**, a first proposal:

```json
{"event": "none | person | vehicle | open_gate | blocked_exit | missing_helmet | fire_or_smoke | other",
 "urgency": "none | low | high",
 "description": "one short sentence"}
```

**What to count**, per model:

| Measure | Question |
| --- | --- |
| Right event | Does it see what matters? |
| Missed events | How often does it say "none" when something is wrong? |
| Invented events | How often does it raise an alarm for an ordinary scene? |
| Valid format | Is the answer usable JSON without help? |

Also compare with the two-model way: InternVL describes the image in text, and Qwen3-1.7B turns that text into the JSON.
This was the original idea, and shows how much is lost on the way through text.

**Deciding:** 30 images show large differences only; one image is 3 points. Agree with the user on what is good enough before
looking at the results.

**Outcome, 2026-12-21:** no way of asking reached the agreed limits, see [results](results.md). The goal is
now a general device that describes any kind of scene. On 50 general scenes, Qwen3-VL-2B and InternVL3.5-2B understood most images,
but 16 and 21 of the 50 descriptions had a mistake.
Qwen3-VL-2B costs about the same on the chip as InternVL3.5-2B and is the proposed choice.

## Step 2: does it survive 4 bits?

With Qwen3-VL-2B, on the 50 general scenes.

- [x] Language decoder and image vectors in the formats of the chip: 4-bit weights in groups of 32 (GPTQ), INT8 activations and KV
      cache, 4-bit rows for the image vectors (`make chip-model`, `make chip-scenes`)
- [x] Find out which of these changes the model most (`make chip-causes`): the weights, then INT8; not the image vectors
- [x] The vision encoder in 8 bits: does not pass, 29 descriptions with a mistake where 23 were allowed
- [x] The first test (32 building-site images) with Qwen3-VL-2B: it fails like InternVL. Presence is seen well, states are not
- [ ] Decide what the device promises, see below

**Outcome, 2026-12-21:** same number of right answers, but 4 more descriptions with a mistake; 3 were allowed. See
[results](results.md#does-it-survive-the-formats-of-the-chip).

**Open decision:** promise only *whether something is there* (person, vehicle, fire), and test that on more images; or train the
model on states such as open gates and blocked doors. Neither is agreed yet.

## Step 3: on the chip

openllm-clash runs on the real board since 2026-12-29. Open questions:

- How image vectors get into the chip: a second table with its own exponent, see
  [results](results.md#what-each-model-needs-on-the-chip). 4 bits are enough
- For Qwen3-VL: a step that adds a row to the hidden state after the first three layers
- For InternVL instead: a separate output matrix
- Where the vision encoder runs: ARM processor first, or the shared engine. It needs LayerNorm, GELU, attention in both
  directions, biases, and learned positions, none of which the chip has
- Valid JSON: the software chooses each token, so it can allow only those that fit the format. The chip returns
  the 20 best candidates; what to do if none of them fits
- A light detector of motion or objects that decides when to ask the model
