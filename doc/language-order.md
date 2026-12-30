# The order of work in the language decoder

**Built in Clash for the layers** ([`Language/Layers.hs`](../haskell/src/OpenVLM/Language/Layers.hs)): a linear and a normal attention
layer with their MLPs, and the word table with the 20 best words. The whole language decoder is bit-exact in Verilator on one scene
(32 layers, 287 positions of prompt, 4 words of answer): 10.3 s for the prompt and 152 ms per word, in cycles at 250 MHz.
Which block works when, where values wait between the blocks, and how long a picture takes, for the language decoder of
Qwen3.5-4B. The arithmetic is in [language.md](language.md), the blocks in [design.md](design.md). The pattern is that of the encoder
([encoder-order.md](encoder-order.md)) and of openllm-clash: a sequencer runs a short list of steps, fixed in the hardware, with loops over
positions, heads and layers.

Times are **estimates**, from the cycles of the built blocks, at 250 MHz and 16 GB/s of memory (64 bytes per cycle). Nothing of this has run
on a board. The chip for the board runs at 166.7 MHz: there a description of 58 words takes 38.5 s, measured on the simulated board
([board.md](board.md)).

## What decides the order

1. **A pass reads all the weights once, for up to four positions.** The engine takes four positions at a time, as in the encoder and in
   openllm-clash. The weights are about 1.9 GB, so a pass takes at least 119 ms; everything else is small next to it.
2. **The prompt goes through four positions per pass,** about 300 positions for a picture and its question: 256 image vectors, the question and
   the words around them. The word table at the end is read only for the last position.
3. **The answer goes through one word per pass.** Each word needs the one before it. The 20 best words go to the ARM processor, which picks one
   and writes its number for the next pass, as in openllm-clash.
4. **What the layers remember stays in DRAM between passes:** the state of the 24 linear layers (25 MB), the last three values of their short
   convolution (2.4 MB), and K and V of the 8 normal attention layers (about 1 MB for 300 positions).

## One linear layer, for a pass of up to four positions

```text
read x -> hidden memory; RMSNorm (told 2,048) -> INT8 -> engine memories
engine: in_proj qkv, z, a, b -> wide memory                  12,352 rows
read the last three values of the convolution -> history memory
convolution (history, wide) -> SiLU -> INT8 in heads of 128  q, k: with their sums of squares
    q, k, v -> state unit inputs; scales of V -> gates
a + bias -> softplus; b -> sigmoid (vector unit) -> gates -> factors -> state unit
read the state of each head -> state unit -> results -> wide memory; state back to DRAM     32 heads
last three values of the convolution -> DRAM
RMSNorm of each head of 128 (24 fraction bits) x SiLU(z) -> INT8 -> engine memories
engine: out_proj -> wide memory; + x -> hidden memory
the MLP, below
```

## One normal attention layer

```text
read x -> hidden memory; RMSNorm -> INT8 -> engine memories
engine: q (with its gate), k, v -> wide memory               10,240 rows
q_norm, k_norm (heads of 256); rotation of the first 64 values (cos and sin of each position from DRAM)
K, V -> INT8 -> DRAM, after the positions before; Q -> INT8 -> engine memories
for each position, for each of 4 K and V heads: the 4 query heads of that position
    K of the positions up to this one from DRAM -> engine: Q times K -> attention unit <- V
attention x sigmoid(gate) -> INT8 -> engine memories
engine: o_proj -> wide memory; + x -> hidden memory
the MLP, below
```

**The MLP**, in every layer: RMSNorm -> INT8 -> engine: gate and up -> wide memory -> SiLU(gate) x up -> INT8 -> engine: down -> wide memory ->
+ x -> DRAM.

**At the end of a pass**, for the positions that need a next word: RMSNorm -> INT8 -> engine: the word table, 248,320 rows -> the 20 best words
(the block copied from openllm-clash) -> to the ARM processor.

## Time

| For one pass | Cycles | Time |
| --- | --- | --- |
| Weights of a linear layer: 113 million in 4 bits with scales | 938,000 | |
| Weights of a normal attention layer: 107 million | 892,000 | |
| State unit, 32 heads: 4 positions, or 1 | 130,000, or 35,000 | |
| State in and out of DRAM, 2 MB per layer | 33,000 | |
| Vector unit and converter while the engine waits (about 6%, as in the encoder) | about 60,000 | |
| Attention, 4 rounds per position at 300 positions | about 11,000 per position | |
| **All 32 layers, four positions** | **about 36 million** | **about 143 ms** |
| **All 32 layers, one position** | **about 33 million** | **about 133 ms** |
| The word table, 338 MB, and the 20 best words | 5.3 million | 21 ms |

| For one picture | Time |
| --- | --- |
| Vision encoder, measured in simulation | 4.1 s |
| Prompt, about 300 positions in 75 passes | about 10.7 s |
| Answer, about 80 words of 154 ms | about 12.3 s |
| **Together** | **about 27 s** |

This is the 24 to 29 s estimated before ([how often](results.md#how-often-can-the-board-look)), now from the sizes of the built blocks.
**The answer is the largest part:** most of a pass goes to reading the weights, and the answer uses one pass per word.

## Where values wait

| Memory | Holds | Size |
| --- | --- | --- |
| Engine memories (exist) | INT8 inputs of four positions, or Q of the four query heads of one position | 58 block RAMs |
| Hidden memory (exists) | x of four positions | 40 kB |
| **Wide memory** | results of the matrices of four positions: up to gate and up, 2 × 9,216 values each | 295 kB, **10 UltraRAMs** |
| History memory | the last three values of the 8,192 channels of the convolution | 96 kB, 3 UltraRAMs |
| Norm weights, rates and biases | of the current layer | about 5 block RAMs |
| DRAM | weights, state, history of the convolution, K and V with their scales, x, cos and sin, image vectors | |

The wide memory of the encoder (2 UltraRAMs) becomes part of the larger one. With these 11 more UltraRAMs the shared design comes to about 44 of 64
(69%) instead of 33.

## Choices made

The first two were agreed with the user on 2026-12-22.

- **No guessing at first.** openllm-clash writes a chosen word and up to three guesses in one pass; the software throws away the wrong guesses, and
  their K and V are simply written over. The state of the linear layers cannot be taken back that way: it would have to be saved after each
  position, four times the traffic of the state. So the answer goes one word per pass. Guessing helps most with repeated text, which a
  description has little of.
- **A wide memory of 10 UltraRAMs,** so that gate and up wait side by side for SiLU(gate) x up. The alternative, gate and up in parts, is harder:
  the conversion to INT8 needs all blocks of one position's vector in a row.
- **The steps follow each other,** as in the encoder. Overlapping the state unit with the engine would save about 4 ms per pass.

## How the memory is laid out

Beats of 64 bytes. [`python/language_memory.py`](../python/language_memory.py) writes the same layout for the test of the hardware.

- **Weights of a layer,** one block after the other: one beat with the exponents of its matrices; the two norms of 2,560 values (160 beats each,
  S12.20); then its small constants; then its matrices, row after row, each row its scales first.
  - **A linear layer, 966,669 beats:** the norm of the heads of 128 (8 beats), the weights of the convolution (8,192 channels × 4, 16 bits,
    the oldest first; 1,024 beats), the biases of the gates (32 × S16.16) and the rates (mantissa | exponent << 17, 32 bits each); then
    qkv, z, a, b (a and b with two 4-bit terms, 43 beats a row), out, gate, up, down.
  - **A normal attention layer, 917,857 beats:** q_norm and k_norm (16 beats each); then q (with its gate), k, v, o, gate, up, down.
- **x:** 160 beats per position. **cos and sin:** 4 beats per position, as in the encoder.
- **K and V:** for each normal layer and K and V head, 4 beats per position; their **scales** apart, 16 bits each, 32 to a beat.
- **State:** for each linear layer and each of its 32 tables, 516 beats: 128 rows of 128 values in 16 bits (4 beats a row), then the exponent
  and the length of each row (16 bits: exponent in the low byte, length in the high byte). An empty row has exponent 47.
- **History of the convolution:** for each linear layer, the values of the three positions before, 3 × 512 beats, the oldest first.

## What the sequencer has to do that the encoder's does not

- Two kinds of layer, in the order of the model (three linear, one normal, eight times).
- Passes of 1 to 4 positions, and the position of each in the text, for K and V and for the causal limit of attention.
- The state of each layer and the history of the convolution in from DRAM and out again.
- The word table and the 20 best words at the end of a pass, only when a next word is wanted.
