# One design for both stages

How the vision encoder and the language decoder of Qwen3.5-4B share one FPGA. **A design on paper**, from the blocks that are built and measured
([results](results.md#do-the-image-encoder-and-the-language-part-fit-on-the-kr260-together)) and from the integer arithmetic of both stages
([encoder.md](encoder.md), [language.md](language.md)). Sizes marked "estimate" are not measured.

> **Built, 2026-12-24:** both sequencers drive one set of blocks (`OpenVLM.Chip`). A picture goes to its first words bit-exact in Verilator,
> and Vivado places and routes the whole design at 200 MHz with 67% of the LUTs, see [results](results.md#both-halves-on-one-set-of-blocks).
> With the memory ports of the board it builds as a bitstream at 166.7 MHz, 76% of the LUTs (2026-12-30), see [board.md](board.md).
> The text below is the design as it was planned; the measured figures are in the results.

## The idea

For each picture, the encoder works first (about 4 s, simulated), then the language decoder reads the image vectors and the question, and writes
the answer (about 20 to 25 s, estimate). They never work at the same time. So the calculating blocks exist once, and two sequencers take turns
driving them: a register says which one has them.

```text
                 ┌─ encoder sequencer (built) ──┐
ARM processor ─> │                              │ ─> multiplexers ─> matrix engine, attention, conversion to INT8, vector unit
 (registers)     └─ language sequencer (built) ─┘                   state unit, convolution, gates          (language only)
                                                                    20 best words                            (language only)
                                     both read and write DRAM through the memory ports (copied from openllm-clash)
```

## Block by block

| Block | Built? | The encoder uses it for | The language decoder uses it for | What has to change |
| --- | --- | --- | --- | --- |
| Matrix engine | yes, here | all matrices, Q times K | all matrices, the word table at the end, Q times K | nothing: rows of 2,560 inputs (2 + 20 beats) and 9,216 (5 + 72) were planned; the bias beat holds 0; weights in groups of 32 as in `chip35.py` |
| Attention | yes, here | heads of 64, all patches | heads of 256, causal | nothing: a round of four queries of one position gets K and V only up to that position. Tested 2026-12-22 |
| Conversion to INT8 | yes, here | blocks of 64, 128, 256 | the same, and heads of 128 for the state unit | the **sum of the squares** of each head of 128, for \|q\| and \|k\|: built 2026-12-22 |
| Vector unit | yes, here | LayerNorm, GELU, rotation, addition | RMSNorm, SiLU, sigmoid, softplus, rotation, addition, products | one **table for four functions** (GELU, SiLU, sigmoid, softplus); a **product** of two vectors; the small constant of a norm for the values with 24 fraction bits behind the state unit: built 2026-12-22 |
| State unit | yes, here, alone | | linear attention | connect it: it takes q, k, v from the conversion and its factors from the gates |
| Short convolution | yes, here | | q, k, v of linear attention | built 2026-12-22: 4 channels per cycle, 1,196 LUTs and 32 DSPs; the three values before come from the sequencer |
| Gates | yes, here | | beta, decay and the factors a, b, n of the state unit | built 2026-12-22: one head per cycle, 1,709 LUTs and 12 DSPs; sigmoid and softplus come from the vector unit |
| 20 best words | yes, copied from openllm-clash | | the next word | none: copied (`OpenVLM.Candidates`); connected in the language sequencer 2026-12-23 |
| Memory ports, registers | yes: the ports and register bus copied from openllm-clash, the registers here | | | the ports place each burst in one of the two windows of memory, see [board.md](board.md) |

## Decisions in this design

- **The calculating blocks are those built here,** not those of openllm-clash: they already take a scale for every 128 inputs, which is now the
  standard of the language decoder. From openllm-clash come, copied since 2026-12-29, its norms and rotation inside our vector unit, the 20 best words, the memory ports and the registers.
- **Two sequencers, not one.** The encoder's is built and bit-exact. The language decoder gets its own, in the same style: steps fixed in hardware.
  Multiplexers in front of the shared blocks pick the one that is working: about 2,000 LUTs (estimate).
- **Attention in rounds of the four query heads of one K and V head, for one position.** Then the four queries of a round share one last position,
  and the sequencer sends K and V only up to it: the attention unit needs no change. For four positions per pass, K and V of a head are read four times; with the few hundred
  words of a picture and its question, that is about 2.5 ms per pass (estimate), against about 140 ms for the weights.
- **Norms of sizes the vector unit does not divide by** (1,024 and 2,560) are told 2,048, and the factor goes into their weights, multiplied
  by √(1,024 / 2,048) and √(2,560 / 2,048): the division stays a shift, and no hardware is needed for it.
  Measured on the 50 scenes on 2026-12-22, with SiLU in steps of 1/32: see results.md.
- **The state, the last three values of the convolution, and K and V stay in DRAM** between passes: 25 MB of state for 24 layers, 2.4 MB for the
  convolution, about 16 MB for K and V of a thousand positions. Each pass reads and writes the state of every layer once: about 3 ms (estimate).

## Memory of the board

| | Size (estimate) |
| --- | --- |
| Language decoder: weights in 4 bits with their scales, the word table included | about 2.1 GB |
| Vision encoder: weights in 4 bits | about 0.2 GB |
| State, convolution, K and V, image vectors, buffers | about 0.05 GB |
| **Together** | **about 2.4 GB** |

openllm-clash gives the chip the upper 2 GB of the 4 GB and leaves the lower half to Linux. **That is not enough here.** Built since
2026-12-25: Linux keeps to 1,408 MB, the weights go into the upper window and the rest into the lower one from 0x5800_0000, see
[board.md](board.md#two-windows-of-memory). Not tried on the board.

## Order of the work

1. Vector unit: the table of four functions, the product, the constant of the norms; bit-exact against `language.py`. Done 2026-12-22.
2. Attention: nothing, K and V go only up to the position of the round. Conversion: the sums of the squares. Done 2026-12-22.
3. The two new blocks: short convolution and gates. Done 2026-12-22.
4. The language sequencer: one layer of each kind, then the whole language decoder, bit-exact against `language.py`, in Clash and in Verilator.
   Done (2026-12-24): bit-exact in Verilator on one whole scene, 152 ms per word.
5. Both sequencers on the shared blocks: a picture and its description in Verilator; then the size with Vivado. Done 2026-12-24.
6. The memory ports and registers of openllm-clash: done 2026-12-25, a bitstream at 166.7 MHz. openllm-clash runs on its board
   since 2026-12-29; ours waits for a KR260.
