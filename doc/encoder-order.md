# The order of work in the vision encoder

Built in [`Vision/Layers.hs`](../haskell/src/OpenVLM/Vision/Layers.hs) and bit-exact in simulation for a whole picture, 1,024 patches and 24 layers, from the colours to the image vectors, see
[results](results.md#a-whole-picture-simulated-with-verilator). Simulated: 1,018,914,723 cycles, **4.08 s at 250 MHz**. It says which block works when, where values wait between the blocks, and how long a picture takes. The blocks are described in
[encoder.md](encoder.md). The pattern is that of openllm-clash: a sequencer: a short list of steps, fixed in the hardware, run by a counter, with loops over patches, heads and layers. The
ARM processor only starts the encoder and is told when it is done.

Times are **calculated from the cycles of the built blocks**, at 250 MHz and 16 GB/s of memory. A whole picture simulated with Verilator needs 3% more than the table below, mostly for
the memory's delay at the start of each step. Nothing of this has run on a board.

## What decides the order

1. **The engine takes four patches at a time.** So the 1,024 patches go through in 256 groups of four.
2. **Attention needs K and V of all 1,024 patches**, before any patch can go on. So a layer has two halves: first Q, K and V for all groups, then the rest for each group.
3. **The memory is the bottleneck.** Weights are read again for every group, and K and V for every group and head. All 16 GB/s are used by one or the other; the blocks can keep up.
4. **Values of all patches do not fit on the chip.** The hidden state of 1,024 patches takes 4 MB; the FPGA has about 3 MB of memory in all. It stays in DRAM, as do Q, K and V.

## One layer

```text
Half A, for each group of 4 patches:
    read x from DRAM -> LayerNorm -> engine: QKV matrix -> wide memory
    wide memory -> rotation (Q, K) -> INT8 -> Q, K, V to DRAM
Half B, for each group of 4 patches:
    read x from DRAM -> hidden memory; Q of the group -> engine memories
    for each of 16 heads: K from DRAM -> engine: Q times K -> attention unit <- V from DRAM
    attention results -> wide memory -> INT8 -> engine memories
    engine: output matrix -> wide memory -> + x -> hidden memory
    hidden memory -> LayerNorm -> INT8 -> engine: fc1 -> wide memory
    wide memory -> GELU -> INT8 -> engine: fc2 -> wide memory -> + x -> DRAM
```

| Step, for one group of 4 patches | Block | Cycles | Memory read |
| --- | --- | --- | --- |
| Read x | | 256 | 16 kB |
| LayerNorm, two passes, to INT8 | vector unit, converter | 2,048 | |
| QKV matrix | engine | 27,648 | 1.7 MB of weights |
| Rotate Q and K, to INT8; V to INT8 | vector unit, converter | 3,072 | |
| **Half A** | | **33,024** | |
| Read x and Q | | 256 + 64 | 20 kB |
| Attention, 16 heads | engine, attention unit | 33,216 | 2 MB of K and V |
| Attention results to INT8 | converter | 1,024 | |
| Output matrix, then + x | engine, vector unit | 9,216 + 1,024 | 0.6 MB |
| LayerNorm, to INT8 | vector unit, converter | 2,048 | |
| fc1 | engine | 36,864 | 2.3 MB |
| GELU, to INT8 | vector unit, converter | 4,096 | |
| fc2, then + x | engine, vector unit | 35,840 + 1,024 | 2.3 MB |
| **Half B** | | **124,672** | |
| **One group, one layer** | | **157,696** | |

**24 layers of 256 groups: 3.88 s.** The patches at the start and the four-patch network at the end add 0.08 s. **About 4 s per picture**, a few percent more for the
memory's delay at the start of each step. The estimate was 4 to 6 s.

| Of these 4 s | Time |
| --- | --- |
| Matrices | 2.7 s |
| Attention | 0.8 s |
| Vector unit and converter, while the engine waits | 0.4 s |

## Where values wait

| Memory | Holds | Size |
| --- | --- | --- |
| Engine memories (exist) | INT8 inputs of four patches, or Q of four patches | 58 block RAMs |
| Wide memory | results of a matrix, for four patches: up to 4 × 4,096 values in S16.16 | 64 kB, 2 UltraRAMs |
| Hidden memory | x of four patches, for the LayerNorm and the two additions | 16 kB, 4 block RAMs |
| Norm weights and biases | of the current half layer | 8 kB, 2 block RAMs |
| Scales of K and V | of the current head, read before its vectors | 1 block RAM |
| DRAM | x of all patches (4 MB), Q, K and V (3 MB), positions, cos and sin, weights | |

The language decoder needs a wide memory and a hidden memory as well; openllm-clash has both. They can be the same ones.

**Why the wide memory between the engine and the vector unit:** the engine gives one row at a time, that is one value for each of the four patches. The vector unit and the converter want
the values of one patch together, because a LayerNorm, a mean and a scale for every 128 values belong to one patch. The wide memory turns rows into patches.

## Sequencer

The steps, in the manner of openllm-clash. A step says which block works, where its values come from and where they go; it is done when its last value has landed.

```text
read patch colours -> engine memories            (as INT8, with a fixed scale)
patch matrix -> wide memory
wide memory + learned positions (read into the hidden memory) -> DRAM
                                                 each group
each layer:
    load norm 1
    read x -> hidden memory; LayerNorm -> INT8 -> engine memories
    QKV matrix -> wide memory
    rotation -> INT8 -> Q, K to DRAM; V -> INT8 -> DRAM
                                                 each group
    load norm 2
    read x -> hidden memory; read Q -> engine memories
    attention -> wide memory                     each head
    wide memory -> INT8 -> engine memories
    output matrix -> wide memory; + x -> hidden memory
    LayerNorm -> INT8 -> engine memories
    fc1 -> wide memory; GELU -> INT8 -> engine memories
    fc2 -> wide memory; + x -> DRAM
                                                 each group
last network: LayerNorm of each patch, four patches side by side -> fc1 -> GELU -> fc2 -> image vectors to DRAM
```

## Choices made, and the alternatives

- **K and V from DRAM for every group,** 2 MB each time. Keeping K and V of a layer on the chip would take 2 MB, almost all of its memory. Keeping those of one head (128 kB, 4 UltraRAMs) would save
  memory traffic but no time, because the engine computes Q times K and cannot multiply weights meanwhile.
- **Steps follow each other,** as in openllm-clash. The vector unit and the converter could work on the next group while the engine multiplies; that would save up to 0.4 s, at the price of a
  second wide memory and a harder sequencer. Left for later.
- **The residual addition goes through the wide memory,** not straight from the engine. Straight would save 0.1 s, but the mean that the next LayerNorm needs belongs to one patch, and the engine
  mixes four.

## How the memory is laid out, as built

Beats of 64 bytes. [`python/encoder_memory.py`](../python/encoder_memory.py) writes the same layout for the test.

- **Weights of a layer, 109,825 beats:** the four matrix exponents; weights and biases of both LayerNorms (64 beats each); then the QKV, output, fc1 and fc2 matrices, row after row, each row
  its scales and bias first.
- **x:** 65 beats per patch, the last one holding the patch's mean. **cos and sin:** 4 beats per patch.
- **Q:** 17 beats per patch, one per head and one with the 16 scales. **K and V:** head after head, one beat per patch, so that a head is one burst. Their **scales** are apart, 32 to a beat.
- **Weights of the start and the end, 246,401 beats:** the three matrix exponents (patch, fc1, fc2 of the merger); weights and biases of the merger's LayerNorm; the patch matrix (13 beats a row);
  fc1 and fc2 of the merger (35 beats a row).
- **Colours:** 12 beats per patch, 768 bytes from 0 to 255. **Learned positions:** 64 beats per patch, prepared by the software for the size of the picture. **Image vectors:** 160 beats each.
- **Q enters the engine** from DRAM in halves of 64 values; for Q times K the engine reads the half of the current head.

## Size on the FPGA, measured

- **The sequencer:** 3,000 to 5,000 LUTs were estimated. Vivado first measured about 18,000 and 161 MHz; after the changes in
  [results](results.md#the-sequencer-made-smaller-and-faster-250-mhz), about 7,400 and 253 MHz. The whole encoder takes 43,028 LUTs, 37% of the FPGA.
