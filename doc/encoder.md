# The vision encoder

Integer arithmetic for the vision encoder of Qwen3.5-4B, as the hardware calculates it. The same rules in Python:
[`python/encoder.py`](../python/encoder.py). How well it works is in the
[results](results.md#the-image-encoder-in-integers).

The order in which the blocks work is in [encoder-order.md](encoder-order.md), built and bit-exact for a whole picture.

**Built so far:** the [vector unit](#the-vector-unit) in [`haskell/src/OpenVLM/Vision`](../haskell/src/OpenVLM/Vision), the [matrix engine](#the-matrix-engine) in
[`haskell/src/OpenVLM/Engine.hs`](../haskell/src/OpenVLM/Engine.hs), the [attention](#the-attention) in [`haskell/src/OpenVLM/Attention`](../haskell/src/OpenVLM/Attention), and the
[conversion to INT8](#the-conversion-to-int8) in [`haskell/src/OpenVLM/Converter.hs`](../haskell/src/OpenVLM/Converter.hs).

## What it calculates

A picture of 512 × 512 is cut into 1,024 patches of 16 × 16. Four neighbouring patches become one image vector, so 256 vectors of 2,560 values come out.

```text
x = patch embedding + position
24 times:
    x = x + proj(attention(qkv(LayerNorm(x))))      Q and K are rotated first
    x = x + fc2(GELU(fc1(LayerNorm(x))))
four patches side by side: fc2(GELU(fc1(LayerNorm(x))))
```

Every matrix has a bias. Every patch looks at every patch, also at later ones.

## Number formats

| Value | Format |
| --- | --- |
| Weights | 4 bits, an 8-bit scale for every 32, one power of two for each matrix |
| Vectors between the steps, and all biases | S16.16. The largest value seen is 5,145, the limit is 32,768 |
| Input of a matrix | INT8. Every 128 values have a 16-bit mantissa of their own; one exponent for the whole vector |
| Q, K, V | INT8, one scale for each head of 64 values; the mantissa has 16 bits for Q, 11 for K and V |
| Weight of a LayerNorm, divided by √2 | S12.20 |
| Cosine and sine | S2.14 |

## Taken from openllm-clash

Rounding, the conversion to INT8, the reciprocal square root, the rotation and the exponential of the softmax are the rules of its
[numerics](https://github.com/chris-ch/openllm-clash/blob/main/doc/qwen3-numerics.md), unchanged. Attention also, except that no patch is hidden and that heads have 64 values. So
the scores are divided by 8, which is a shift.

## New rules

**LayerNorm.** Subtract the mean, then do the same as RMSNorm, then add the bias. The mean is a sum of 1,024 values shifted right by 10. It can be added up while the vector before is
written, so it needs no pass of its own.

**Sizes of norms.** The vector unit divides the sum of the squares only by the sizes 128, 256 and 2,048, so the division stays a
shift; a norm of another size is told 2,048, and the factor goes into its weights, which costs nothing in hardware.
The encoder's norms of 1,024 values are told 2,048: the sum is divided by twice too much, the result is √2 too large, so the weights are
divided by √2 beforehand. The small constant that avoids a division by zero is then twice as large, 0.000002, which does not matter:
the smallest mean square seen is 0.02. The language decoder does the same for its 2,560 values.

**GELU.** A table of 512 steps from -8 to 8 with straight lines in between, 16 fraction bits. Above 8 the result is x, below -8 it is 0. The same table serves the last network after the 24
layers, although the model has a slightly different GELU there; the difference is below 0.0005.

**A scale for every 128 inputs.** Each block of 128 is converted to INT8 like a vector of its own. Then its mantissa is shifted so that all blocks share the smallest exponent. The engine
multiplies the sum of each block by its mantissa before adding the blocks: one more multiplication for each beat of 128 weights.

**Patch embedding.** A still picture fills both frames that the model expects with the same patch, so the weights of both frames are added beforehand. That halves the inputs to 768. Colour values enter exactly: c
from 0 to 255 stands for (c - 127.5) / 127.5, goes in as c - 128, and the missing half is part of the bias.

Its weights need more than 4 bits. Instead of a second kind of matrix, each weight is **the sum of two 4-bit ones**: the second holds what the first leaves over, with scales of its own. The
inputs then come twice. So the engine needs no 8-bit weights at all.

## Left to software

Once for each size of picture: the learned positions, stretched to its grid (S16.16), and the cosine and sine for each row and column. For each picture: resizing it, and the order of the patches.

## The vector unit

It takes four values per cycle, any operation in any cycle, and gives the results 23 cycles later in the same order.

```text
values - mean  ->  norms, rotation, addition (from openllm-clash)               ->  + bias  ->  results
               ->  GELU table                                                    ->                  |
                                                                    mean of the vector  <-  sums of an addition
```

| Operation | Groups of four for a vector of 1,024 |
| --- | --- |
| LayerNorm, first pass: sum of the squares | 256, then about 30 cycles until the root is there |
| LayerNorm, second pass | 256 |
| Addition; gives the mean as well, 4 cycles after the last result | 256 |
| GELU | 256 for every 1,024 values |
| Rotation of Q or K | 256 |

Other work can go in between the groups of a LayerNorm.

## The matrix engine

It multiplies the rows of a matrix, as they arrive from memory, by the vectors of four positions. One beat of 512 bits per cycle. It is made for both the vision encoder and the language decoder.

**A row in memory:** beats of 64 scales, one for every 32 weights; the bias as a 32-bit number right behind the last scale; then 128 weights per beat. The bias needs no memory on the chip this way. It costs an
extra beat only where the scales fill their beats completely.

| Inputs | Where | Beats per row |
| --- | --- | --- |
| 1,024 | encoder | 1 + 8 |
| 1,536 | patch embedding, two 4-bit terms | 1 + 12 |
| 4,096 | encoder, second matrix of the feed-forward network | 3 + 32 |
| 2,560 | language decoder | 2 + 20 |
| 9,216 | language decoder, feed-forward network | 5 + 72 |

**Order of the calculation:**

```text
128 weights x 4 vectors  ->  4 groups of 32, times their scales  ->  sum of the beat
    ->  x mantissa of the block  ->  added up in 48 bits  ->  shifted right  ->  + bias  ->  clipped to S16.16
```

The first line is done by the multipliers that came from openllm-clash (`OpenVLM.Engine.Lane`). In its own engine the mantissa comes at the end of a row; here it comes after every beat, which allows a different one for every 128
inputs. If all mantissas are equal, the result is the same as before, bit for bit. So the language decoder can keep one scale per vector.

**Q times K** uses the same multipliers: 64 elements of K per beat, for four queries. Then there is no mantissa and no bias, and the plain sum comes out.

**48 bits are enough** for any row of up to 4,096 inputs. For 9,216 inputs the worst imaginable row would exceed them by 11%, but the largest one in Qwen3.5-4B reaches 6.4% of the range, whatever the inputs are.

Results come 21 cycles after the last beat of a row (16 for Q times K). Rows can follow each other without a pause.

## The attention

It computes four queries of one head at once. The matrix engine multiplies Q by K; this unit does the rest. First all K vectors of the head arrive, then all V vectors, 64 values per cycle.

```text
Q x K from the engine  ->  x scales of Q and K, / 8  ->  score memory, and the largest score of each query
largest - score  ->  exponential  ->  x scale of V  ->  x V, added up  ->  / sum of the exponentials  ->  S16.16
```

| | Heads of 64 (encoder) | Heads of 256 (language decoder) |
| --- | --- | --- |
| Divisor of the scores | 8 | 16 |
| Cycles for one K or V vector | 1 | 4 |

- **Positions:** a multiple of four, 8,192 at most.
- **Time for four queries:** one pass over K, 28 cycles, one pass over V. For 1,024 patches that is 2,076 cycles. The next head can start while the results of the last one are still being divided.
- **Four sums per multiplier.** 64 multipliers per query serve 256 values, so each takes turns between four sums, one for each quarter of the vector. Heads of 64 use the same four as partial sums, added together at
  the end.
- **The same scale rules as openllm-clash,** with one difference: the scale of Q keeps all of its 16 bits, because dividing by 8 or 16 is only a shift.

## The conversion to INT8

It takes four values per cycle, always. The scale of a block depends on its largest value, so the values wait until the block is complete and two divisions are done. Meanwhile the next blocks arrive.

```text
values  ->  waiting memory, 128 groups of four        ->  x 1 / mantissa, shifted  ->  INT8
        ->  largest magnitude  ->  mantissa  ->  1 / mantissa  ->
                                  mantissa  ->  shifted to the smallest exponent of the vector  ->  scales
```

- **Blocks** of 64 to 256 values, in any mix: 64 for a head of Q, K or V in the encoder, 128 for the input of a matrix, 256 for a head of the language decoder.
- **The first values** come out about 65 cycles after the last one of their block went in.
- **Two dividers take turns** for each of the two divisions, because one takes 20 cycles and a block of 64 values arrives in 16.
- **Scales:** all blocks of a vector share the smallest exponent, so their mantissas come out once the vector is complete. A head of Q, K or V counts as a vector of one block.
