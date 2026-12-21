# The image encoder

Integer arithmetic for the image encoder of Qwen3.5-4B, as the planned hardware should calculate it. The same rules in Python:
[`python/encoder.py`](../python/encoder.py). How well it works is in the
[results](results.md#the-image-encoder-in-integers).

**Built so far:** the vector unit, in [`haskell/src/OpenVLM/Encoder`](../haskell/src/OpenVLM/Encoder). See [below](#the-vector-unit).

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

The vector unit of openllm-clash has no size for 1,024 values. It is told 2,048, so it divides the sum of the squares by twice too much, and the result is √2 too large. The weights of the norm are
divided by √2 beforehand. The small constant that avoids a division by zero is then twice as large, 0.000002, which does not matter: the smallest mean square seen is 0.02. The language part can use
the same trick for its 2,560 values.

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
values - mean  ->  vector unit of openllm-clash (LayerNorm, rotation, addition)  ->  + bias  ->  results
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
