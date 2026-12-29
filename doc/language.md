# The language decoder

Integer arithmetic for the language decoder of Qwen3.5-4B, as the planned hardware should calculate it. The same rules in Python:
[`python/language.py`](../python/language.py), run with `make chip35-language`. How well it works is in the
[results](results.md#the-language-part-in-integers).

The calculating blocks are built and bit-exact against `language.py`: the [state unit](state-unit.md), the short convolution and the
gates (`haskell/src/OpenVLM/Language/`), and the blocks of the vision encoder ([encoder.md](encoder.md)), which were made for both stages from
the start. The sequencer that drives them through a layer is built: both kinds of layer, and the word table with the 20 best words, are bit-exact on real weights in Clash simulation, and the whole
language decoder is bit-exact in Verilator on one scene (10.3 s for the prompt, 152 ms per word, in cycles at 250 MHz).

## What it calculates

32 layers of 2,560 values. Three of every four layers have linear attention, with a state of fixed size instead of a cache; every fourth has
normal attention.

```text
x = row of the word table, or an image vector from the encoder
32 times:
    linear attention (three of four layers):
        qkv, z, a, b = matrices(RMSNorm(x))
        q, k, v = SiLU(short convolution(qkv))         32 tables of 128 x 128
        beta = sigmoid(b),  decay = exp(-rate * softplus(a + bias))
        x = x + out(RMSNorm(state unit(q, k, v, beta, decay)) * SiLU(z))
    normal attention (every fourth layer):
        q and its gate, k, v = matrices(RMSNorm(x))    16 heads of 256 for Q, 4 for K and V
        q, k = rotated(RMSNorm(q)), rotated(RMSNorm(k))  only the first 64 of 256 values
        x = x + o(attention(q, k, v) * sigmoid(gate))
    x = x + down(SiLU(gate(RMSNorm(x))) * up(RMSNorm(x)))
word = the table of words times RMSNorm(x)
```

## Number formats

| Value | Format |
| --- | --- |
| Weights | 4 bits, an 8-bit scale for every 32, one power of two for each matrix |
| The small matrices a and b (32 rows each) | each weight the sum of two 4-bit ones, as the patch embedding of the encoder |
| Weights of the short convolution | S4.12, 16 bits; four for each of 8,192 channels |
| Vectors between the steps | S16.16 |
| Input of a matrix | INT8, a 16-bit mantissa for every 128 values, one exponent for the whole vector |
| Q, K, V of normal attention | INT8, one scale for each head of 256 |
| Q, K, V into the state unit | INT8, one scale for each head of 128 |
| Results of the state unit | S16.24: 8 more fraction bits, see below |
| Weight of a norm | S12.20 |
| SiLU, sigmoid, softplus | 16 fraction bits |
| beta | U1.16 |
| decay | U1.17, as the state unit takes it |
| Cosine and sine | S2.14 |

## Taken from openllm-clash and the encoder

Rounding, the conversion to INT8, RMSNorm with its reciprocal square root, the rotation and the exponential are the rules of openllm-clash.
A scale for every 128 matrix inputs and attention with heads of 256 are those of the encoder; the scores of a head of 256 are divided by 16, a shift.
Attention is causal here: a word looks only at itself and the words before.

## New rules

**Norms of 2,560 values.** The vector unit divides only by powers of two, so it is told 2,048: it divides the sum of the squares by 2,048 instead of 2,560.
The weights of the norm are multiplied by √(2,560 / 2,048) beforehand, as in the encoder. Its small constant is the one of 2,048 values. Qwen3.5 stores most weights of norms as w - 1; the 1 is added
beforehand.

**SiLU, sigmoid and softplus** come from tables from -16 to 16, with straight lines in between, in the same memory of the vector unit
as GELU: steps of 1/32 for SiLU (1,024 steps), 1/16 for sigmoid and softplus (512 steps). Beyond 16, SiLU and softplus give x and
sigmoid gives 1; below -16 all give 0. SiLU needs the finer steps: with 1/16 the 50 scenes lose 0.0102, just over the limit, with
1/32 they lose 0.0020 (see results.md).

**The gate of normal attention:** the result of attention times sigmoid(gate), shifted back to S16.16.

**The short convolution.** Each of the 8,192 channels of q, k, v adds up its value and the three before, each times a weight of its own,
then SiLU. The three values before belong to the state of the layer: 8,192 × 3 values to keep for each layer between words. The block
takes them with the value; the sequencer keeps them.

**The gates of linear attention.** beta = sigmoid(b). The decay is exp(-rate × softplus(a + bias)): the bias is added in S16.16, softplus
from its table, the rate is a constant of each head with a 16-bit mantissa (17 bits if rounding goes up; the exponents of the real model
are 9 to 22), and the exponential is the one of the softmax, which gives 17 fraction bits as the state unit wants them. The sigmoid, the
bias and softplus are steps of the vector unit; the gates block takes beta and softplus(a + bias), the speed.

**The factors of the state unit** ([state-unit.md](state-unit.md)): a = scale of V × beta / |k|, b = decay × beta / |k|², n = 1 / (|q| √128).
|k| and |q| come from the sum of the squares of the INT8 values, from the conversion, by the table of the reciprocal square root of the
norms; the gates block has its own copy of that table. Products of
mantissas are rounded back to 17 bits after each multiplication.

**8 more fraction bits behind the state unit.** Its results are small: on average a few thousandths. In S16.16 that leaves only a few
significant bits, and the norm right behind scales them up again. So the factor n is made 2^8 times larger, which costs nothing, and the
norm takes values with 24 fraction bits. Its small constant under the root is made 2^16 times larger to match: the difference comes in
as one more group of four values (c, 0, 0, 0) at the end of the sum of the squares, with c = √(difference · 2^10), so nothing changes in
the vector unit.

**The gated norm:** RMSNorm of each head of 128, times SiLU(z).

## Left to software

The cosine and sine for each position: 32 angles of the first 64 values of a head. Angle j follows the time if j % 3 is 0, the row of the
picture if 1, the column if 2; for words all three are the same number. The order of the words and image vectors.
