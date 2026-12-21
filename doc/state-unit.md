# The state unit

Hardware for the linear attention of Qwen3.5: it reads and updates the state, one table of 128 rows and 128 columns at a time. Code in
[`haskell/src/OpenVLM/State`](../haskell/src/OpenVLM/State); the same arithmetic in Python in [`python/state.py`](../python/state.py). The tests compare both bit
for bit. Size and speed are in the [results](results.md#the-state-unit-built-and-measured).

## What it calculates

For every token, with K and Q normalised to length 1:

```text
state  = state * decay
change = (V - K * state) * beta
state  = state + K x change          (every element of K times every element of the change)
result = Q * state / sqrt(128)
```

## Number formats

| Value | Format |
| --- | --- |
| State | 16 bits; each row of 128 values shares a power of two: m / 2^e, e from -40 to 47 |
| Largest value of a row | Only its length in bits, so m is between -2^length and 2^length - 1 |
| Q, K, V | INT8. Their scales go into the factors below |
| Decay | 18 bits, 17 of them fraction |
| Factors a, b, n | Mantissa of 17 bits and an exponent: mantissa / 2^exponent |
| Change | 18 bits with one exponent for all 128 values |
| Results | S16.16 |

The software or another unit prepares three factors for each token and table. With INT8 vectors k and q and the scale s of V:

- a = s · beta / |k|
- b = decay · beta / |k|²
- n = 1 / (|q| · sqrt(128))

Then change / |k| = v · a - (k * state) · b, and the state gets k x (change / |k|). So the normalised vectors are never needed.

## The trick that keeps it small

**No lane shifts anything.** Rows have different exponents, so their values must be aligned before they are added. A shifter in each of 32 lanes would be
large. Instead, the one factor that all lanes share in a cycle is shifted: the element of K or Q, or the decay. It has 8 to 18 bits, and the multiplier
takes 27.

**The new exponent of a row is known before its values.** It comes from an upper bound: largest old value times decay, plus the element of K times the largest
change. So the lanes always cut out the same bits, and no value has to wait for the largest one. This costs one or two of the 16 bits.

## Order of work

A sweep reads and writes the whole table in 512 cycles, 32 values per cycle. It makes the update for one token and, with the new values, adds up Q times
state for this token and K times state for the next one. So four tokens take five sweeps.

| Step | Cycles |
| --- | --- |
| Prepare the rows: new exponents and factors. At the same time: the results of the sweep before | 160 |
| Sweep | 512, and 32 until the last sums are there |
| Change by the next token | 107 |
| **Four tokens** | **4,055** |

The 32 lanes are eight equal tiles of four lanes, each with its own memory. Signals pass from tile to tile with a register in between.

There are two memory banks of 8 tables each. While the unit works in one bank, tables of the other bank can be loaded and unloaded.
