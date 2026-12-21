# Working on this project

Goal: an image goes in, a short structured answer (JSON) comes out, on an AMD Kria KR260 and without a cloud.
Read [doc/plan.md](doc/plan.md) for the next step and [doc/results.md](doc/results.md) for what is already known.

## Ground rules

- **Log** every analysis, measurement and decision in `doc/results.md`, with its date, as part of the work itself.
- **Say what is measured and what is estimated.** Nothing has run on a real board yet, here or in openllm-clash.
- **Everything through `make`** from the repository root. No commands to remember, no changing directories.
- **Commit and push only when asked.** At the end of a step, report simply and ask.
- Explain simply. The user writes in English or French; answer in the same language. Documents are in English.
- No names of private contacts or customers in this repository: it may become public.

## Languages

- Python (with uv) for models, quantisation, evaluation and the software on the ARM processor
- Haskell/Clash for hardware, C++ (Verilator) for simulation
- Haskell: names are nouns ("sequencer", "counter"), no compiler warnings, extensions in the cabal file and not in pragmas

## The sister project

`../Qwen3-1.7B.clash` (GitHub: chris-ch/openllm-clash) holds the chip, the quantisation (`python/gptq.py`,
`python/integer.py`) and the board software. Read it freely, but do not change it from here without asking. Do not copy its
Haskell code: once vision needs hardware, use it as a library.

- Guessing of repeated text stays in its software. Never propose guessing in hardware.
- **The GPU is shared.** `make thinking-integer` runs there overnight and needs 5.4 of the 8 GB. Check `nvidia-smi` first.
  Never stop a program you did not start.

## Images

- Only images with a free licence. Record source, author and licence in `images/list.jsonl`; the files go to `data/`.
- Avoid recognisable people. No face recognition, and no identifying of individuals.
