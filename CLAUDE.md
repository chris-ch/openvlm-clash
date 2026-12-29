# Working on this project

Goal: an image goes in, a short structured answer (JSON) comes out, on an AMD Kria KR260 and without a cloud.
Read [doc/plan.md](doc/plan.md) for the next step and [doc/results.md](doc/results.md) for what is already known.

## Ground rules

- **Log** every analysis, measurement and decision in `doc/results.md`, with its date, as part of the work itself.
- **Say what is measured and what is estimated.** Nothing of this project has run on a real board yet.
- **Everything through `make`** from the repository root. No commands to remember, no changing directories.
- **Commit and push only when asked.** At the end of a step, report simply and ask.
- Explain simply. The user writes in English or French; answer in the same language. Documents are in English.
- No names of private contacts or customers in this repository: it may become public.

## Languages

- Python (with uv) for models, quantisation, evaluation and the software on the ARM processor
- Haskell/Clash for hardware, C++ (Verilator) for simulation
- Haskell: names are nouns ("sequencer", "counter"), no compiler warnings, extensions in the cabal file and not in pragmas

## The sister project

`../Qwen3-1.7B.clash` (GitHub: chris-ch/openllm-clash) is where the chip's first blocks, the quantisation and the board software
came from. **This project is independent of it** (decided by the user, 2026-12-29): what it needed is copied here, under
`OpenVLM` names and with its source commit noted, and nothing here may need that folder, its container image or its Docker
volumes. Read it freely for ideas and fixes, but never change it from here, not even its branch.

- **Wide products:** never write a `mul` too wide for one DSP slice (27 × 18 bits) with registers after it; use `wideProduct`
  or `sliceProduct` (`OpenVLM.Arithmetic`). Vivado 2025.2 can build those wrongly without any warning, see
  [results](doc/results.md).

- Guessing of repeated text stays in its software. Never propose guessing in hardware.
- **The GPU is shared.** `make thinking-integer` runs there overnight and needs 5.4 of the 8 GB. Check `nvidia-smi` first.
  Never stop a program you did not start.

## Images

- Only images with a free licence. Record source, author and licence in `images/list.jsonl`; the files go to `data/`.
- Avoid recognisable people. No face recognition, and no identifying of individuals.
