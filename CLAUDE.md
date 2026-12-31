# Working on this project

Goal: an image goes in, a short structured answer (JSON) comes out, on an AMD Kria KR260 and without a cloud.
Read [doc/plan.md](doc/plan.md) for the next step and [doc/results.md](doc/results.md) for what is already known.

## Ground rules

- **Log** every analysis, measurement and decision in `doc/results.md`, with its date, as part of the work itself.
- **Say what is measured and what is estimated.** Nothing of this project has run on a real board yet.
- **Everything through `make`** from the repository root. No commands to remember, no changing directories.
- **Commit and push only when asked.** At the end of a step, report simply and ask.
- Explain simply. The user writes in English or French; answer in the same language. Documents are in English.
- **This repository is public.** No names of private contacts or customers, and nothing private about anyone's computer.
  What concerns only one computer goes in `CLAUDE.local.md`, which git ignores.

## Languages

- Python (with uv) for models, quantisation, evaluation and the software on the ARM processor
- Haskell/Clash for hardware, C++ (Verilator) for simulation
- Haskell: names are nouns ("sequencer", "counter"), no compiler warnings, extensions in the cabal file and not in pragmas

## Hardware

- **Code copied from [openllm-clash](https://github.com/chris-ch/openllm-clash)** (the sister project, where the chip's first
  blocks, the quantisation and the board software came from) goes under `OpenVLM` names, with its source commit noted. This
  project must build and run without it.
- **Wide products:** never write a `mul` too wide for one DSP slice (27 × 18 bits) with registers after it; use `wideProduct`
  or `sliceProduct` (`OpenVLM.Arithmetic`). Vivado 2025.2 can build those wrongly without any warning, see
  [results](doc/results.md).
- Guessing of repeated text stays in its software. Never propose guessing in hardware.

## Images

- Only images with a free licence. Record source, author and licence in `images/list.jsonl`; the files go to `data/`.
- Avoid recognisable people. No face recognition, and no identifying of individuals.
