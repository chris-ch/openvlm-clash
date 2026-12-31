# Run everything from the repository root; `make` alone lists the targets.

PYTHON := uv run --project python python
FETCH  := uv run --project python hf download

# Nothing is fetched while a model runs, not even ready-made GPU kernels.
OFFLINE := HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 TRITON_DEFAULT_FP_FUSION=1

# A fixed version, so that results can be repeated. The models tried before Qwen3.5-4B, and their targets, were removed on
# 2026-12-30; they can be repeated at commit 4ce9b8b.
REVISION_QWEN35_4B := 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a

# The container with GHC and Clash, built by `make image`; tools/container.sh uses the same name.
HASKELL_IMAGE := openvlm-haskell:local

# For `make describe`; override on the command line, e.g. make describe IMAGE=~/photo.jpg QUESTION="Is the gate open?"
IMAGE    := data/images/street-1.jpg
QUESTION :=

# For `make hardware-size`: clocks to try, at the same time.
MHZ := 300 250
# One clock for the targets that take one: MHZ when given on the command line, else the default given here.
clock = $(if $(filter file,$(origin MHZ)),$(1),$(MHZ))

# An active Python environment would only cause warnings.
unexport VIRTUAL_ENV

.DEFAULT_GOAL := help
.PHONY: help setup image describe scenes chip35-together board-expected board-report-test board-package board-download board-copy \
        chip35-model chip35-language chip35-language-memory chip35-scenes chip35-state chip35-inputs chip35-encoder chip35-encoder-scenes chip35-encoder-integers hardware-test hardware-test-language hardware-simulator hardware-simulate hardware-picture hardware-chip-simulator hardware-chip-picture hardware-board-simulator host-test board-check board-memory describe-board netlist-case hardware-netlist-simulator check-netlist hardware-size hardware-paths bitstream bitstream-again hardware-parts hardware-vectors

help: ## List the targets
	@awk -F ':.*## ' '/^[a-z0-9-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' Makefile

setup: ## Install the Python packages and download Qwen3.5-4B (9 GB)
	uv sync --project python
	$(FETCH) Qwen/Qwen3.5-4B --revision $(REVISION_QWEN35_4B) --local-dir data/qwen3.5-4b

image: ## Build the container with GHC and Clash, for every hardware target (once; an hour or more, downloads a few GB)
	docker build \
		--build-arg PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
		--build-arg USER_UID=$$(id -u) --build-arg USER_GID=$$(id -g) \
		--tag $(HASKELL_IMAGE) .devcontainer

describe: ## One picture to its description by Qwen3.5-4B in the chip's integers, word after word as on the board (IMAGE=, QUESTION= for another question, ARGS=--json; needs the GPU, after chip35-model and chip35-encoder)
	$(OFFLINE) $(PYTHON) python/describe.py "$(IMAGE)" $(if $(QUESTION),--question "$(QUESTION)") $(ARGS)

scenes: ## Describe the 50 general scenes and answer their questions with the unchanged Qwen3.5-4B (weights in 8 bits; ARGS=--check|--batch)
	$(OFFLINE) $(PYTHON) python/scenes.py --model data/qwen3.5-4b $(ARGS)

CHIP35 := data/qwen3.5-4b-chip/weights.safetensors

chip35-model: ## Round Qwen3.5-4B to 4-bit weights for new hardware
	$(OFFLINE) $(PYTHON) python/chip35.py --model data/qwen3.5-4b --output $(CHIP35) --examples
	$(OFFLINE) $(PYTHON) python/chip35.py --model data/qwen3.5-4b --output $(CHIP35)

chip35-state: ## How many bits does the state of Qwen3.5-4B need? (after chip35-scenes; ARGS="16 unit")
	$(OFFLINE) $(PYTHON) python/chip35.py --model data/qwen3.5-4b --output $(CHIP35) --state $(ARGS)

chip35-inputs: ## Matrix inputs of Qwen3.5-4B with a scale per vector or for every 128 values, on the 50 scenes (after chip35-scenes)
	$(OFFLINE) $(PYTHON) python/chip35.py --model data/qwen3.5-4b --output $(CHIP35) --inputs

chip35-language: ## The language decoder of Qwen3.5-4B in the integers of the planned hardware, on the 50 scenes (after chip35-model; ARGS="--scenes 2" for a quick check)
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $(OFFLINE) $(PYTHON) python/language.py --model data/qwen3.5-4b --weights $(CHIP35) $(ARGS)

chip35-language-memory: ## The memory of a small language decoder before and after two passes, for the hardware test (after chip35-model; needs the GPU; ARGS=--only-mlp for the MLPs alone, ARGS="--scene 0" for a whole scene)
	$(OFFLINE) $(PYTHON) python/language_memory.py $(ARGS)

chip35-scenes: ## Describe the 50 general scenes with Qwen3.5-4B in small numbers (ARGS=--check|--batch)
	$(OFFLINE) $(PYTHON) python/scenes.py --model data/qwen3.5-4b --chip35 $(CHIP35) $(ARGS)

ENCODER35 := data/qwen3.5-4b-chip/encoder.safetensors

chip35-encoder: ## Round the vision encoder of Qwen3.5-4B to 4-bit weights and compare it with 8 bits (after chip35-scenes)
	$(OFFLINE) $(PYTHON) python/encoder35.py --model data/qwen3.5-4b --output $(ENCODER35)
	$(OFFLINE) $(PYTHON) python/encoder35.py --model data/qwen3.5-4b --output $(ENCODER35) --compare $(CHIP35)

chip35-encoder-scenes: ## Describe the 50 general scenes with that encoder (ARGS=--check|--batch)
	$(OFFLINE) $(PYTHON) python/scenes.py --model data/qwen3.5-4b --chip35 $(CHIP35) --encoder4 $(ENCODER35) $(ARGS)

chip35-encoder-integers: ## Check the encoder in the integers of the planned hardware (after chip35-encoder; ARGS=--steps for the single steps)
	$(OFFLINE) $(PYTHON) python/encoder.py --model data/qwen3.5-4b --encoder $(ENCODER35) --weights $(CHIP35) $(ARGS)

chip35-together: ## Both stages in integers on the 50 scenes: the distance, then a description of each, word after word as on the board (after chip35-language; ARGS="--scenes 1" for a quick check, ARGS=--no-distance)
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $(OFFLINE) $(PYTHON) python/descriptions.py --model data/qwen3.5-4b --weights $(CHIP35) --encoder $(ENCODER35) $(ARGS)

hardware-vectors: ## Write the test vectors for the hardware, from the integers in python/state.py, python/encoder.py and python/language.py
	$(PYTHON) python/state_vectors.py
	$(PYTHON) python/encoder_vectors.py
	$(PYTHON) python/language_vectors.py

hardware-test: ## Test the hardware against those vectors (Haskell/Clash, in the container of make image); without the slow layers
	tools/container.sh cabal test openvlm-test --test-show-details=direct --test-option=--skip --test-option=Layers $(ARGS)

MATCH ?= Layers of the language decoder
hardware-test-language: ## The language decoder on real weights, two passes each (an hour or more; needs make chip35-language-memory with no ARGS, ARGS=--normal, ARGS=--linear); MATCH="normal" for one case
	tools/container.sh cabal test openvlm-test --test-show-details=direct --test-option=--match --test-option="$(MATCH)" $(ARGS)

hardware-test-layers: ## The whole encoder on real weights, two runs at once (about 30 minutes; needs make chip35-encoder-integers ARGS=--steps)
	tools/container.sh cabal build openvlm-test
	tools/container.sh sh -c '"$$(cabal list-bin openvlm-test)" --match "start and end"' & one=$$!; \
	tools/container.sh sh -c '"$$(cabal list-bin openvlm-test)" --match "whole encoder"' & two=$$!; \
	wait $$one; first=$$?; wait $$two && [ $$first -eq 0 ]

hardware-simulator: ## Compile the whole encoder with Verilator, from the Verilog of Clash (about a minute)
	tools/container.sh ./synth.sh encoder_simulation
	tools/simulator.sh encoder build

hardware-simulate: ## The two cases of hardware-test-layers on the Verilog, with Verilator (seconds; after hardware-simulator)
	tools/simulator.sh encoder run encoder-ends
	tools/simulator.sh encoder run encoder-whole pausing

hardware-picture: ## A whole picture, 1,024 patches and 24 layers, with Verilator (about 45 minutes; after hardware-simulator)
	$(OFFLINE) $(PYTHON) python/encoder.py --model data/qwen3.5-4b --encoder $(ENCODER35) --weights $(CHIP35) --picture
	tools/simulator.sh encoder run encoder-picture $(ARGS)

hardware-language-simulator: ## Compile the whole language decoder with Verilator, from the Verilog of Clash
	tools/container.sh ./synth.sh language_simulation
	tools/simulator.sh language build

hardware-language-simulate: ## The cases of hardware-test-language on the Verilog, with Verilator (a minute; after hardware-language-simulator)
	tools/simulator.sh language run language-memory-normal pausing
	tools/simulator.sh language run language-memory-linear pausing
	tools/simulator.sh language run language-memory pausing

hardware-language-scene: ## All 32 layers and the word table on scene 0 with Verilator: the prompt and 4 words (hours; after hardware-language-simulator and make chip35-language-memory ARGS="--scene 0")
	tools/simulator.sh language run language-memory-scene $(ARGS)

hardware-chip-simulator: ## Compile both stages on one set of blocks with Verilator, from the Verilog of Clash
	tools/container.sh ./synth.sh chip_simulation
	tools/simulator.sh chip build

hardware-chip-picture: ## A picture to its words on both stages with Verilator (after hardware-chip-simulator and make chip35-language-memory ARGS="--scene 0 --picture"; NAME= for a smaller case)
	tools/simulator.sh chip run $(or $(NAME),language-memory-picture) $(ARGS)

hardware-board-simulator: ## Compile the whole board (chip, memory ports, registers) with Verilator, for the software in host/
	tools/container.sh ./synth.sh board
	tools/simulator.sh board build

HOST := uv run --project host

board-memory: ## The memory of the board before the first picture, for host/: the weights of both stages, to data/board/ (2.5 GB; needs the GPU)
	$(OFFLINE) $(PYTHON) python/board_memory.py $(ARGS)

describe-board: ## A picture to its description by the software of host/, on the simulated board (after board-memory and hardware-board-simulator; IMAGE=, ARGS=--json; many hours)
	$(HOST) python host/describe.py $(IMAGE) $(ARGS)

board-expected: ## Python's image vectors and words for the street picture, which ./openvlm report compares with the board's, to data/board/street-1 (needs the GPU, after chip35-model and chip35-encoder)
	$(OFFLINE) $(PYTHON) python/describe.py data/images/street-1.jpg --expected data/board/street-1 --json

board-report-test: ## ./openvlm report of the package without a board: stand-ins for sudo, xmutil and the board, with Python's results and with one fault at a time (PACKAGE=temp/kr260/openvlm)
	$(HOST) python host/tests/fake/report.py $(or $(PACKAGE),temp/kr260/openvlm)

board-package: ## Collect the chip, the memory test, the software, the memory image and a check for the board in temp/kr260/openvlm (after bitstream, bitstream-memory-test and board-memory; needs Vivado's bootgen and dtc; about 3.5 GB)
	tools/package-board.sh temp/kr260/openvlm

board-download: board-package ## The same as one file for testers, with the licences and their guide, in temp/download (in parts if over 2 GB, for a GitHub release)
	tools/package-download.sh temp/kr260/openvlm temp/download

board-copy: ## Copy that folder to the board (BOARD=ubuntu@kria)
	rsync -a --partial --info=progress2 temp/kr260/openvlm $(BOARD):

host-test: ## Tests of the software on the ARM processor (host/), without hardware
	$(HOST) --group dev pytest -q host/tests

hardware-memory-test-simulator: ## Compile the memory test of the board (OpenVLM.Board.MemoryTest) with Verilator, for host/memory_test.py
	tools/container.sh ./synth.sh memory_test
	tools/simulator.sh memory_test build

memory-test: ## The memory test on the simulated board: fill, check, the border of the windows, the speed (after hardware-memory-test-simulator; ARGS=--random)
	$(HOST) python host/memory_test.py $(ARGS)

board-check: ## One case through the whole simulated board, as the software drives it (after hardware-board-simulator; NAME=language-memory-picture-4-264-1 by default, the case of the package; ARGS=--random)
	$(HOST) python host/check.py data/results/$(or $(NAME),language-memory-picture-4-264-1) $(ARGS)

NETLIST_CASE := language-memory-picture-4-8-1

netlist-case: ## The case of check-netlist: the whole encoder with its first layer, then language layers 0 to 3 (3 linear, 1 normal) on the first 8 positions of scene 0, 4 of them image vectors, and the word table (after chip35-model and chip35-encoder; needs the GPU)
	$(OFFLINE) $(PYTHON) python/language_memory.py --scene 0 --picture --layers 4 --positions 8 --encoder-layers 1

hardware-netlist-simulator: ## The board as Vivado synthesised it in the last `make bitstream` (its checkpoint in temp/board), with Verilator, after comparing each mode of its cells with Xilinx's models (needs Vivado; about 20 minutes, 12 GB)
	tools/simulator.sh netlist build

check-netlist: ## One case through the netlist of the chip, as make board-check (after netlist-case and hardware-netlist-simulator; NAME= for another case; about 5 hours)
	$(HOST) python host/check.py --netlist data/results/$(or $(NAME),$(NETLIST_CASE)) $(ARGS)

UNIT := state_unit

hardware-size: ## Size and speed of one block on the KR260, needs Vivado (UNIT=state_unit|vector_unit|matrix_engine|attention|converter|convolution|gates|encoder|language|chip MHZ="300 250")
	tools/container.sh ./synth.sh $(UNIT)
	tools/synth-unit.sh $(UNIT) $(MHZ)

hardware-paths: ## Size of one block, and all its paths that are too slow, grouped by signal (UNIT as for hardware-size, MHZ=250; one or two hours for the chip)
	tools/container.sh ./synth.sh $(UNIT)
	mkdir -p temp/reports/$(UNIT)-$(call clock,250)-paths
	cd temp/reports/$(UNIT)-$(call clock,250)-paths && vivado -mode batch -nojournal -log vivado.log -source ../../../tools/synth-paths.tcl \
	  -tclargs "$$(realpath "$$(dirname "$$(find ../../verilog/$(UNIT) -name $(UNIT).v | head -1)")")" $(UNIT) "$$PWD" $(call clock,250) > /dev/null
	grep -E '^(RESULT|PATHS)' temp/reports/$(UNIT)-$(call clock,250)-paths/vivado.log | head -60

bitstream: ## The whole design for the KR260 with the processor, to temp/board/openvlm.bit, by tools/board.tcl (needs Vivado and the KR260 board files; about 2 h 30 min; 166.7 MHz by default, asked as MHZ=167; 200 does not route)
	$(call vivado-board,board,temp/board)

bitstream-memory-test: ## The memory test for the KR260 (OpenVLM.Board.MemoryTest), to temp/board-memory-test/openvlm.bit, as bitstream (needs Vivado)
	$(call vivado-board,memory_test,temp/board-memory-test)

# Clash, then Vivado with tools/board.tcl: the design $(1) into the folder $(2), stopped if it is too slow for its clock.
define vivado-board
	tools/container.sh ./synth.sh $(1)
	mkdir -p $(2)
	vivado -mode batch -nojournal -log $(2)/vivado.log -source tools/board.tcl \
	  -tclargs $(1) "$$(dirname "$$(find temp/verilog/$(1) -name $(1).v | head -1)")" $(2) $(call clock,167) > /dev/null || { tail -5 $(2)/vivado.log; exit 1; }
	grep '^RESULT' $(2)/vivado.log
	grep -E '\| (CLB LUTs|CLB Registers|Block RAM Tile|URAM|DSPs) ' $(2)/utilization.rpt
	! grep -qE '^RESULT complete chip: .*slack -' $(2)/vivado.log || { echo "too slow for this clock: do not use $(2)/openvlm.bit" >&2; exit 1; }
endef

bitstream-again: ## Placing and routing again for the last `make bitstream`, synthesis kept, with other Vivado strategies side by side, the best kept (STRATEGIES="Performance_ExploreWithRemap Congestion_SpreadLogic_low", or strategy:routing; hours)
	vivado -mode batch -nojournal -log temp/board/vivado.log -source tools/board-again.tcl \
	  -tclargs temp/board $(or $(STRATEGIES),Performance_ExploreWithRemap Congestion_SpreadLogic_low) > /dev/null || { tail -5 temp/board/vivado.log; exit 1; }
	grep '^RESULT' temp/board/vivado.log
	grep -E '\| (CLB LUTs|CLB Registers|Block RAM Tile|URAM|DSPs) ' temp/board/utilization.rpt
	! grep -qE '^RESULT complete chip: .*slack -' temp/board/vivado.log || { echo "too slow for this clock: do not use temp/board/openvlm.bit" >&2; exit 1; }

hardware-parts: ## Where the LUTs of one block go, by signal, after synthesis only (about 5 minutes; UNIT as for hardware-size)
	tools/container.sh ./synth.sh $(UNIT)
	mkdir -p temp/reports/$(UNIT)-parts
	cd temp/reports/$(UNIT)-parts && vivado -mode batch -nojournal -log vivado.log -source ../../../tools/synth-parts.tcl \
	  -tclargs "$$(realpath "$$(dirname "$$(find ../../verilog/$(UNIT) -name $(UNIT).v | head -1)")")" $(UNIT) "$$PWD" > /dev/null
	grep '^PARTS' temp/reports/$(UNIT)-parts/vivado.log | head -40
