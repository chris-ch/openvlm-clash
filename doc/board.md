# The chip for the board

How the processor of the KR260 drives the chip, built 2026-12-24 in `OpenVLM.Board`. **Not run on a board yet.**

```text
processor --AXI-Lite--> registers --settings, starts--> chip (both stages) --bursts, writes--> memory ports --4 x AXI 128 bits--> DRAM
    ^                                                                                                                      |
    '------------------------------------------ interrupt: finished --------------------------------------------------------'
```

- **The chip connects to the memory ports directly.** They place each burst in the window of memory that holds it (below), and
  cut it where a page of 4 KiB or the upper window ends.
- **Copied from openllm-clash** (commit 425b9d6, see [results](results.md#independent-of-openllm-clash)): the memory ports
  (`OpenVLM.Board.MemoryPorts`: a burst is cut into pieces of 16 beats, which go to the four ports in turn; all writes go through
  port 0), the register bus (`OpenVLM.Board.RegisterBus`), the AXI types (`OpenVLM.Board.Axi`), and the block design with the
  processor (`tools/board.tcl`, run by `make bitstream`).
- **Here:** the registers (`OpenVLM.Board.Registers`), their addresses (`OpenVLM.Board.RegisterMap`), and the design that joins
  them to the chip (`OpenVLM.Board`). The memory ports take the chip's memory types (`OpenVLM.Memory`) directly.

## Registers

At physical address 0xA000_0000, as in openllm-clash. Every access is 32 bits. Addresses below are in bytes.

| Address | Register | Meaning |
| --- | --- | --- |
| 0x000 | Identification | "OVLM" (0x4F564C4D) |
| 0x004 | Version | 2 (since the two windows of memory); raised whenever existing software would no longer work |
| 0x008 | Control | write bit 0 to start the encoder, bit 1 to start the language decoder (bit 0 wins if both are set). Ignored while a stage works |
| 0x00C | Status | bit 0 busy, 1 finished (write 1 to clear it), 2 read error, 3 write error, 4 the encoder works, 5 the language decoder works |
| 0x010 | Image | start of the chip's area in the lower window, divided by 4,096 |
| 0x014 | Cycles | since the last start, while the stage works |
| 0x018 | Beats | taken from memory since the last start |
| 0x01C | Progress | bits 0 to 4: the encoder's layer; 8 to 16: its group of four patches; 24 to 29: the language decoder's layer |
| 0x020 | Window | the first beat that is in the lower window: the beats before it are in the upper window |
| 0x024 | Upper | start of the chip's area in the upper window, divided by 4,096 |
| 0x040 | Setting of the encoder | 16 registers, one for each field of `Vision.Start`, in order: patches, layers, then the 12 addresses |
| 0x080 | Setting of the language decoder | 16 registers, one for each field of `Language.Start`, in order: first position, positions, first layer, layers, context, the 10 addresses, rows of the word table |
| 0x100 | The 20 best words | as in openllm-clash: for position p of the pass and word i, at 0x100 + 256 p + 8 i: its row, with bit 31 set if there is one; then its value (S16.8) |

## Two windows of memory

The KR260's 4 GB of memory are two windows of 2 GB, at 0 and at 0x8_0000_0000, which are not next to each other. The language
decoder's weights alone are 1.955 GB, the rest about 0.59 GB, so the chip's memory cannot be in one window. The settings count beats
of 64 bytes as before, from 0 to the end of the memory image; the board places them:

| Beats | Where | Physical address |
| --- | --- | --- |
| below Window: the weights of the language layers, which come first in the image | upper window | Upper × 4,096 + 64 × beat |
| from Window on: x, angles, K/V, states, history, the word table, the encoder | lower window | Image × 4,096 + 64 × (beat − Window) |

`host/chip.py` (`Places`) writes the same mapping: Upper 0x8_0000_0000 (the whole upper window), Image 0x5800_0000 (the last 640 MB
of the lower window), Window the end of the weights. **Linux has to stay below 0x5800_0000.**

**On the board, once:** `./openvlm setup` ([board-setup.md](board-setup.md); `board/setup.sh`, as root) adds the kernel option `mem=1408M` to
`/etc/default/flash-kernel` and runs `flash-kernel`; then restart. Linux fills the memory from the lowest address up, so it keeps
the first 1,408 MB (0x5800_0000) and leaves everything above, in both windows, to the chip. Check with `cat /proc/cmdline`; and
`sudo grep "System RAM" /proc/iomem` shows nothing above 0x57ff_ffff. `./openvlm undo` takes the option away. The same way as
openllm-clash's `mem=2047M`, with a lower limit: if that option is there already, the script stops and says so.

`Board` in `host/chip.py` checks `/proc/iomem` before it touches the memory, and stops if Linux uses any of the chip's memory.
Not tried on a board: Ubuntu for the Kria boards may reserve memory of its own above 1,408 MB, which `dmesg` would show.

A setting keeps what was written until it is written again, and can be read back. The interrupt is the finished bit: it rises
once the stage that was started is idle again, and falls at the next start or when software clears it.

**For one picture** (estimate of the order, from the simulations): write both settings, start the encoder, wait for finished;
start the language decoder for each pass of up to four positions, read the 20 best words after the last pass of the prompt and after
each word of the answer, and choose the next word in software.

## The memory test

A design of its own, `OpenVLM.Board.MemoryTest` (design `memory_test`), with the same connections as the chip, so it is built
(`make bitstream-memory-test`), packaged and loaded (`./openvlm memory-test`) in the same way. It reads and writes through the
chip's memory ports, with the same two windows. The idea and the pattern come from openllm-clash's memory test (commit e1b01d4);
the jobs are ours. **Not run on a board yet.**

A job fills beats with a pattern of the seed and the beat's address, or reads them back in bursts of a given length and distance,
counts the beats that are not the pattern and adds up all their words. `host/memory_test.py` then:

1. fills each window and reads it back, with three seeds; the upper window is reached as a lower window with Window 0, because
   the memory ports write only to the lower window;
2. reads the beats around the border with the windows set as for the model, and compares their sum with the same memory read by
   the software through `/dev/mem`: both must find each beat in the same place;
3. measures the speed: one long read, as the weights, and bursts of 16, 4 and 1 beats, as K, V, scales and states.

Registers, where the chip has the same one at the same address with the same bits:

| Address | Register | Meaning |
| --- | --- | --- |
| 0x000 | Identification | "OVMT" (0x4F564D54) |
| 0x004 | Version | 1 |
| 0x008 | Control | write bit 0 to start a job |
| 0x00C | Status | bit 0 busy, 1 finished (write 1 to clear it), 2 read error, 3 write error |
| 0x010, 0x020, 0x024 | Image, Window, Upper | as for the chip |
| 0x014, 0x018 | Cycles, Beats | of the last job |
| 0x040 | Operation | 0 fill, 1 check |
| 0x044, 0x048 | First, Count | the first beat and the number of beats |
| 0x04C, 0x050 | Length, Stride | beats in each burst of a check (1 to 64), and from the start of one burst to the next |
| 0x054 | Seed | of the pattern |
| 0x058 | Delay | cycles of the last job until its first beat |
| 0x05C | Wrong | beats of the last check that were not the pattern |
| 0x060 | Sum | of all words of 32 bits read by the last check, modulo 2^32 |
| 0x070 | Waiting | four registers: for each port, the cycles in which it had data to deliver and delivered none |

## Checked

- `make hardware-test`: the registers alone on the bus, with a stand-in for the chip: identification, a setting read back, a start of
  each stage with its setting, the busy and finished bits, a start ignored while a stage works, one of the 20 best words.
- `make hardware-test`: the memory ports with four AXI ports that pause at random: bursts anywhere arrive in order and never cross a
  page of 4 KiB; a burst that crosses the end of the upper window goes on at the start of the lower one; writes go to the lower
  window.
- `make board-check`: the whole design in Verilator (`make hardware-board-simulator`) with four AXI ports to a memory 100 cycles
  late, driven only through the registers by `host/check.py`: the small picture case gives the same memory and words as Python.
- `make describe-board`: the software of `host/` from a JPEG to a description, on the simulated board, with all layers.
- `make hardware-test`: the memory test's jobs on the model of DRAM, with and without pauses; `make memory-test`: the memory
  test on the simulated board.
- `make check-netlist`: the netlist that Vivado synthesised for the bitstream, in Verilator, after each mode of its cells was compared
  with Xilinx's own models (`make hardware-netlist-simulator`): both stages on a small case (`make netlist-case`), against Python. It
  is the netlist after synthesis, not after place and route. See [results](results.md#the-netlist-of-the-released-chip).
- `make board-check ARGS="--random --seed N"`: the whole design with a memory that pauses and answers late at random, on the case
  of `make check-netlist` with four seeds and on a longer one through both stages (264 positions): the same as Python's, only
  the cycles differ. See [results](results.md#the-board-with-a-memory-that-pauses-at-random).
- `make board-report-test`: `./openvlm report` of the package without a board, with stand-ins for `sudo`, `xmutil` and the board
  that answer with Python's results, once correct and once each with a wrong memory beat, image vector, language layer and word:
  its summary names the part that differs, and only that one. The chip itself is not in this test. See
  [results](results.md#a-report-that-names-what-differs).
- Not checked yet: anything on a real board.

## Built

`make bitstream` (asking for 167 MHz) writes `temp/board/openvlm.bit` and `openvlm.xsa` (about 2 h 30 min). Measured by Vivado,
2026-12-30, with the copied blocks, the wide products split for Vivado 2025.2 and the memory ports placing the two windows
(register version 2):

| | |
| --- | --- |
| Clock | 166.665 MHz, slack +0.018 ns, hold +0.008 ns, no path fails |
| LUTs | 88,818 (76%) |
| Registers | 111,283 (48%) |
| Block RAM, UltraRAM, DSPs | 134.5 (93%), 44 (69%), 819 (66%) |
| DSP slices that may have lost a register | 0 (the check of `board.tcl`, which stops the build otherwise) |
| Power | 4.6 W, Vivado's estimate without real activity |

- **Not 200 MHz:** with the memory ports, the design did not route at 200 MHz with any of five strategies: too many wires
  for the device ([results](results.md#the-chip-for-the-board)).
- **Only some clocks exist:** the processor's clock source, about 1,000 MHz, divided by a whole number: 200, 166.67, 142.86 MHz.
  Asking for 165 gives 142.86, so ask for 167.
- **38.5 s for one description** of 58 words, measured on the simulated board (`make describe-board`). Before that I wrote 22.5 s:
  that was the picture up to its first words, without the rest of the answer (about 0.27 s per word).
