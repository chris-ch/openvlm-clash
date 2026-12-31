# Setting up the KR260 board

How to get from the box to a description of a picture. **None of this has run on a real board yet**; expect small corrections.
The steps follow openllm-clash's guide for the same board (`doc/board-setup.md` there).
To test with a ready-made package instead, without Vivado or a GPU, see the [tester's guide](board-testers.md); `make
board-download` makes that package.

## What you need

- The KR260 with its power supply (12 V, 3 A)
- A microSD card of 32 GB or more
- An Ethernet cable, and the USB cable for the text console

## 1. On the PC, before the board arrives

```shell
make bitstream             # the chip for the board, about 2 h 30 min (needs Vivado)
make bitstream-memory-test # the memory test for the board (needs Vivado)
make board-memory          # the memory image of the model, 2.5 GB (needs the GPU)
make chip35-language-memory ARGS="--scene 0 --picture --layers 4 --positions 264 --encoder-layers 1"  # the check's case (GPU)
make board-check           # that case on the simulated board, about 50 minutes with ARGS=--random: "the same as Python's"
make board-expected        # Python's image vectors and words for the street picture, which the report compares (GPU)
make hardware-netlist-simulator  # the chip as Vivado synthesised it, in Verilator, about 20 minutes (needs Vivado)
make netlist-case          # a small case through both stages (needs the GPU)
make check-netlist         # that case on the synthesised chip, about 5 hours: it has to say "the same as Python's"
make board-package         # collects everything in temp/kr260/openvlm (3.7 GB)
make board-report-test     # ./openvlm report of that folder without a board, with stand-ins, correct and with four faults
```

`make board-package` turns both bitstreams into the files Linux loads, and writes the overlay that sets the chip's clock (166.665
MHz, as Vivado measured it) and the width of the memory ports. Python's packages come along for the board, which needs no
internet for this project.

## 2. Start Ubuntu

1. Write the image "Ubuntu Server 24.04 LTS" for Kria K26 from [Ubuntu's AMD page](https://ubuntu.com/download/amd) to the SD
   card, for example with the Raspberry Pi Imager. The server image, not the desktop: Linux will have only 1.4 GB (step 4).
2. Put the card in the board and connect the cables, the power supply last: the board has no power switch.
3. Log in as `ubuntu` with the password `ubuntu`, and choose a new one.

If it does not start, the board may need newer boot firmware: see AMD's
[Kria page](https://xilinx-wiki.atlassian.net/wiki/x/AQDSYQ) and its
[guide for the first start](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/boot.html).

## 3. Copy everything to the board

On the PC, with the name or address of the board:

```shell
make board-copy BOARD=ubuntu@192.168.1.50
```

## 4. Prepare the board, once

On the board:

```shell
cd openvlm
./openvlm setup
sudo reboot
```

This installs the chip for Linux's `xmutil` and adds the kernel option `mem=1408M`: Linux then uses only the memory below
0x5800_0000, and the rest of both windows of 2 GB is the chip's ([board.md](board.md#two-windows-of-memory)). After the restart,
`cat /proc/cmdline` shows `mem=1408M`.

If openllm-clash was set up on the same board before, run its `./openllm undo` first: its `mem=2047M` leaves the chip too
little, and `./openvlm setup` stops if it finds it.

## 5. Use it, in this order the first time

| Command | What it does | What to expect |
| --- | --- | --- |
| `./openvlm memory-test` | Fills both windows of the chip's memory and reads them back, checks that the chip and the software find the beats around the border in the same place, and measures the speed | "0 wrong beats; the border agrees"; the speed of long reads and of short bursts. It overwrites the model in memory: the next description loads it again |
| `./openvlm check` | The case of `make board-check` through the real chip: the encoder's first layer, then language layers 0 to 3 on 264 positions, compared with Python bit for bit | "memory and words are the same as Python's"; about 2.6 s of chip time (estimate) |
| `./openvlm describe data/images/street-1.jpg` | The street picture to its description | The same 58 words as on the simulated board; about 38.5 s of chip time, more if the memory is slower than simulated |
| `./openvlm describe PICTURE --json` | Any JPEG; one line of JSON with the description and the chip's time | |
| `./openvlm describe PICTURE --question "..."` | Another question about the picture | |
| `./openvlm report` | The memory test, the check and the street picture compared with Python's image vectors and words, with the board's details, into `report.txt`; `sync` after each part | A summary at the end: memory, encoder, language layers and words, each "same as Python's", "differs" or "not run". Send `report.txt` back: it has no name, address or serial number |

The first description loads the 2.5 GB model from the SD card, which takes a while (perhaps a minute; not measured). The model then
stays in the chip's memory until the board is switched off: the next descriptions see that it is there and skip the loading.
`./openvlm check` overwrites it, so the next description loads it again.

**To measure what decides the speed** (step 9 of the [plan](plan.md)): the time per picture is printed after each description:
the chip's time from its cycle counter, and the time on the board. `./openvlm memory-test` measures the memory's speed through
the chip's own memory ports, for long reads and for short bursts.

## If something goes wrong

| Message | Meaning |
| --- | --- |
| `Linux uses the memory from ...` | The limit is not active. Restart the board. If it stays, `cat /proc/cmdline` must show `mem=1408M` |
| `the chip is not loaded` | Run `./openvlm setup` first. `sudo xmutil listapps` shows the installed chips, `sudo dmesg` what Linux did |
| `not the expected hardware` | Another chip is loaded, or its clock does not run |
| `the hardware does not finish` | The chip waits for something, probably for the memory |
| `status ...: read_error` or `write_error` | A memory port answered with an error: probably an address outside the memory |
| The board does not start after `setup` | Ubuntu may reserve memory of its own above 1,408 MB. Write the SD card again (step 2), and keep what the USB console showed |

To give Linux all its memory back and remove the chip, run `./openvlm undo` and restart. By hand: remove ` mem=1408M` from
`/etc/default/flash-kernel`, then run `sudo flash-kernel` and restart.
