# Testing OpenVLM Clash on your board

Thank you for trying this. The package contains a chip design that describes a picture in words, with the vision and language
model Qwen3.5-4B, and everything it needs. You do not have to build anything.

**It has not run on a real board yet.** It has run only on a simulated board, bit for bit the same as our Python model. On your
board it may work, or fail. Both help: even the memory test alone is worth sending.

## What you need

- An AMD Kria **KR260**. Everything was prepared for it. The KV260 has the same K26 module, so it may work there too, but
  nobody has checked it.
- A **spare** microSD card of 32 GB or more, with
  [Ubuntu Server 24.04 for Kria K26](https://ubuntu.com/download/amd). Please do not use a system that you need.
- 8 GB of free space on the card, and about an hour. The board needs no internet for the test.

## What it does to your board

- It installs two chip designs in `/lib/firmware/xilinx`: the chip, and a memory test.
- It limits Linux to 1.4 GB of memory, with the kernel option `mem=1408M`. The rest is for the chip and the model.
- Its programs run as root, because they use the chip's registers and memory directly. An error there can freeze the board;
  switching it off and on again resets the chip.
- It writes nothing to the boot flash and sends nothing anywhere.

`./openvlm undo`, then a restart, takes back the first two. If OpenLLM Clash is set up on the same board, run its
`./openllm undo` and restart first: its memory limit leaves this chip too little.

## Steps

Download all the files of the [release](https://github.com/chris-ch/openvlm-clash/releases/tag/v0.1.1): the parts of the package
and its `.sha256` file. Copy them to the board, then on the board:

```shell
sha256sum -c openvlm-kria-*.sha256     # must say OK for each part
cat openvlm-kria-*.part? | tar xz      # the parts, in order
cd openvlm
./openvlm setup
sudo reboot
```

You may delete the downloaded files once the folder is unpacked. After the restart:

```shell
cd openvlm
./openvlm report
```

This runs, in this order:

| Part | What it does | What we hope for |
| --- | --- | --- |
| Memory test | Fills and reads back the chip's memory, about 2.6 GB, and measures its speed | 0 wrong beats, "the border agrees" |
| Check | One case through the chip: the encoder's first layer, then language layers 0 to 3 (both kinds of attention) on 264 positions, compared with the Python model bit for bit | "the same as Python's" |
| Description | The street picture in `data/images` to its description, loading the 2.5 GB model first. Its image vectors (all 24 layers of the encoder) and its words are compared with the Python model's | 58 words, "the same as Python's", about 38.5 s of chip time |

If the memory test finds a wrong beat, the rest does not run. If the image vectors differ, the language layers go on with the
Python model's, so that they are judged on their own. Everything is written to the SD card after each part, in case the board
freezes. The report ends with a summary, one line per part:

```text
--- summary
memory:          same as Python's
encoder:         same as Python's
language layers: same as Python's
words:           same as Python's
--- everything is the same as Python's
```

Each line says "same as Python's", "differs" or "not run".

If all is well, try your own pictures: `./openvlm describe PICTURE.jpg`, or `--json` for one line of JSON, or
`--question "..."` for another question. Please use pictures without recognisable people.

## What to send back

Please open an [issue](https://github.com/chris-ch/openvlm-clash/issues) with the content of `report.txt`, whether it worked
or not. It contains the board type, the Linux version and the results, but no names, addresses or serial numbers. Have a look
before you send it.

If the board froze, tell us which line was the last on the screen. If a chip did not load, the end of `sudo dmesg` helps.
The [board guide](https://github.com/chris-ch/openvlm-clash/blob/main/doc/board-setup.md#if-something-goes-wrong) explains
the error messages.
