# Results

A log of what we found, measured and decided. Newest entries go at the end of each section.

## Decisions

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-12-21 | One vision-language model instead of image to text to Qwen3 | The second model only knows what the description mentions. Still to be compared |
| 2026-12-21 | Start with InternVL3.5 | Its language part has the architecture that our chip already runs |
| 2026-12-21 | Test quality on the laptop before any hardware work | Cheap, and it can end the project early |
| 2026-12-21 | Separate project; the chip stays in openllm-clash | The language part is shared and should exist once |
| 2026-12-21 | Good enough means: right event 24 of 32, at most 2 missed and no urgent one missed, at most 1 invented, valid JSON 31 of 32 | Fixed before the test images were run |
| 2026-12-21 | A digger counts as a vehicle | Simpler rule than "belongs on the site" |
| 2026-12-21 | The goal is a general device that describes any kind of scene | Decided by the user. Next: how often are descriptions right, outside building sites? |
| 2026-12-21 | The chip's formats pass if at most 3 questions are lost and at most 3 more descriptions have a mistake | Agreed before the run |
| 2026-12-21 | Image vectors in 4-bit rows, no 8-bit rows (proposed) | Their rounding makes no measurable difference next to that of the weights |
| 2026-12-21 | **No general image or video analysis on an embedded device** | Decided by the user. The 2B model that fits the KR260 is not reliable enough, and larger ones need another device. This replaces the goal of a general device |
| 2026-12-21 | Stop the project here | The question is answered. A device that only detects people or fire does not need a language model |
| 2026-12-21 | Keep only Qwen3-VL-2B on the laptop | For trying out images locally, with `make describe`. The other models and the 4-bit weights can be made again with `make` |
| 2026-12-21 | **Paused, not stopped:** wait until openllm-clash runs on the real board, then build a photo describer with Qwen3-VL-2B | Decided by the user. Clear photos are described well also in the chip's formats. This replaces "stop the project" |
| 2026-12-21 | The image encoder in 8 bits passes with at least 44 questions right and at most 23 descriptions with a mistake | Fixed before the run: 3 worse than with the encoder in 16 bits. It did not pass, see [the image encoder](#the-image-encoder-in-8-bits) |
| 2026-12-21 | Image encoder: 8-bit weights, and 8-bit activations with a scale for every 128 values (proposed) | As good as 16-bit activations in our test. It misses the limit by 2 descriptions, so quality has to be checked on the pictures of the real use |
| 2026-12-21 | A 4B model is worth it if it has at least 7 fewer descriptions with a mistake than Qwen3-VL-2B, judged shuffled together, and at least 46 questions right | Fixed before the run. Smaller differences are within chance |
| 2026-12-21 | Qwen3.5-4B is the model to aim for (proposed) | 14 descriptions with a mistake against 23 and 24, in two runs. It fits the memory, but needs new hardware |
| 2026-12-21 | **Stay with Qwen3.5-4B** | Decided by the user, after a look at other architectures. Moondream 3.1 (9 billion weights, 2 billion used for each word) does not fit 4 GB; no good small model with ternary weights or diffusion was found. LFM3-VL-2B would fit, perhaps 10 s faster (estimate), but was not tested |
| 2026-12-21 | Qwen3.5-4B survives small numbers if it has at most 3 more descriptions with a mistake than the unrounded model, judged shuffled together, and at least 46 questions right | Fixed before the run |
| 2026-12-21 | The state gets the fewest bits that change the predictions by at most 0.01 (KL distance, mean of the 50 scenes), and that then pass a shuffled reading: at most 3 more descriptions with a mistake than with 16 bits, at least 46 questions right | Fixed before the run |
| 2026-12-21 | Corrected rule for the state: the fewest bits whose distance from the *unrounded model* is at most 0.01 larger than with an unrounded state; the reading stays as above | The first rule could not work: it measured 0.047 even for 16 bits. Changed after that first run, but before the new one, see [the state](#how-many-bits-does-the-state-need) |
| 2026-12-21 | State of the linear attention in 16 bits (proposed) | 12 bits pass too, but save almost no time; 8 bits fail |
| 2026-12-21 | **The image encoder goes on the FPGA, and as much as possible of the rest too** | Decided by the user, against the proposal to start with the ARM processor. It fits on paper and saves 6 to 33 s per picture (estimate); the price is a second kind of layer to design and test, see [the encoder on the FPGA](#what-would-the-image-encoder-need-on-the-fpga) |
| 2026-12-21 | The image encoder of Qwen3.5-4B gets 4-bit weights if it has at most 3 more descriptions with a mistake than with 8-bit weights, judged shuffled together, and at least 46 questions right | Agreed with the user, fixed before the run |
| 2026-12-21 | Image encoder of Qwen3.5-4B: 4-bit weights in groups of 32, 8-bit values with a scale for every 128 (proposed) | Passes the limits, saves about 2.5 s per picture, and is the weight format the engine has already. See [the test](#does-the-image-encoder-survive-4-bit-weights) |
| 2026-12-21 | The integer arithmetic of the image encoder is good enough if the distance from the unrounded model grows by at most 0.01 against the simulated 4-bit encoder (mean of the 50 scenes), and no value overflows | The same limit as for the state unit. Fixed before the run |
| 2026-12-21 | Not Qwen3-VL-4B (proposed) | 3 fewer descriptions with a mistake where 7 were required, see [the test](#two-4b-models-on-the-50-scenes) |
| 2026-12-21 | **New hardware is fine;** the vision device does not have to use the same chip design as openllm-clash | Decided by the user. Reuse is welcome, not required. A different kind of layer is a cost, not a reason to exclude a model |
| 2026-12-21 | The sampling period follows from the processing time; 2 minutes is good enough for some uses | Decided by the user, see [how often](#how-often-can-the-board-look) |
| 2026-12-22 | The language part of Qwen3.5-4B may take its matrix inputs with a scale for every 128 values, like the engine of the encoder, if the distance from the unrounded model grows by at most 0.01 against one scale per vector (mean of the 50 scenes) | The same limit as for the state and the encoder. Fixed before the run |
| 2026-12-22 | **The language part takes its matrix inputs with a scale for every 128 values** | Decided by the user after the test: the distance from the unrounded model falls from 0.1373 to 0.0945, and the encoder's engine works this way already. No new calibration needed, see [the test](#the-language-part-with-a-scale-for-every-128-values) |
| 2026-12-22 | The integer arithmetic of the language part is good enough if the distance from the unrounded model grows by at most 0.01 against the simulation of chip35.py (mean of the 50 scenes), and no value overflows | The same limit as for the encoder and the state. Fixed before the run on the 50 scenes; only 2 scenes had been tried, to find mistakes |
| 2026-12-22 | Norms of 2,560 values told 2,048; SiLU in steps of 1/32, sigmoid and softplus in steps of 1/16 (proposed) | Passes the same limit: +0.0020. Needs no change to openllm-clash, and 1.5 block RAMs more than steps of 1/16 everywhere, see [the vector unit for both halves](#the-vector-unit-for-both-halves-built-and-measured) |
| 2026-12-22 | **The answer goes one word per pass, without guessing, at first** | Agreed with the user. A wrong guess would change the state of the linear layers, which could only be taken back by saving it after every position. About 27 s per picture (estimate), see [the order of work](#the-order-of-work-in-the-language-part-designed) |
| 2026-12-22 | **A wide memory of 10 UltraRAMs** for the language part | Agreed with the user. Gate and up of four positions wait side by side; about 44 of 64 UltraRAMs in the shared design (estimate) |
| 2026-12-24 | **Vivado 2025.2 (build 1114_2157), the free Standard edition,** for every measurement on the FPGA | The free edition supports the XCK26 of the KR260. The user keeps the offline installer as a backup, so later runs can use the same version |
| 2026-12-24 | **The chip runs at 200 MHz**, not 250 MHz: a picture in less than 20 s is good enough | Decided by the user. Both halves in one design reach 201 MHz in Vivado (about 18.8 s per picture, estimate); 250 MHz would need fewer and shorter wires across a full device, see [a faster clock](#both-halves-on-one-set-of-blocks) |
| 2026-12-25 | **The board's chip runs at 166.7 MHz**, about 22.5 s per picture | Decided by the user: about 23 s is fine. With the memory ports the design did not route at 200 MHz with five strategies; using fewer wires (for example the beat from DRAM, which reaches about 20 blocks) would take a day or more, and waits for a real board, see [the chip for the board](#the-chip-for-the-board) |
| 2026-12-25 | **Reconfiguring the FPGA between the two halves: a last step, after everything planned** | Decided by the user. One bitstream for each half would give each the whole device; loading one should take well under a second (estimate). A picture might go from about 38 s to about 25 s (estimate). The hardware can only do so much; that is fine for now |
| 2026-12-25 | **Reconfiguring the FPGA: left at the estimate, decided after measuring on the board** | Decided by the user. The estimate gives 37.7 s, 32.4 s or 25.3 s instead of 38.5, depending on the work; the real memory speed of the board decides whether the faster cases gain anything. See [the estimate](#reconfiguring-the-fpga-between-the-two-halves-the-estimate) |
| 2026-12-26 | **Nothing more until the board** | Decided by the user. Four options are left, listed in the [plan](plan.md): a smaller picture, short JSON answers, the 200 MHz path, 3-bit weights. The first two need no new hardware and could bring one answer to about 15–20 s (estimate) |
| 2026-12-27 | **The two halves are called vision encoder and language decoder,** together the two stages | Decided by the user. The names are the usual ones and say what each stage does, see [new names](#new-names-for-the-two-stages) |
| 2026-12-29 | **This project becomes independent of openllm-clash,** and takes its fix for wide products in Vivado 2025.2 | Decided by the user. It replaces the rule to use the sister project's Haskell code as a library without copying it: what is needed is copied from its commit 425b9d6 (branch split-multipliers, not main, which has the bug), under OpenVLM names. See [independence](#independent-of-openllm-clash) |
| 2026-12-29 | **openllm-clash runs on the real board,** so the pause of 2026-12-21 ends | Its corrected chip gives the same candidates as its Python model on a KR260, and its memory delivers 15.47 GB/s (measured there, not here). See [what it tells us](#openllm-clash-on-a-real-board-what-it-tells-us) |
| 2026-12-30 | **The documents reviewed:** `doc/start-prompt.md` dropped, the others brought up to date; the plan's old sections for Qwen3-VL and InternVL, with their open questions, made a short history | Asked by the user. The start prompt was the first request for step 1, done since 2026-12-21; git keeps it. The others had figures of the bitstream before 2026-12-30, steps marked to do that are done, and openllm-clash named where its blocks are now copied here |
| 2026-12-30 | **Our own memory test,** in place of openllm-clash's | Asked by the user, so that the board stage needs nothing of openllm-clash. Its jobs fit our memory ports and two windows; see [our own memory test](#our-own-memory-test) |
| 2026-12-30 | **A package for testers** (`make board-download`, [board-testers.md](board-testers.md)), as for openllm-clash | Asked by the user, so that someone with a KR260 can run the board stage without Vivado or a GPU. Publishing it as a GitHub release, and making the repository public, stay with the user |
| 2026-12-30 | **Only Qwen3.5-4B kept:** the code and make targets of the models tried before it removed (InternVL3.5, Qwen3-VL-2B and -4B, Qwen3.5-2B, the comparison with Qwen3-1.7B), and their 23 GB of downloads deleted; `make setup` and `make describe` now for Qwen3.5-4B | Asked by the user. They were kept only so that every result above could be repeated, which nobody had decided was worth it; they led `make setup` and `make describe` to an old model. The results stay here as history, and can be repeated at commit 4ce9b8b |
| 2026-12-31 | **The README says that Qwen3.5-4B misses our limit for mistakes,** CLAUDE.md drops what concerns one computer (now in the ignored `CLAUDE.local.md`), one link fixed | Asked by the user after a review of the public repository, see [the review](#a-review-of-the-public-repository) |
| 2026-12-31 | **The netlist after synthesis is simulated** (`make check-netlist`), with every mode of its cells compared with Xilinx's own models | Asked by the user: in openllm-clash, only this showed the fault of Vivado's wide products. See [the netlist of the released chip](#the-netlist-of-the-released-chip) |
| 2026-12-31 | **The board is simulated with a memory that pauses at random,** with a choice of seed (`ARGS="--random --seed N"`) | Asked by the user: a real board's memory does that, and it had never been simulated with the whole chip. See [the board with a memory that pauses at random](#the-board-with-a-memory-that-pauses-at-random) |
| 2026-12-31 | **The released package is checked as a tester would use it,** without a board and without changing the release | Asked by the user. It is complete and its commands are right, but its report cannot tell a failing encoder or language layer apart. See [the released package, as a tester gets it](#the-released-package-as-a-tester-gets-it) |
| 2026-12-31 | **Package 0.1.1: a report that names what differs,** a check with language layers 0 to 3, and `config.json` in the package; the chip unchanged | Asked by the user, after the check of 0.1.0 above. The report's test found that 0.1.0 could not describe a picture on any board. See [a report that names what differs](#a-report-that-names-what-differs) |
| 2026-12-31 | **The verdicts on the 4-bit and the 8-bit image encoder stored** in `images/scenes-judged.jsonl` (`qwen3.5-4b-chip-encoder4`: 18 with a mistake, 47 questions right; `qwen3.5-4b-chip-encoder8`: 19 and 48); the README names the most common kind of mistake | Asked by the user: the README's 18 had no verdicts behind it in the repository. They were rebuilt from the record of the judging of 2026-12-21: its two shuffled lists and the count it printed, which together give each scene's version. Its facts were not counted, and the kinds of mistake were not noted; they stay unknown rather than being judged again now |

## Choice of model

2026-12-21, from the published `config.json` files. Nothing has been run yet.

| Model | Language part, compared with Qwen3-1.7B | Licence |
| --- | --- | --- |
| **InternVL3.5-2B** | Same: 28 layers, 2,048 wide, 16 heads, 8 KV heads, rotary base 1,000,000. Other weights; output matrix not shared with the embedding | Apache 2.0 |
| **InternVL3.5-1B** | Same structure, 1,024 wide with 3,072 in the feed-forward part (Qwen3-0.6B) | Apache 2.0 |
| Qwen3-VL-2B | Same sizes, but three-part rotary positions with base 5,000,000, and image data enters at several layers | Apache 2.0 |
| Qwen3.5-2B, 0.8B | Three of four layers use linear attention, which our chip does not have | Apache 2.0 |

- **Image encoder of both InternVL models:** 24 layers, 1,024 wide, 16 heads, about 300 million weights, images of
  448 × 448 in patches of 14. The 1,024 patches become 256 vectors for the language model.
- **Third-party scores** put InternVL3.5-2B and Qwen3-VL-2B close together: MMBench 76.6 and 77.8, MMStar 62.7 and 58.3
  ([source](https://www.wizwand.com/sota/multimodal-understanding-on-mme-mmb-mmstar-v1-1), not checked).
- **The `-HF` versions** of the models run with the transformers library alone, without code from the model's page.

## First try on the laptop

2026-12-21. **Measured** on an RTX 4060 laptop GPU, 16 bits (bfloat16), greedy, with `make describe`. One image that is not
part of the test: an empty warehouse aisle with a desk and two empty chairs. Nobody is in it.

| | 1B | 2B |
| --- | --- | --- |
| "Describe this image in one short sentence" | shelves, boxes, "a person working at a desk": **wrong** | shelves, "a small table and chairs": right |
| "Is there a person, a vehicle, an open gate, ...?" | "a person sitting at a desk": **wrong** | "a person sitting at a desk ... using a computer": **wrong** |
| Time for the short answer (24 to 29 tokens) | 0.51 s | 0.49 s |
| of which until the first token | 0.05 s | 0.08 s |
| GPU memory held by PyTorch, at most | 2.02 GiB | 4.43 GiB |

- **Both models invent a person** when asked about one. One image proves nothing, but invented events are the thing to watch,
  and the wording of the question matters.
- **One tile, not twelve.** By default the library cuts an image into up to 12 tiles plus an overview: 3,328 image vectors
  instead of 256. The estimate for the KR260 below assumes 256, so `make describe` uses one tile unless `TILES=` says
  otherwise. With 12 tiles the 1B still saw the person, and memory rose to 2.47 and 4.95 GiB.
- The library also downloads ready-made GPU kernels from Hugging Face by itself. `make describe` switches this off
  (`USE_HUB_KERNELS=0`); the answers were the same with and without.

## Does a small model see well enough?

2026-12-21. **Measured** on the laptop, 16 bits, one tile per image, with `make compare SET=test`. 32 images with an agreed
answer: 9 ordinary, 23 with an event, 9 of them urgent. The questions were tuned on 10 other images and frozen before the
test ran. Raw answers are in `data/results/test.jsonl`.

Three ways of asking: *choose* (the model picks the event), *form* (the model fills in what it sees, a fixed rule picks the
event) and *Qwen3* (the model describes, Qwen3-1.7B without thinking picks the event from the text).

| | Right event | Missed | Urgent missed | Invented | Valid JSON |
| --- | --- | --- | --- | --- | --- |
| **Needed** | **24 of 32** | **at most 2 of 23** | **0 of 9** | **at most 1 of 9** | **31 of 32** |
| 1B choose | 15 | 0 | 0 | 9 | 0 |
| 1B form | 13 | 1 | 1 | 6 | 0 |
| 1B Qwen3 | 14 | 3 | 0 | 3 | 32 |
| 2B choose | 23 | 3 | 1 | 4 | 0 |
| 2B form | 19 | 1 | 1 | 3 | 30 |
| 2B Qwen3 | 16 | 9 | 1 | 2 | 32 |

**Nothing passes.** "Missed" means that the answer was "none"; a wrong event counts only as not right. Choose and the 1B put
the JSON in a code block, which software can remove, so those zeros matter little.

What the *form* shows, fact by fact:

| | 1B seen | 1B invented | 2B seen | 2B invented |
| --- | --- | --- | --- | --- |
| Fire or smoke | 4 of 5 | 0 of 27 | 4 of 5 | 0 of 27 |
| People | 9 of 11 | 1 of 21 | 10 of 11 | 0 of 21 |
| Bare heads | 1 of 3 | 0 of 29 | 2 of 3 | 2 of 29 |
| Open gate | 2 of 4 | 4 of 28 | 0 of 4 | 1 of 28 |
| Blocked door | 1 of 1 | 13 of 31 | 1 of 1 | 7 of 31 |

- **The 2B sees people and fire well**, without inventing any on these images. It misses only the two hard ones: the tiny
  figure at night and the thin smoke.
- **It does not judge the state of things:** gate open or closed, door blocked or not. Most errors of the form come from
  "blocked door". One "bare head" it invented is a person without helmet in a warehouse: seen correctly, but not an event by
  our rule.
- **The 1B is clearly weaker** and raises an alarm for most ordinary scenes.
- **Going through text loses much:** with the 2B, Qwen3 missed 9 events, against 1 and 3 for one model alone. This supports the
  decision for one model.
- **Resolution is not the main problem.** An extra run after the test, 2B form with up to 12 tiles: it found the tiny figure, but
  17 of 32 were right, 2 missed and 5 invented.
- **Limits:** one image is 3 points, and there is only one blocked exit. 19 against 23 is hardly a difference; 13 to 15 for the
  1B against 23 is. The form was chosen on 10 trial images, where it was ahead (7 against 5), and on the test it was not.

## Can a small model describe any scene?

2026-12-21. **Measured** on the laptop with `make scenes MODEL=...`: 50 images from ten areas, each with three key facts and one
question, fixed before any model saw them. Every model got 256 image vectors. The 2B models ran in 16 bits; the 4B ran with
4-bit weights (NF4) in the language part, to fit the GPU, so it may be slightly below its best.

| | Questions right | Key facts mentioned | Descriptions with a mistake |
| --- | --- | --- | --- |
| **Limit, agreed before** | **at least 42 of 50** | **at least 105 of 150** | **at most 10 of 50** |
| InternVL3.5-2B | 44 | 129 | 21 |
| Qwen3-VL-2B | 47 | 139 | 16 |
| InternVL3.5-4B (4 bits) | 46 | 135 | 16 |

- **All three understand the scenes, and none is careful enough.** They pass on questions and facts, and fail on mistakes:
  16 to 21 of 50 descriptions contain something wrong.
- **Typical mistakes:** misread small text (names, destinations, number plates), objects taken for something similar (bathtub for
  a bed, juice for ketchup), and objects that are not there (a piano, a shower). The main subject is nearly always right.
- **No model could read the gauge.** It shows about 870 bar. InternVL said 1,500 (4B) and 1,000 (2B); Qwen3-VL said 10,000, from the psi scale.
- **Twice the size brought little:** the 4B is no better than Qwen3-VL-2B here.
- **How it was judged:** by Claude, one person's worth of judgement, with model names hidden and answers shuffled. Not fully
  blind: Qwen3-VL often begins with "This is a photograph". Strict: any wrong detail counts, also small ones such as two sign
  posts instead of three. All verdicts with reasons are in `images/scenes-judged.jsonl`; the answers are in `data/results/`.
- **Limits:** mostly sharp, well-lit photos and fairly easy questions; a camera on site will do worse. Differences of a few
  images, such as 16 against 21, are within chance.

## Speed and memory on the KR260

2026-12-21. **Rough estimates**, from the simulated speed of openllm-clash (16 GB/s of memory, four positions per pass).

| Step, one image of 448 × 448 | 2B |
| --- | --- |
| Image encoder on the engine: 256 passes over about 150 MB is 2.4 s, plus attention | 3 to 4 s |
| Image encoder on the ARM processor | 15 to 40 s |
| Reading 256 image vectors and a question of about 100 tokens, 15 ms each | 5 s |
| Writing 30 tokens | 1 to 2 s |
| **Total, encoder on the engine** | **about 10 s** |

- **1B:** the language part should be about three times faster, so 5 to 6 s in total. The encoder is the same and becomes
  the slowest part.
- **Memory, 2B:** about 1.7 GB with 4-bit weights and a full KV cache, of the 2 GB that openllm-clash reserves.
- So seconds per image, not video. Something light has to choose the images.

## What each model needs on the chip

2026-12-21. Question: what does Qwen3-VL-2B cost compared with InternVL3.5-2B? **Read from the code** of openllm-clash (commit
2f39245, unchanged) and of both models. Nothing was built or simulated.

The language parts have the same sizes as Qwen3-1.7B: 28 layers, 2,048 wide, 8 KV heads, 151,936 tokens.

| | InternVL3.5-2B | Qwen3-VL-2B |
| --- | --- | --- |
| Image vectors instead of tokens | Hardware: a second table with its own exponent | The same |
| Positions | As today | Software only: other values in the cos/sin table |
| Extra image vectors in the first 3 layers (DeepStack) | None | **Hardware: a step that adds a row to the hidden state** |
| Output matrix | **Hardware: a second matrix, with its own address and exponent** | Shared with the embedding table, as today |
| Memory for that (calculated) | 165 MB | 1 MB |
| Extra reading per image (calculated) | None | Under 0.1 ms |
| Image encoder | 24 layers, 1,024 wide, feed-forward 4,096 | The same, and position rotation inside its attention |
| After the encoder | 1 small network, 13 million weights | 4 larger ones, 101 million weights; about 7% more work in total |
| All memory, encoder in 4 bits (estimate) | about 1.73 GB | about 1.61 GB |

- **The difference is small.** Each model needs one change that the other does not. Speed is the same in both.
- **Positions:** the chip reads cos and sin from memory in every layer, one row for each place in the KV cache. Software can
  write there what Qwen3-VL needs, 256 bytes for each position. Its two-dimensional image positions need no hardware.
- **Adding a row:** the lookup exists, but it can only overwrite the hidden state. New are the addition, an address for each of
  the three sets, and a flag to do it only in passes with image vectors. Estimate: well below 1% of the FPGA, no DSP slices.
  The program has 48 of 64 steps in use.
- **Image vectors:** the 18-bit token number has room for them above the vocabulary, but today those numbers point into the
  weights of the first layers.
- **Not an argument for either:** the image encoder is the largest open job, and nearly the same for both.

**Do image vectors fit the 4-bit rows of the embedding table?** **Measured** on the 50 scenes, `make rows`. Error relative to
the size of the vectors:

| | Own exponent | Exponent of the embedding table | 8 bits, one scale per vector |
| --- | --- | --- | --- |
| Embedding table itself, for comparison | 8.6% | | |
| InternVL3.5-2B | 9.1% | 43% | 1.0% |
| Qwen3-VL-2B | 10.2% | 60% | 2.3% |
| Qwen3-VL-2B, the three extra sets | 10.0 to 12.2% | 47 to 60% | 2.1 to 4.0% |

- Image vectors are 13 to 18 times larger than text embeddings, so they need **their own exponent**. Both vocabularies have at least
  256 unused rows, but writing image vectors there, without new hardware, does not work well: a common exponent for both
  raises the error of the embedding table to 10% (InternVL) and 28% (Qwen3-VL).
- With their own exponent they fit about as well as text does. Whether the answers stay as good is **not tested**. If
  they do not, 8-bit rows are the way out, with a somewhat larger change to the lookup. *Tested later the same day: 4 bits are enough.*

**Recommendation:** Qwen3-VL-2B. It did better on the 50 scenes (16 against 21 descriptions with a mistake, though that is within
chance), needs less memory, and costs about the same hardware. Its 4-bit test comes before any hardware.

## Does it survive the formats of the chip?

2026-12-21, Qwen3-VL-2B, the same 50 scenes and questions. **Measured** on the laptop, with the chip's formats simulated
(`make chip-model`, then `make chip-scenes`):

- Weights of the language part and the embedding table: 4 bits in groups of 32, with 8-bit scales. GPTQ was calibrated on 126 questions about our 42
  building-site images, answered by the unchanged model; none of the 50 scenes was used
- Activations, queries and KV cache: INT8. Image vectors: 4-bit rows with their own exponent
- **Not simulated:** the image encoder stays in 16 bits, and the arithmetic is not the bit-exact one of the chip

| | Questions right | Key facts mentioned | Descriptions with a mistake |
| --- | --- | --- | --- |
| **Limit, agreed before** | **at least 44 of 50** | | **at most 19 of 50** |
| Unchanged | 47 | 139 of 150 | 16 |
| In the formats of the chip | 47 | 142 of 150 | **20** |

- **It misses the limit by one description.** It understands the scenes as well as before, with a few more wrong details.
- 8 descriptions have a mistake only in the chip's formats, and 4 only in the unchanged model. This is within chance.
- **New kind of mistake:** one description (`street-3`) repeats the same sentences until the length limit. Another (`home-4`) repeats itself
  briefly. The software chooses the tokens, so it can stop such loops.
- **How it was judged:** by Claude, **not blind**: the answers of the unchanged model had been read shortly before. The doubtful
  details of the new answers were checked in enlarged images. With the same care, the unchanged model would also have lost
  `shop-3` and `transport-5` (misread names), so 18 against 20. The earlier verdicts were left as they are.
- Which of the formats matters most: see the next section.

### Which format changes the model most?

2026-12-21. **Measured**, `make chip-causes`. A difference of 4 descriptions is too small to share out among causes. So every setting read
the same 50 descriptions, written by the unchanged model, and its prediction for each of 4,114 words or parts of words
was compared with that of the unchanged model. Distance is the Kullback-Leibler divergence; 0 means no change.

| Rounded | Distance | Same first choice |
| --- | --- | --- |
| Image vectors, 4 bits | 0.004 | 97.8% |
| Image vectors, 8 bits | 0.001 | 98.4% |
| Activations, queries and KV cache, INT8 | 0.046 | 90.7% |
| Embedding table (also the output matrix), 4 bits | 0.026 | 93.4% |
| Weights of the layers, 4 bits | 0.041 | 91.5% |
| All weights, 4 bits | 0.070 | 88.7% |
| Weights and INT8 | 0.111 | 85.0% |
| **Everything, image vectors in 4 bits** | **0.111** | **85.8%** |
| Everything, image vectors in 8 bits | 0.111 | 86.0% |

- **The image vectors are not the cause.** Next to the rest their rounding disappears, in 4 bits as in 8. The 4-bit rows are enough.
- **The weights are the largest part**, about 60%, and INT8 about 40%. Both formats already exist in openllm-clash.
- **INT8 has no single culprit** (`ARGS=--activations`): KV cache 0.012, input of the down matrix 0.012, of Q, K and V 0.010, of
  gate and up 0.009, of the output matrix 0.007, queries 0.002, attention output 0.001.
- One scale for every 128 values instead of one per vector would cut the down matrix from 0.012 to 0.002. That needs a change to the
  chip, for a small part of the total.
- **What this does not say:** a distance is not a number of mistakes. A different first choice is often just another good
  word. None of these settings was judged by reading its answers.

## The first test again, with Qwen3-VL-2B

2026-12-21. **Measured**, `make chip-compare SET=test`: the 32 building-site images, questions and limits of the first test, all
unchanged. No question was tuned for this model. 256 image vectors per image. Raw answers: `data/results/test-qwen3-vl-2b.jsonl`.

| | Right event | Missed | Urgent missed | Invented | Valid JSON |
| --- | --- | --- | --- | --- | --- |
| **Needed** | **24 of 32** | **at most 2 of 23** | **0 of 9** | **at most 1 of 9** | **31 of 32** |
| InternVL3.5-2B choose, for comparison | 23 | 3 | 1 | 4 | 0 |
| InternVL3.5-2B form, for comparison | 19 | 1 | 1 | 3 | 30 |
| Unchanged, choose | 22 | 0 | 0 | 7 | 0 |
| Unchanged, form | 18 | 1 | 0 | 5 | 3 |
| Chip formats, choose | 19 | 0 | 0 | 9 | 0 |
| Chip formats, form | 18 | 1 | 0 | 4 | 25 |

**Nothing passes.** "Choose" hardly ever answers "none": in the chip's formats it raised an alarm for all 9 ordinary scenes. JSON in a
code block counts as not valid, though software can remove the block.

An answer that cannot be read counts as wrong, not as missed, and as invented for an ordinary scene. There were three, all forms whose
description ran on until the length limit: `entrance-03` (unchanged), `entrance-04` and `warehouse-12` (chip). The last one is a
fire, so **in practice the chip's form missed one urgent event**, although the table says 0.

What the form shows, fact by fact:

| | Unchanged seen | Unchanged invented | Chip seen | Chip invented |
| --- | --- | --- | --- | --- |
| Fire or smoke | 5 of 5 | 0 of 27 | 4 of 5 | 1 of 27 |
| People | 10 of 11 | 1 of 21 | 9 of 11 | 0 of 21 |
| Bare heads | 2 of 3 | 1 of 29 | 3 of 3 | 2 of 29 |
| Open gate | 1 of 4 | 3 of 28 | 1 of 4 | 1 of 28 |
| Blocked door | 1 of 1 | 6 of 31 | 1 of 1 | 10 of 31 |

- **The same pattern as InternVL3.5-2B:** it sees well *whether something is there* (people, fire), and judges badly *what state it is in*
  (gate open, door blocked). Two different models fail at the same place, so changing the model at this size does not help.
- In the chip's formats, one fire and one person were lost only because `warehouse-12` could not be read. A form without free text, or
  software that allows only valid answers, would prevent that. Not tested.
- **Limits:** few images; differences of 2 or 3 are within chance. The chip's weights were calibrated on these images (without the right
  answers), which may favour the chip's rows slightly.

## The 50 scenes at full detail

2026-12-21, unchanged Qwen3-VL-2B on the laptop. **Measured**, `make scenes MODEL=qwen3-vl-2b ARGS=--detail`. Same questions and answer lengths as
before; the only change is that each image keeps its own shape and resolution, often 1,200 image vectors or more instead of 256.

| | Questions right | Key facts mentioned | Descriptions with a mistake |
| --- | --- | --- | --- |
| **Limit of the first run** | **at least 42 of 50** | **at least 105 of 150** | **at most 10 of 50** |
| 256 vectors, judged earlier | 47 | 139 | 16 |
| 256 vectors, looked at again with the care used here | 47 | not counted again | 22 |
| Full detail | 49 | 145 | 14 |

- **Detail helps clearly:** 12 descriptions lost their mistake and 4 got a new one. Most gains are in reading: names on signs, a ship, prices, labels, and
  the number of sausages and sign posts.
- **It still misses the limit for mistakes.** What remains: small text (a destination, a number plate), and things misunderstood (a wing taken
  for a crest, a jet bridge said to be connected). The gauge is still not read (15,000 instead of about 870 bar).
- **How it was judged:** by Claude, **not blind**, with enlarged images. That showed 6 mistakes in the old descriptions that the first judging had missed:
  `shop-3`, `transport-5`, `street-3`, `transport-3`, `machine-1`, `machine-4`. The old verdicts in the file were left as they are.
- **Consequence for the 4-bit test above:** its 20 mistakes were found with more care than the 16 it was compared with. Against 22, the formats of
  the chip show no loss here.
- **On the KR260 (estimate):** 1,500 vectors at 15 ms each are over 20 s for reading alone, and the image encoder has about six times as much to do.
  So this does not change the decision to stop.

**Three private photos, 2026-12-21** (an interior, a portrait outdoors, a market stall; not in the repository). `make describe` at full detail and `make
chip-describe` as on the chip (4 bits, INT8, 256 vectors) both described all three essentially correctly. An impression, not a test: clear, well-lit
photos with one subject. It supports the use "take a photo, read a description", which the decision to stop did not judge.

## The image encoder in 8 bits

2026-12-21. **Measured on the laptop**, `make chip-scenes ARGS=--encoder8` and `make chip-causes ARGS=--encoder`. The encoder would run on the ARM
processor, where 8-bit numbers are the fast way. Everything else stays in the formats of the chip, with 256 image vectors.

- **Rounded to 8 bits:** the weights, one scale for every row; the input of every matrix and Q, K and V, one scale per vector
- **Not simulated:** norms, GELU and softmax stay in floating point, and the arithmetic is not that of a real ARM library

| | Questions right | Key facts mentioned | Descriptions with a mistake |
| --- | --- | --- | --- |
| **Limit, fixed before** | **at least 44 of 50** | | **at most 23 of 50** |
| Chip formats, encoder in 16 bits | 47 | 142 of 150 | 20 |
| Chip formats, encoder in 8 bits | 48 | 139 of 150 | **29** |

| Rounded | Distance from the unchanged model | Same first choice |
| --- | --- | --- |
| Encoder: weights | 0.010 | 96.2% |
| Encoder: weights and activations | 0.026 | 93.7% |
| Everything, encoder in 16 bits (earlier) | 0.111 | 85.8% |
| Everything, encoder in 8 bits | 0.129 | 84.7% |

- **It misses the limit for mistakes.** Questions and key facts hold; the details get worse. This simple way of rounding is not good enough.
- 11 descriptions have a mistake only with the 8-bit encoder, and 2 only with the 16-bit one. Typical: a wrong direction of travel, a metal
  wind pump called wooden, pots said to float, an invented bus operator.
- **How sure is it?** Judged by Claude, **not blind**, after reading the earlier answers again, with enlarged images. The most doubtful of the new
  mistakes are `street-4`, `damage-2` and `public-1`. Without them it would be 26, still over the limit.
- **The two measures do not agree well:** the distance grows by only 0.018, but the mistakes by 9. The distance compares single words along a given text,
  so it can miss details that go wrong when the model writes by itself. The size of the loss is therefore uncertain.
- **Where the distance comes from:** more than half of the encoder's part appears when the activations are rounded too. So the first thing to try
  is 8-bit weights with finer activations: see below.
- **Consequence:** the 15 to 40 s for the encoder on the ARM processor must not be used together with "no loss of quality" until a format passes.

### With finer values in the encoder

2026-12-21. **Measured on the laptop**, same commands (`ARGS="--encoder8 128"`, `ARGS="--encoder8 weights"`), same limits, fixed before the run.
The weights stay in 8 bits; only the activations change.

| Encoder alone, 8-bit weights | Distance | Same first choice |
| --- | --- | --- |
| Activations in 16 bits | 0.010 | 96.2% |
| Only Q, K and V in 8 bits | 0.011 | 96.0% |
| Only the inputs of the matrices in 8 bits, one scale per vector | 0.027 | 93.7% |
| All in 8 bits, a scale for every 128 inputs of the matrices | 0.017 | 95.5% |
| All in 8 bits, a scale for every 32 values | 0.015 | 95.4% |

| Everything in small formats, encoder with 8-bit weights and | Distance | Questions right | Key facts | Descriptions with a mistake |
| --- | --- | --- | --- | --- |
| **Limit** | | **at least 44** | | **at most 23** |
| Activations in 8 bits, one scale per vector (above) | 0.129 | 48 | 139 | 29 |
| Activations in 8 bits, a scale for every 128 | 0.123 | 47 | 143 | **25** |
| Activations in 16 bits | 0.115 | 48 | 143 | **26** |

- **Neither passes, but finer values help.** Q, K and V are fine with one scale per vector; the inputs of the matrices are not.
- **A scale for every 128 values is enough.** Neither blocks of 32 nor 16 bits are clearly better. This is the proposed format.
- **The rest is not caused by the activations:** in 16 bits there are still 26. What remains is the 8-bit weights, chance, or the judging.
- **50 descriptions cannot settle it.** Compared with the encoder in 16 bits (20), the version with 128 has 8 new mistakes and 3 fewer; chance alone gives a
  difference like that about one time in four. For the 29 above it was 11 against 2, one time in fifty.
- **How it was judged:** by Claude. The two new versions were shuffled and judged before looking up which was which. The comparison with the 20 is not
  blind, and those were judged on another occasion, perhaps less strictly.

`make chip-describe` uses this format since 2026-12-21 (a scale for every 128 values), so it answers as the planned board would. The three private photos above
were described before that, with the encoder in 16 bits.

**Checked:** in groups of 8 images, as in the test, it repeats the stored descriptions word for word (16 of 16). One image at a time, all 8 tried were worded
differently: the graphics card then rounds the last digits differently. So part of the difference between two runs of the 50 scenes is such chance.

## How often can the board look?

2026-12-21. The device does not have to follow a video. It takes a picture, describes it, and takes the next one. **The sampling period follows from
the processing time**, not the other way round. **Estimates only:** nothing has run on a board.

**Rule:** period = longest expected processing time + 20%, rounded up. The device always takes a fresh picture; pictures never queue up.

| Image vectors | Encoder on the ARM processor | Period | Encoder on the chip | Period |
| --- | --- | --- | --- | --- |
| 256 (as in our tests) | 24 to 49 s | **1 min** | 12 to 13 s | **20 s** |
| 512 | 47 to 105 s | **3 min** | 20 to 24 s | **30 s** |
| 768 | 75 to 171 s | **4 min** | 30 to 39 s | **1 min** |
| 1,296 (a photo at full detail) | 145 to 345 s | **7 min** | 52 to 78 s | **2 min** |

- **How it is calculated:** encoder on the ARM processor 15 to 40 s for 256 vectors, growing with the number of multiplications; on the chip 2.4 s growing with
  the vectors, plus 0.6 to 1.6 s for attention growing with their square. Then 15 ms for each vector and for 30 tokens of question, and 80 words or parts of
  words of answer at 62 ms. This is more careful than the "one to two minutes at best" guessed before for full detail on the chip.
- **Correction, later on 2026-12-21:** the times with the encoder on the chip are too low; with 8-bit weights it takes 7 to 9 s for 256 vectors, not 3 to 4, see
  [the encoder on the FPGA](#what-would-the-image-encoder-need-on-the-fpga).
- **A period of 2 minutes** (720 pictures a day) is enough for 256 vectors with the encoder on the ARM processor, so **without the largest hardware job**. For
  512 vectors it just misses the 20% margin.
- **What a period means:** something that lasts shorter than the period can be missed. With 2 minutes, something visible for 30 s is caught about one time in
  four. In the worst case the answer comes one period plus one processing time after the start.
- **Good for slow changes:** progress of a building site, how full a car park, shelf or container is, snow, water, plants, a searchable diary of a place.
  **Not for** short events, intruders or fire alarms.
- **A long period solves speed, not mistakes.** The false alarms of the first test remain, and an unchanged scene can give the same mistake every time.

## Would another open model improve our chances?

2026-12-21. Looked up in the model cards on Hugging Face. **Nothing here was run by us**; sizes and times are estimates.

**Same kind of model as today, larger: Qwen3-VL-4B.** Scores without thinking, from the [Qwen3-VL report](https://arxiv.org/abs/2511.21631):
RealWorldQA 70.9 against 63.9 for the 2B, HallusionBench 57.6 against 51.4.

- **Same building blocks and the same image encoder**, but 2,560 wide instead of 2,048, and 36 layers instead of 28. The chip would have to be built for
  these sizes; whether it still fits the FPGA is **not checked**.
- **Memory:** 4.0 billion weights in the language part, 2.1 GB in 4 bits with scales. With the encoder in 8 bits and the KV cache about 2.7 to 2.9 GB of the 4 GB.
  Tight; openllm-clash reserves 2 GB today.
- **Speed:** 2.3 times as many weights to read for every token. With 256 vectors and the encoder on the ARM processor 36 to 61 s, so a period of 45 to 75 s.
  That is inside the target of 2 minutes.

**Newer models.** All in one table, measured by [Liquid AI](https://huggingface.co/LiquidAI/LFM3-VL-2B), who make one of them. The Qwen3.5 scores
are probably with thinking; Qwen's own card gives the 2B 71.2 and 51.3 [without](https://huggingface.co/Qwen/Qwen3.5-2B).

| | RealWorldQA | HallusionBench | On our chip |
| --- | --- | --- | --- |
| Qwen3.5-4B | 81.0 | 66.2 | 24 of 32 layers use linear attention: new hardware |
| Qwen3.5-2B | 75.7 | 61.1 | 18 of 24 layers use linear attention: new hardware |
| LFM3-VL-2B (October 2026) | 79.3, without thinking 73.1 | 65.6, without thinking 52.5 | 13 of 24 layers are convolutions: new hardware. Own licence |
| MiniCPM-V 4.7 1B | 68.2 | 53.6 | As Qwen3.5 |
| Gemma 4 E2B | 61.2 | 56.7 | Other structure, and weaker |
| InternVL3.5-4B | 67.8 | 58.0 | No better than Qwen3-VL-2B on our 50 scenes |

- Scores from different tables cannot be compared: Qwen3-VL-2B has 63.9 in its report and 69.5 in the Qwen3.5 card.
- **Proposed:** test Qwen3-VL-4B on the 50 scenes, and Qwen3.5-4B to see whether new hardware would be worth it. *Done, see below.*

### Two 4B models on the 50 scenes

2026-12-21. **Measured on the laptop**, `make setup-4b`, then `make scenes MODEL=qwen3-vl-4b` and `MODEL=qwen3.5-4b`. 256 image vectors, without thinking.
The 4B models had their weights in 8 bits, except for the image encoder, to fit the graphics card; the 2B is the unchanged one in 16 bits. **None is in the chip's formats.**

| | Questions right | Key facts mentioned | Descriptions with a mistake | Limit reached? |
| --- | --- | --- | --- | --- |
| **Limit, fixed before** | **at least 46** | | **at least 7 fewer than the 2B** | |
| Qwen3-VL-2B, judged again | 47 | 143 | 23 | |
| Qwen3-VL-4B | 49 | 148 | 20 | **No**, 3 fewer |
| Qwen3.5-4B | 48 | 149 | 14 | **Yes**, 9 fewer |

- **The larger model of the same kind is not worth it here:** 8 new mistakes and 11 fewer, which is within chance, for more than twice the reading on the chip.
- **Qwen3.5-4B is better:** 5 new mistakes and 14 fewer. Chance alone gives a difference like that about one time in sixteen, so this is likely but not certain. It gave
  the right names on the first sign and on the ship, and the number of sign posts, but it also named the wrong country, and it cannot read the gauge either.
- **The same 14 was reached by Qwen3-VL-2B at full detail**, in an earlier judging that was not blind. That needs no new kind of layer, but more time.
- **How it was judged:** by Claude, with the three models shuffled and the verdicts stored before looking up which was which. The style of a model can still give it
  away, and the answers of the 2B had been read before. As always, small wrong details count.
- **Open for Qwen3.5-4B:** linear attention in hardware, whether it survives 4 bits, and memory. Qwen3.5-2B has the same kind of layers and would be about as fast as
  the model of today; it is tested in the next section.

### Qwen3.5-2B, and the best model a second time

2026-12-21. **Measured on the laptop**, `make setup-qwen35`, then `make scenes MODEL=... ARGS="--batch 4"`. Groups of 4 images instead of 8 change the last digits of the
calculation, and with them the wording: only 9 (Qwen3-VL-2B) and 3 (Qwen3.5-4B) of the 50 descriptions stayed the same. So the known answers could not be recognised, and
the second run shows how far a result moves by itself. Same limits as above.

| | Questions right | Key facts mentioned | Descriptions with a mistake | First run |
| --- | --- | --- | --- | --- |
| **Limit** | **at least 46** | | **at least 7 fewer than Qwen3-VL-2B** | |
| Qwen3-VL-2B | 47 | 143 | 24 | 23 |
| Qwen3.5-2B | 46 | 149 | 20 | |
| Qwen3.5-4B | 49 | 148 | **14** | 14 |

- **Qwen3.5-4B is confirmed:** 3 new mistakes and 13 fewer than Qwen3-VL-2B. Chance alone gives that about one time in fifty.
- **Qwen3.5-2B does not reach the limit:** 4 fewer, which is within chance.
- The totals of both repeated models moved by at most 1, though 5 and 8 single verdicts changed. *A third run moved more, see [below](#does-qwen35-4b-survive-small-numbers).*
- **How it was judged:** as above, by Claude, shuffled, verdicts stored first.

### What would Qwen3.5-4B need on the board?

2026-12-21. Sizes counted in the model files, the calculation read in its code. **Times are estimates** that assume an engine as fast as that of openllm-clash.

| | Qwen3-VL-2B | Qwen3.5-4B |
| --- | --- | --- |
| Weights of the language part, with the embedding table | 1.7 billion | 4.2 billion |
| The same in 4 bits with scales | 0.9 GB | 2.2 GB |
| Image encoder in 8 bits | 0.4 GB | 0.3 GB |
| Period with 256 image vectors, encoder on the ARM processor | 1 min | 45 to 75 s, so up to 1 min 15 s |

- **It fits the 4 GB**, with about 2.6 GB used, and stays within the target of 2 minutes.
- **8 of 32 layers** use normal attention, with an extra gate on the output. No DeepStack is needed.
- **24 of 32 layers** use linear attention (gated delta network). Instead of a cache that grows with the text, each layer keeps a fixed state: 32 tables of 128 x 128 values, 1 MB in 16 bits.
  Each token reads and updates it. In all 25 MB, and about 50 MB of traffic for a token, against 2.2 GB of weights.
- **New calculations:** the update of that state, a short convolution over 4 tokens, and sigmoid, softplus and exponential functions. The large matrices stay
  the same kind of work, and they are most of it.
- **Not known:** whether the state keeps its precision in few bits, whether the model survives 4-bit weights, and how much of the FPGA this takes. *The second is answered in the next section.*

### Does Qwen3.5-4B survive small numbers?

2026-12-21. **Measured on the laptop**, `make chip35-model` (about 10 minutes), then `make chip35-scenes`. 256 image vectors.

- **Weights:** 4 bits in groups of 32 with 8-bit scales (GPTQ, calibrated on 126 questions about our 42 building-site images, answered by the model itself; none of the
  50 scenes was used). The small matrices that steer the state, and the short convolution, have 8 bits
- **8 bits, one scale per vector:** the input of every matrix, Q, K and V in both kinds of attention, the KV cache
- **State of the linear attention:** 16 bits, one scale for every 128 values, rounded after every token
- **Image vectors** in 4-bit rows, **image encoder** in 8 bits with a scale for every 128 inputs of the matrices
- **Not simulated:** norms, gates, the sums of the convolution, sigmoid, softplus and exp stay in floating point, and the arithmetic is not that of real hardware

| | Questions right | Key facts mentioned | Descriptions with a mistake |
| --- | --- | --- | --- |
| **Limit, fixed before** | **at least 46** | | **at most 3 more than unrounded** |
| Unrounded (weights in 8 bits to fit the graphics card), judged again | 49 | 148 | 22 |
| **In small numbers** | **47** | 146 | **16** |

- **It passes.** 4 new mistakes and 10 fewer. That is within chance, so it does not mean that rounding improves the model.
- **Correction to the section on Qwen3.5-2B: the judging is not steady.** The unrounded model had 14 twice and now 22. Its wording was different again, and this time more small details were
  counted, such as an invented light bar or the direction of a stair. So only numbers from the same shuffle can be compared. The lead over Qwen3-VL-2B was found within two shuffles and stays.
- **Checked:** in a run with counters, each token used all 201 rounded matrices, 24 linear and 8 normal attention layers. Without rounding, our token-by-token rule for the state
  gives the same state as the library.
- **How it was judged:** by Claude, both versions shuffled, verdicts stored before looking up which was which.
- **Open then, answered in the next two sections:** fewer than 16 bits for the state, and the size on the FPGA.

### How many bits does the state need?

2026-12-21. **Measured on the laptop**, `make chip35-state` (about 5 minutes). Everything else is rounded as in the section above. Each setting read the same 50 descriptions (3,476 words or parts of
words). Distance is the Kullback-Leibler divergence of the predictions; 0 means no change.

| Bits | Distance from the same model with an exact state | Distance from the unrounded model | More than with an exact state (limit 0.01) |
| --- | --- | --- | --- |
| Exact | 0 | 0.134 | |
| 24, practically exact | 0.041 | 0.129 | -0.005 ± 0.005 |
| 16 | 0.047 | 0.137 | +0.003 ± 0.006 |
| **12** | 0.050 | 0.140 | **+0.006 ± 0.005** |
| 10 | 0.063 | 0.146 | +0.012 ± 0.005 |
| 8 | 0.131 | 0.194 | +0.059 ± 0.007 |

- **The first limit was badly chosen, and was changed after the first run.** It allowed 0.01 in the first column. But even 24 bits give 0.041 there: any tiny change flips some of the other roundings, and
  32 layers spread it. The last column does not have this problem.
- **8 bits are clearly too few.** 10 bits miss the limit narrowly. 12 bits pass.

Then the 50 scenes with 12 bits (`make chip35-scenes ARGS="--state 12"`), judged shuffled with the answers for 16 bits:

| | Questions right | Key facts mentioned | Descriptions with a mistake |
| --- | --- | --- | --- |
| **Limit, fixed before** | **at least 46** | | **at most 3 more than with 16 bits** |
| 16 bits, judged again | 47 | 143 | 17 |
| **12 bits** | **47** | 143 | **15** |

- **12 bits pass.** 6 new mistakes and 8 fewer, which is within chance.
- **Proposed all the same: 16 bits.** 12 bits would save only 1 ms of about 140 ms per pass, and 16 fit the memory better. What the test gives is a margin: 16 bits are not at the edge.
- **How it was judged:** by Claude, verdicts stored before looking up which was which. The answers for 16 bits had been read once before, so some could be recognised.
- **Limits of the test:** the texts are short, about 360 tokens with the image. Rounding errors in the state could add up over longer ones; not tested.

### How large would the hardware for Qwen3.5-4B be?

2026-12-21. **An estimate on paper; nothing was designed or built.** Starting point: the complete openllm-clash chip, measured after place and route
([its results](https://github.com/chris-ch/openllm-clash/blob/main/doc/qwen3-results.md#four-positions-per-pass)). The parts that Qwen3.5-4B needs in addition are estimated from its measured blocks.
Four tokens per pass, 250 MHz, state in 16 bits, image encoder on the ARM processor.

| | LUTs | DSPs | Block RAMs | UltraRAMs |
| --- | --- | --- | --- | --- |
| openllm-clash, measured | 38,272 | 601 | 68 | 12 |
| Wider vectors (2,560 and 9,216), attention heads of 256 instead of 128 | 4,000 | 10 | 15 | 4 |
| State unit: reads and updates 32 values per cycle | 12,000 | 165 | 2 | 16 |
| Short convolution over 4 tokens | 2,000 | 16 | 6 | 1 |
| Sigmoid, softplus, exponential, gates | 2,000 | 8 | 2 | 0 |
| Control, image vectors as input | 2,500 | 0 | 0 | 0 |
| **Total** | **about 61,000** | **about 800** | **about 93** | **about 33** |
| Share of the KR260 | 52% | 64% | 65% | 52% |
| Plausible range | 44 to 62% | 60 to 72% | 55 to 76% | 45 to 60% |

- **It should fit.** The state unit is the largest addition and the least certain, because nothing like it has been built here. The published design for the same FPGA uses 67% of the LUTs.
- **Block RAM and the clock are the risks.** More than half of the FPGA used makes 250 MHz harder to reach.
- **Why the state unit can be small:** it has 50 million multiplications per token, against 4,200 million for the weights. The 32 tables of a layer are independent, so one table at a time is
  brought in from memory (32 kB), updated for all four tokens, and written back. It never needs a whole layer on the chip.
- **Four tokens per pass still work**, although each token changes the state for the next: updating for one token and reading for the next happen in the same sweep, so four tokens take five sweeps.

Time, from the same assumptions (16 GB/s of memory, 128 weights per cycle):

| | Reading the question, 4 tokens per pass | Writing, 1 token per pass |
| --- | --- | --- |
| Weights | 111 ms | 131 ms |
| Vector work, scaled from the measured 19,547 cycles per layer | 16 ms | 4 ms |
| State: calculation and memory | 11 ms | 7 ms |
| **One pass** | **about 140 ms** | **about 140 ms** |

- **One image:** 287 tokens to read take about 10 s, 70 to 100 to write 10 to 14 s. With 15 to 40 s for the image encoder: **35 to 65 s**, a little less than the 45 to 75 s
  estimated before, and well within 2 minutes.
- **The image encoder is the largest uncertainty**, not the new hardware. It has never been timed on the ARM processor.
- **Not included:** time in which the ARM processor and Linux use the same memory, and the power.
- **To make this firmer:** build the state unit alone and place it on the FPGA in Vivado. That needs no board. *Done in the next section.*

### The state unit, built and measured

2026-12-21. The largest and least certain part of the estimate above, written in Clash ([`haskell/`](../haskell), arithmetic in [state-unit.md](state-unit.md)) and placed alone on the FPGA of
the KR260 with Vivado, without a board: `make hardware-size`, about 6 minutes. 32 values per cycle, up to four tokens per pass, state in 16 bits, two banks of 8 tables.

| | Estimate | **After place and route** | Share of the KR260 |
| --- | --- | --- | --- |
| LUTs | 12,000 | **7,526** | 6.4% |
| Registers | | 11,852 | 5.1% |
| DSPs | 165 | **136** | 11% |
| Block RAMs | 2 | 2.5 | 2% |
| UltraRAMs | 16 | 16 | 25% |
| Clock | 250 MHz needed | **300 MHz met**, 0.24 ns to spare | |
| One table, four tokens | 2,660 cycles | **4,055 cycles** in simulation | |

- **Smaller than estimated**, because no lane shifts anything: rows with different exponents are aligned through the one factor that all lanes share. The eight tiles with the 32 lanes need only
  2,000 LUTs together.
- **Slower than estimated:** preparing the exponents and the change is not overlapped with the sweeps yet. For all 24 layers that is 12.5 ms per pass of four tokens instead of 8, so 143 ms instead
  of 139 per pass. It does not change the time for an image visibly.
- **Bit-exact:** the simulated hardware gives the same results, exponents and values as the integers in Python, for 7 made-up cases and one from the real model (24 tokens of one table), each with four tokens per pass and in passes of 1, 2 and 3 tokens, while
  the other bank is being loaded (`make hardware-test`). Six faults added on purpose were all caught; one only after a case with a fast-fading state was added.
- **A weakness found on the way:** at first both banks shared one memory for the exponents, so loading one bank could have lost results of the other. Each has its own now.
- **On the real model:** the unit's integers, simulated in Python on the 50 descriptions (`make chip35-state ARGS="16 unit"`, about 10 minutes), are as good as an exact state: the distance from the
  unrounded model changes by -0.0002 ± 0.005, where 0.01 is allowed. The descriptions written with it were not judged by reading.
- **Not included:** the factors a, b and n, the short convolution, and loading the tables from the board's memory.

The estimate for the complete hardware, with the measured numbers for this unit. **Still an estimate:** the other additions are not built.

| | LUTs | DSPs | Block RAMs | UltraRAMs |
| --- | --- | --- | --- | --- |
| Total | about 56,000 | about 770 | about 93 | about 33 |
| Share of the KR260 | 48% | 62% | 65% | 52% |

- **Placed alone, a block is easier than in a full chip.** The 300 MHz leave room for the 250 MHz that are needed.
- **What is left as a risk:** block RAM, and the image encoder on the ARM processor, which has never been timed.

### What would the image encoder need on the FPGA?

2026-12-21. **An estimate on paper; nothing was designed or built, and the encoder has not been timed on an ARM processor.** Only the number of weights is counted, from the model's files. Picture of
512 × 512, so 1,024 patches and 256 image vectors; 8-bit weights and values, the format that was tested; 250 MHz and 16 GB/s of memory, as for the language part.

**The work**

| | Weights | Multiplications |
| --- | --- | --- |
| 24 layers, matrices | 302 million | 310 billion |
| 24 layers, attention of every patch to every patch | | 52 billion |
| Patches in, and joining 4 patches to one image vector | 29 million | 9 billion |
| **Total** (and 2 million learned positions) | **334 million** | **about 370 billion** |

This is as much as about 88 tokens of the language part.

**The time on the FPGA**, on the engine that the language part has anyway

| | 8-bit weights | 4-bit weights, quality not tested |
| --- | --- | --- |
| Matrices: 256 passes of 4 patches | 5.0 s | 2.5 s |
| Attention | 0.8 to 1.6 s | 0.8 to 1.6 s |
| Vector work (norms, GELU, rotation, sums, rounding), 4 values per cycle | 0.8 s | 0.8 s |
| **Total, up to 20% added for waiting** | **7 to 9 s** | **4 to 6 s** |

- **Correction:** the 3 to 4 s used [before](#speed-and-memory-on-the-kr260) were too low. They assumed 4-bit weights, which were never tested for the encoder, and left out the vector work.
- **Keeping weights on the chip for more patches does not help:** with 8-bit weights the multipliers are as busy as the memory. Doubling the multipliers as well would save about 2.5 s, but takes some 270 DSPs more
  (about 85% of the FPGA's) and further block RAM. Not worth it.

**The time saved**

| Image vectors | Language part | Encoder on ARM | Encoder on FPGA | One picture, ARM | One picture, FPGA |
| --- | --- | --- | --- | --- | --- |
| 256 | 20 to 25 s | 15 to 40 s | 7 to 9 s | 35 to 65 s | **27 to 34 s** |
| 512 | 30 to 34 s | 34 to 91 s | 15 to 22 s | 64 to 125 s | **45 to 56 s** |
| 1,296 (full detail) | 58 to 62 s | 119 to 317 s | 50 to 85 s | 3 to 6.5 min | **about 2 to 2.5 min** |

- **At 256 vectors** it saves between 6 and 33 s. The width of that range comes almost only from the ARM processor.
- **The ARM processor cannot be much faster than 15 s:** four cores at 1.33 GHz with 8 multiplications per cycle each would need 9 s at their theoretical best, which real programs do not reach.
  The 8 per cycle are our assumption for this older core (Cortex-A53), not a measurement.

**The extra hardware**, on top of the complete estimate [above](#the-state-unit-built-and-measured)

| | LUTs | DSPs | Block RAMs |
| --- | --- | --- | --- |
| Language part, from above | 56,000 | 770 | 93 |
| 8-bit weights for 4 patches at once, with a scale per row and for every 128 inputs | 2,000 | 8 | 0 |
| LayerNorm (subtracts the mean), GELU, biases | 1,800 | 4 | 2 |
| Attention in both directions, 16 heads of 64, rotation in two directions, 4 more exponentials | 2,500 | 8 | 4 |
| Patches in, image vectors out, order of work | 2,500 | 0 | 2 |
| **Total** | **about 65,000** | **about 790** | **about 101** |
| Share of the KR260 | 55% | 63% | 70% |

- **The additions are small in area**, because the engine can already multiply 8 by 8 bits for its attention. UltraRAM stays at 33 (52%).
- **They are not small in effort:** a second kind of layer, with its own order of work, integer rules and tests. Block RAM and the clock get tighter.
- **Left to software:** cutting the picture into patches, and stretching the learned positions to its size.

**Proposed at first:** keep the encoder on the ARM processor, because 35 to 65 s fits the period of 2 minutes. **Decided by the user instead: on the FPGA**, with as much of the rest as possible.
The time on an ARM processor is then only a comparison, no longer a condition.

### Does the image encoder survive 4-bit weights?

2026-12-21. **Measured on the laptop**, `make chip35-encoder` (about 3 minutes), then `make chip35-encoder-scenes`. Qwen3.5-4B in small numbers as [above](#does-qwen35-4b-survive-small-numbers);
only the weights of the encoder change.

- **4 bits** in groups of 32 with 8-bit scales, the format of the language part (GPTQ, calibrated on our 42 building-site images; none of the 50 scenes was used): all matrices of the 24 layers and of
  the merger. The patch embedding keeps 8 bits
- **Values** stay in 8 bits, with a scale for every 128 inputs of the matrices

| Encoder weights | Distance from the unrounded model | Questions right | Descriptions with a mistake |
| --- | --- | --- | --- |
| **Limit, fixed before** | | **at least 46** | **at most 3 more than with 8 bits** |
| 8 bits, judged again | 0.137 | 48 | 19 |
| **4 bits** | 0.157 | **47** | **18** |

- **It passes.** 8 new mistakes and 9 fewer, which is what chance alone gives.
- **But it is not free:** the distance grows by 0.020 ± 0.007, more than for 10 bits in the state. 50 descriptions cannot show an effect that small.
- **To watch: reading small text.** The question that only the 4 bits got wrong is a misread name ("Martin Anns"), and two of the 8 new mistakes are misread signs. Too few to conclude anything.
- **What it saves (estimate):** half of the weight reading, so 4 to 6 s for the encoder instead of 7 to 9, and **24 to 31 s per picture**. In memory 0.18 GB instead of 0.33. The engine
  can use the weights in the format it already has; only the patch embedding would still need 8-bit weights.
- **How it was judged:** by Claude against the pictures, both versions shuffled, verdicts stored before looking up which was which. The key facts were not counted this time.
  These verdicts were stored only on 2026-12-31, in `images/scenes-judged.jsonl` as `qwen3.5-4b-chip-encoder4` (4 bits) and
  `qwen3.5-4b-chip-encoder8` (8 bits, judged again), rebuilt from the record of this judging.

### The image encoder in integers

2026-12-21. **Measured on the laptop**, `make chip35-encoder-integers`. The complete encoder in the integer arithmetic of the planned hardware ([encoder.md](encoder.md)), from the
colour values to the image vectors, simulated in Python. The language part stays as in the tests before. 50 scenes, each with the same description to read.

| Encoder | Distance from the unrounded model | More than simulated |
| --- | --- | --- |
| **Limit, fixed before** | | **at most 0.01, and nothing overflows** |
| 4-bit weights, simulated with floating point | 0.157 | |
| **Integers** | 0.151 | **-0.006 ± 0.005** |
| Integers, image vectors not rounded to 4-bit rows | 0.159 | +0.002 ± 0.005 |

- **It passes.** No value overflows, and the difference is within chance. The image vectors are 23.5% away from the unrounded ones, against 23.6% in the simulation: that distance comes from the small
  numbers themselves, not from the integer arithmetic.
- **The engine needs no 8-bit weights.** The patch embedding, the only matrix that still had them, works as the sum of two 4-bit terms. That removes most of the 2,000 LUTs estimated for them
  above; only the scale for every 128 inputs is left.
- **The 4-bit rows for the image vectors are not needed (proposed: drop them).** They came from the embedding table of openllm-clash. New hardware can take the vectors as they are, 2.6 MB per picture,
  which also saves the search for the best scales in software.
- **Errors of the single steps** (`ARGS=--steps`): LayerNorm 0.008% of the largest value, GELU 0.0001 (0.0005 in the last network, which has a slightly different GELU in the model), attention 0.2%.
  The matrix product is identical to plain 64-bit integers.
- **An error found by this check:** the first version applied the unit of the scales twice, so attention was completely wrong. Corrected before the comparison was run.
- **Not judged by reading.** Only the predictions were compared; no new descriptions were written with the integer encoder. Only pictures of 512 × 512 were tried.

### The vector unit of the image encoder, built and measured

2026-12-21. The first block of the encoder in Clash ([`haskell/src/OpenVLM/Encoder`](../haskell/src/OpenVLM/Vision), described in [encoder.md](encoder.md#the-vector-unit)): LayerNorm with mean and bias,
GELU, the rotation of Q and K, and the residual addition, four values per cycle. The vector unit of openllm-clash does the core of the work, used as a library and not changed. Placed alone on the FPGA of
the KR260 with Vivado, without a board: `make hardware-size UNIT=encoder_vector_unit`, about 3 minutes.

| | Vector unit of openllm-clash | **This unit** | More | Estimate for the additions |
| --- | --- | --- | --- | --- |
| LUTs | 3,239 | **4,607** | 1,368 | 1,800 |
| Registers | 4,146 | 6,446 | 2,300 | |
| DSPs | 29 | **33** | 4 | 4 |
| Block RAMs | 2.5 | **4.5** | 2 | 2 |
| Clock | 300 MHz | **300 MHz met**, 0.11 ns to spare | | 250 MHz needed |

- **Bit-exact:** the simulated hardware gives the same results as the integers in Python, also with other work between the groups of a LayerNorm, for ordinary and extreme values, every step of the GELU
  table, and values from layer 12 of the real model (`make hardware-test`, all 30 tests, of which 13 are for this unit). Six faults added on purpose were all caught.
- **A changed rule for LayerNorm:** the library has no size for 1,024 values, so it is told 2,048, and the weights of the norms make up for it. The comparison of the section above was repeated
  with this rule: 0.150 from the unrounded model, -0.006 ± 0.006 against the simulation, nothing overflows. It still passes.
- **Time (calculated from the cycles):** 3,072 cycles per patch and layer, so 0.3 s per picture at 250 MHz. The conversion to INT8 is not part of this unit; it takes about 0.5 s more if nothing overlaps (estimate).
- **One unit for both parts (not built):** the language part needs the same unit with the gated SiLU instead of GELU. The library has it; it only has to be passed through. Then these additions are all that the encoder costs here.
- **Less room in the clock than the state unit had** (0.11 ns against 0.24 at 300 MHz). At the 250 MHz needed, 0.55 ns are left.

### The matrix engine, built and measured

2026-12-21. The second block for the image encoder in Clash, and the heart of the whole design, because the language part can use it too ([`Engine.hs`](../haskell/src/OpenVLM/Engine.hs), described in
[encoder.md](encoder.md#the-matrix-engine)). It multiplies rows of 4-bit weights by the INT8 vectors of four positions, with a scale for every 128 inputs and a bias. The multipliers are those of openllm-clash, used
as a library. Placed alone on the FPGA of the KR260 with Vivado, without a board, with the memories for four vectors: `make hardware-size UNIT=matrix_engine`, about 6 minutes.

| | Engine of openllm-clash | **This engine** | More | Estimate for the additions |
| --- | --- | --- | --- | --- |
| LUTs | 11,011 | **12,159** | 1,148 | 2,000 |
| Registers | 7,099 | 8,449 | 1,350 | |
| DSPs | 272 | **276** | 4 | 8 |
| Block RAMs | 58 | **58** | 0 | 0 |
| Clock | 300 MHz, 0.07 ns to spare | **300 MHz met**, 0.11 ns to spare | | 250 MHz needed |

- **It also does more than the old engine:** shifting the sums into S16.16, adding the bias and clipping are inside. In openllm-clash the first and the last are a separate block with a multiplier for each position.
- **Bit-exact:** the simulated hardware gives the same results as the integers in Python, for rows of 256 to 9,216 inputs, the largest possible sums of 4,096 inputs, rows of a real matrix with real inputs, and Q times K
  for heads of 64 and 256; without pauses and with a memory that stalls. All 40 hardware tests pass, 10 of them for the engine. Seven faults added on purpose were all caught.
- **Time (calculated from the beats):** 2.8 s per picture for all matrices of the encoder at 250 MHz and 16 GB/s. The estimate was 2.5 s, without the beats for scales and biases. The encoder as a whole stays at 4 to 6 s.
- **Block RAM is the scarce part:** 58 of the 144, 40%, only to hold four vectors of up to 16,384 values that are read 128 at a time. The language part needs these memories anyway.
- **Not tested here:** the language part of Qwen3.5-4B on this engine. Rows as long as its longest ones were tested with random numbers only.

The estimate for the complete hardware, with the measured numbers for both blocks. **Still an estimate:** attention for the encoder, the order of work and most of the language part are not built.

| | LUTs | DSPs | Block RAMs | UltraRAMs |
| --- | --- | --- | --- | --- |
| Total | about 63,500 | about 790 | about 101 | about 33 |
| Share of the KR260 | 54% | 63% | 70% | 52% |

### The attention, built and measured

2026-12-21. The third block for the image encoder in Clash ([`haskell/src/OpenVLM/Attention`](../haskell/src/OpenVLM/Attention), described in [encoder.md](encoder.md#the-attention)). It serves four queries at once: it
turns the products Q times K of the matrix engine into weights, and adds up the V vectors with them. Heads of 64 for the encoder, of 256 for the language part. Placed alone on the FPGA of the KR260 with Vivado,
without a board and without the engine: `make hardware-size UNIT=attention`, about 10 minutes.

| | **This unit** | Of which scores and exponentials | Of which the sum of V |
| --- | --- | --- | --- |
| LUTs | **8,490** | 1,582 | 6,881 |
| Registers | 46,103 | 1,953 | 42,160 |
| DSPs | **288** | 20 | 268 |
| Block RAMs | **3** | 3 | 0 |
| UltraRAMs | **4** | 4 | 0 |
| Clock | **300 MHz met**, 0.38 ns to spare | | |

- **It replaces hardware instead of adding to it.** openllm-clash needs two of its attention units for four positions. Their sums of V alone take 6,490 LUTs and 268 DSPs. So this unit costs at most 2,000 LUTs more, the
  estimate was 2,500, and no additional DSPs worth mentioning.
- **Why not the unit of openllm-clash:** it takes a position every second cycle, because its heads have 128 values. With heads of 64 half of the time would be lost. Its exponential, divider and rounding are
  used as a library.
- **Bit-exact:** the simulated hardware, together with the matrix engine, gives the same results as the integers in Python: heads of 64 and 256 with ordinary, tiny and the largest values, a single
  winner, all positions equal, 4,120 positions, and a head of layer 12 of the real model with all 1,024 patches; also one head right after the other, and with a memory that stalls. All 46 hardware
  tests pass, 6 of them for the attention. Nine faults added on purpose were all caught.
- **Time:** 2,076 cycles for four patches and one head, counted in simulation. That makes **0.8 s per picture** at 250 MHz (calculated), the lower end of the estimate of 0.8 to 1.6 s. It
  needs 64 bytes of K or V in every cycle, which is all of the 16 GB/s, unless K and V of a head are kept on the chip.
- **Many registers:** 20% of the FPGA's, because every multiplier keeps four sums of 48 bits. Registers are not scarce here, but no other block comes close.

**The encoder as a whole:** 2.8 s for the matrices, 0.8 s for attention, 0.3 s for vector work and about 0.5 s for the conversion to INT8 (estimate) make 4.4 s, or 5.3 s with 20% for waiting. The 4 to 6 s stay.

The estimate for the complete hardware, with the measured numbers for the blocks. **Still an estimate:** the conversion to INT8, the order of work and most of the language part are not built.

| | LUTs | DSPs | Block RAMs | UltraRAMs |
| --- | --- | --- | --- | --- |
| Total | about 63,000 | about 780 | about 98 | about 33 |
| Share of the KR260 | 54% | 63% | 68% | 52% |

### The conversion to INT8, built and measured

2026-12-21. The fourth block for the image encoder in Clash ([`Converter.hs`](../haskell/src/OpenVLM/Converter.hs), described in [encoder.md](encoder.md#the-conversion-to-int8)). It converts S16.16 to INT8 with a scale
for every 64, 128 or 256 values. Placed alone on the FPGA of the KR260 with Vivado, without a board: `make hardware-size UNIT=converter`, about 3 minutes.

| | Converter of openllm-clash | **This unit** |
| --- | --- | --- |
| Scale for | a whole vector | every 64, 128 or 256 values |
| Pauses | stores the vector, then converts it: half of the time each | **none** |
| LUTs | 1,547 | **2,300** |
| Registers | 1,363 | 1,984 |
| DSPs | 8 | **8** |
| Memory | 2 UltraRAMs | **none** |
| Clock | 300 MHz, 0.06 ns to spare | **300 MHz met**, 0.24 ns to spare |

- **Bit-exact:** the simulated hardware gives the same results as the integers in Python: heads of 64 and 256, vectors of 1,024 to 9,216, zeros, the largest values, peaks around the places where the mantissa gets one bit
  more, and real values of layer 12; also all of them right after each other in both orders, and with pauses. All 61 hardware tests pass, 15 of them for this unit.
- **Ten faults added on purpose were caught.** An eleventh, clipping to -128 instead of -127, was not: no input can reach that value.
- **An error found by the tests:** the first version lost scales when a very short vector followed one of 9,216 values. A queue removed that limit.
- **Time (calculated from the cycles):** 10,240 values per patch and layer, so 0.25 s per picture at 250 MHz instead of the 0.5 s estimated.
- **Open for the language part:** this unit has no scale for a whole vector of 2,560 or 9,216 values, the format in which the language part was tested. It would get one for every 128 values there too. That should be at
  least as accurate, but **has not been tested**.

**The encoder as a whole:** 2.8 s for the matrices, 0.8 s for attention, 0.3 s for vector work and 0.25 s for this conversion make 4.2 s, or 5 s with 20% for waiting.

The estimate for the complete hardware. **Still an estimate:** the order of work and most of the language part are not built.

| | LUTs | DSPs | Block RAMs | UltraRAMs |
| --- | --- | --- | --- | --- |
| Total | about 64,000 | about 780 | about 98 | about 31 |
| Share of the KR260 | 55% | 63% | 68% | 48% |

### The order of work in the encoder, designed

2026-12-21. **A design on paper; not built.** [encoder-order.md](encoder-order.md) says which block works when, and where values wait between the blocks. Like openllm-clash, a sequencer, a short list of steps fixed in the hardware, runs
the blocks one after the other; the ARM processor only starts it. The cycles are those of the built blocks.

- **A layer has two halves.** Attention needs K and V of all 1,024 patches, so first Q, K and V are made for all 256 groups of four patches and written to DRAM; then each group goes through
  attention and the feed-forward network.
- **About 4 s per picture (calculated):** 157,696 cycles per group and layer, 3.9 s for the 24 layers, 0.08 s for start and end. Of these, the matrices take 2.7 s, attention 0.8 s, and 0.4 s go to the
  vector unit and the converter while the engine waits. The estimate was 4 to 6 s.
- **The memory is the limit,** not the blocks: weights are read again for each group, and K and V (2 MB) for each group too. The hidden state of all patches (4 MB) does not fit on the chip and stays in DRAM.
- **New memories on the chip:** a wide memory (2 UltraRAMs) and a hidden memory (4 block RAMs), which the language part has as well and can share, plus about 3 block RAMs. Control logic: 3,000 to 5,000 LUTs (estimate).
- **Left for later:** letting the vector unit work on the next group while the engine multiplies, which would save up to 0.4 s for a second wide memory.

### The order of work in the encoder, built and simulated

2026-12-22. The sequencer from [encoder-order.md](encoder-order.md) in Clash ([`Encoder/Layers.hs`](../haskell/src/OpenVLM/Vision/Layers.hs)). It drives the four blocks, reads weights, x, angles, Q, K and V from DRAM in
bursts of up to 64 beats, and writes x, Q, K, V and the scales of K and V back. The test gives it a simulated DRAM with real weights of the first layers and real patches, written by
[`python/encoder_memory.py`](../python/encoder_memory.py), and compares the whole memory afterwards with Python: `make hardware-test-layers`, about 15 minutes.

| Case | Result | Cycles (simulated) |
| --- | --- | --- |
| 1 layer, 4 patches | **bit-exact**: x, Q, K, V, scales | 135,525 |
| 1 layer, 4 patches, a memory that pauses (no beat 1 cycle in 7, no request 1 in 11, writes only 1 cycle in 5) | **bit-exact** | 154,242 |
| 1 layer, 8 patches (two groups) | **bit-exact** | 269,833 |
| 2 layers, 8 patches, a memory that pauses | **bit-exact** | 614,472 |

- **Time per group (measured in simulation):** one more group costs 134,300 cycles with attention over 8 patches. The table of the design gives about 125,000 for the same work, so the sequencer
  needs **about 7% more** than calculated, mostly the 100 cycles the memory takes at the start of each step. Applied to the whole encoder that gives **about 4.2 s per picture (estimate)**: attention
  over 1,024 patches was not simulated, because one layer of 1,024 patches would take hours at 600 cycles per second.
- **Six faults added on purpose were caught:** K and V written to each other's place, the wrong matrix exponent, a mean stored for the wrong patch and the scales of the wrong head all give wrong
  values; the two errors below, put back, make the sequencer hang.
- **Two errors found by the test, in the sequencer:** the counter of the pieces to read wrapped around after 128 cycles and read the step's data again, so later steps got stale beats; and the first
  group of a step could go to the vector unit twice.
- **An error found in the Python reference, not in the hardware:** with 8 patches, 2 heads of 16 differed by up to 5 units of 2^-16. The attention unit was right. Python computed its scales as
  `2.0 ** tensor` on the GPU, which is not always an exact power of two; a weight of exactly 422.5 then rounded down to 422 instead of up to 423. That happens only at the position with the highest
  score, whose exponential is exactly 1. `attend_all` now uses integers and shifts. The test vectors of the hardware were made on the CPU and were not affected; only those taken from the real
  model (layer 12) changed slightly. The earlier measurements of the encoder in integers were not repeated: the change is at most one unit in one weight per head, far below their errors.
- **Not measured:** the size on the FPGA. Placing it needs a top level with the DRAM ports; the estimate of 3,000 to 5,000 LUTs for the control stays an estimate.
- **The simulation is slow,** about 600 cycles per second in Clash. A picture is about a billion cycles; a whole encoder in simulation would need Verilator.

### The start and the end of the encoder, built and simulated

2026-12-22. The same sequencer now also runs the steps before the layers and after them, so it goes from the colours of the patches to the image vectors.

- **Start:** the colours of four patches come from DRAM as bytes from 0 to 255, twice, because both frames of a still picture are the same. They go straight into the engine's memories as
  c − 128, with the fixed scale of Python (32,897 / 2^6). The patch matrix (1,536 inputs, 13 beats per row) writes to the wide memory; the learned positions, prepared by the software,
  are added by the vector unit, and x goes to DRAM with its mean.
- **End:** four patches of a group, each through the LayerNorm of the merger, make one vector of 4,096 values in one lane of the engine. Four image vectors go through fc1, GELU and fc2
  at once; the 2,560 values of each are written from the wide memory to DRAM. If the last group of four is not full, only its image vectors are written.
- **Test** (`make hardware-test-layers`, two runs at once, about 21 minutes): the memory holds real weights, colours and positions, and no x; afterwards it is compared with Python as before,
  image vectors included.

| Case | Result | Cycles (simulated) |
| --- | --- | --- |
| Start and end, 16 patches (4 image vectors), no layers | **bit-exact**: x and image vectors | 317,858 |
| Whole encoder, 2 layers, 8 patches (2 image vectors), a memory that pauses | **bit-exact**: x, Q, K, V, scales, image vectors | 937,217 |

- **Time:** the start and end of 16 patches were calculated at about 305,000 cycles, and simulation took 4% more. For a whole picture, 256 groups at the start and 64 passes of the merger, that gives
  **about 0.08 s (estimate)**, as the design said. With the layers, **about 4.3 s per picture (estimate)**.
- **Three faults added on purpose,** checked with the first case: colours not shifted by 128, every image vector written into the same lane of the engine, the second copy of the colours
  one block too early. **All three were caught:** the first gives wrong x and wrong image vectors; the other two leave part of the engine's memory
  unwritten, and the simulation stops on values that were never defined (on the board they would be stale values).
- **Changed for this:** the lengths of the pieces read from DRAM needed one more bit (fc1 of the merger is 143,360 beats). The two cases of the layers alone are replaced by these two; together
  they still cover two layers in a row, a memory that pauses, all four lanes, and a last group of four that is not full.
- **Not measured:** the size on the FPGA.

### The whole encoder placed with Vivado

2026-12-22. The sequencer and its four blocks together (`make hardware-size UNIT=encoder`), placed and routed out of context for the KR260, as the blocks before. **Measured**, but only by
Vivado: nothing ran on a board.

| | LUTs | Registers | DSPs | Block RAM tiles | UltraRAMs |
| --- | --- | --- | --- | --- | --- |
| Whole encoder | 61,444 (52%) | 78,029 (33%) | 623 (50%) | 35.5 (25%) | 4 (6%) |
| of which matrix engine | 15,709 | | 276 | | |
| of which vector unit | 11,746 | | 33 | 4.5 | |
| of which attention | 9,725 | | 288 | 3 | 4 |
| of which converter | 6,053 | | 8 | | |
| **left for the sequencer, its memories and queues** | **18,211** | | 18 | 28 | |

- **The sequencer is far larger than estimated:** about 18,000 LUTs, against 3,000 to 5,000. The parts that are likely to cost most, from reading the code (not measured one by one):
  divisions and remainders by 17, 48 and 768 and by lengths that change from step to step; the angles of four patches (8,192 bits) and the scales of Q held in registers, read through
  wide selectors; and the address calculations of every write.
- **The vector unit and the converter are larger here than alone** (11,746 against 4,607 LUTs, and 6,053 against 2,300). Why is not known yet: Vivado may have moved logic of the sequencer into
  them, or they are built differently when their inputs are no longer constant registers. The total is the reliable number.
- **Speed: 161 MHz, below the 250 MHz planned.** The slowest path is in the sequencer, not in a block: the counter of INT8 results, through a multiplication that makes the DRAM address of a
  write, into the write queue, all in one cycle (21 levels). An extra register before the queue, and addresses counted up instead of multiplied, should remove it. At 161 MHz a picture would take
  about 6.7 s instead of 4.3 s (estimate).
- **For the whole chip** (estimate): the encoder leaves about 56,000 LUTs and 625 DSPs. The language part would share the engine, the wide memory and the hidden memory, and needs the state
  unit (7,526 LUTs) and its own control. Whether it all fits is not settled until the sequencer is smaller.
- To get through Clash, the engine, the vector unit and the attention are now marked OPAQUE (kept as their own modules), and Clash may unfold functions 100 times instead of 20 for this unit.
  The tests are unchanged and pass.

### The sequencer made smaller and faster: 250 MHz

2026-12-22. **Measured by Vivado** (placed and routed, out of context; no board). Each change was checked with the fast tests, and the last version with both long cases
(`make hardware-test-layers`). A new target, `make hardware-parts UNIT=encoder`, synthesises only (about 5 minutes) and counts the LUTs of the top module by the signal they compute;
it showed where the size came from.

| Change | LUTs | Fastest clock |
| --- | --- | --- |
| As first placed | 61,444 | 161 MHz |
| The angles of four patches in a small memory instead of 8,192 bits of registers; a register before the write queue; shifts instead of divisions by 256 or 1,024 | 42,271 | 169 MHz |
| Addresses of writes computed ahead in registers (they change only with the group) | 42,443 | 201 MHz |
| A register before the engine's memories | 42,735 | 206 MHz |
| The route of an incoming beat decided a cycle ahead; the rotation counts heads in its own bits instead of dividing by 17 | 42,631 | 187 MHz |
| Addresses of reads from registers too; lengths of reads as constants | 42,998 | 213 MHz |
| A register before the vector unit (it uses words straight from block RAM as addresses of its tables) | 43,357 | 227 MHz |
| The receiver keeps the length of its piece; counters instead of divisions by 768 and 48 | 43,006 | 231 MHz |
| The four possible next routes found side by side, one picked at the end | **43,028 (37%)** | **253 MHz** |

- **The angles were most of the excess:** about 14,500 LUTs went into writing and reading them as registers. In a memory they cost almost nothing.
- **Now:** 43,028 LUTs (37%), 617 DSPs (49%), 35.5 block RAM tiles (25%), 4 UltraRAMs (6%), at 250 MHz with a margin of only 0.05 ns. The four blocks take 35,582 LUTs; the sequencer
  with its memories and queues about **7,400 LUTs**, still more than the 3,000 to 5,000 estimated. The slowest path is now the sequencer's test of whether a step is finished (17 levels).
- **One step back:** the third change in the table made the clock slower, because the route then depended on the next step, whose logic is deep. The last change takes it from the present
  step instead: no beat can arrive in the first cycle of a step, because the step before ends only once all its own beats are in.
- **Cost in cycles: none to speak of.** The last two versions need 317,913 and 937,347 cycles in the two long cases, against 317,858 and 937,217 before all changes. The extra
  registers add a cycle at the start of each step and at a few hand-overs. The last version is **bit-exact** in both long cases too, with the same cycles.
- **So the estimate of about 4.3 s per picture at 250 MHz stands** (estimate, from simulated cycles; nothing ran on a board).
- **Machine note:** two Vivado runs at once (about 6 GB each) and the editor exhausted the 30 GB of this computer once. `make hardware-size UNIT=encoder MHZ=250` runs one.

### The language part with a scale for every 128 values

2026-12-22. **Measured** on the laptop (`make chip35-inputs`, on the GPU). The matrices of the language part of Qwen3.5-4B now take their 8-bit inputs as the engine of the
image encoder does: a scale for every 128 values instead of one for the whole vector. Everything else as in [the earlier test](#does-qwen35-4b-survive-small-numbers): the same 4-bit weights, the
state in 16 bits, Q, K and V and the KV cache with one scale per vector. Predictions along the 50 descriptions, against the unrounded model.

| Matrix inputs | Distance from the unrounded model | Same first choice |
| --- | --- | --- |
| One scale per vector | 0.1373 | 85.2% |
| One scale for every 128 values | **0.0945** | **87.5%** |

- **It passes the rule fixed before the run** (at most 0.01 more): the distance is 0.043 ± 0.005 *smaller*. A vector with a few large values no longer flattens all the others.
- **For the hardware:** the language part can use the encoder's matrix engine as it is. No second format of inputs is needed.
- **No new calibration is needed:** GPTQ records the inputs of the matrices unrounded, so the 4-bit weights are the same for either format. (Said wrongly at first in this entry.)
  Calibrating with rounded inputs would be another method; not tried.
- **Not done:** the 50 descriptions were not written and read again; the rule asked only for the distance. Q, K and V with a scale for every 128 values (half a head of 256) were not tried.
- **Made the standard, 2026-12-22,** decided by the user: `python/chip35.py` now rounds every matrix input with a scale for every 128 values, the two small matrices of the linear attention
  (`in_proj_a`, `in_proj_b`) included, which the first run above still gave one scale per vector. Measured again with these: distance **0.0946**, 0.043 ± 0.005 below one scale per vector, 87.5% the same first choice;
  `make chip35-inputs`, 2 minutes.

### A whole picture, simulated with Verilator

2026-12-22. The Verilog that Clash generates for the whole encoder (`encoder_simulation`: the sequencer and its four blocks, without registers on the ports) runs in Verilator, with a C++
test bench ([`tools/encoder-simulator.cpp`](../tools/encoder-simulator.cpp)) whose memory behaves as the one of the Haskell test: reads answer 100 cycles after their burst, one beat of
64 bytes per cycle, writes become visible 60 cycles after they are accepted.

| Case | Result | Cycles | Time to simulate |
| --- | --- | --- | --- |
| Start and end, 16 patches | **bit-exact**, the same cycles as in Clash | 317,913 | under 1 s |
| 2 layers, 8 patches, a memory that pauses | **bit-exact**, the same cycles as in Clash | 937,347 | 2 s |
| **A whole picture: 1,024 patches, 24 layers, 256 image vectors** | **bit-exact**: x, Q, K, V of the last layer, all image vectors | **1,018,914,723** | 45 min |

- **4.08 s per picture at 250 MHz (simulated cycles).** The calculation from the blocks gave 3.96 s, so the sequencer and the memory's delays add only 3%. The 4.3 s estimated before
  extrapolated the 7% of two groups of 8 patches; with 1,024 patches the delays at the start of each step weigh less.
- **Attention over 1,024 patches is now simulated,** not extrapolated.
- **Verilator runs about 380,000 cycles per second,** 600 times faster than the simulation in Clash. `make hardware-simulate` runs the two small cases in seconds; `make hardware-picture` a whole
  picture.
- **Still assumed, not measured:** a memory that always delivers 16 GB/s after 100 cycles. On the board, the ARM processor shares the memory, and its real delays are not known. The whole picture
  was run without pauses only.

### More timing margin at 250 MHz

2026-12-22. The encoder placed at 253 MHz, but with only 0.05 ns to spare at 250 MHz: any change elsewhere could break it. Each change below was checked in Verilator (bit-exact on the
two small cases), with `make hardware-test` (61 of 61), and placed once with Vivado at 250 MHz (`make hardware-size UNIT=encoder MHZ=250`). All figures are measured by Vivado after
placement and routing, not on a board.

| Change | Slack at 250 MHz | Fastest clock | LUTs | Worst path after it |
| --- | --- | --- | --- | --- |
| Before (commit d47c71f) | +0.05 ns | 253 MHz | 43,028 | the end of a step, 17 levels |
| The end of a step decided from registers (`finishedLate`, `beginningLate`) | −0.130 ns | 242 MHz | 43,344 | the step state to the engine's multipliers |
| The engine's row setting in a register; the reader's next piece found a cycle ahead; a register between the packing of Q, K, V and their address | +0.014 ns | 251 MHz | 43,526 | one weight register of the value sum to 64 multipliers, 3.35 ns of wire |
| That weight register copied, one copy for every 16 multipliers (`max_fanout`) | +0.075 ns | 255 MHz | 42,862 | the step state, compared with `Attending`, choosing 5,120 bits of the engine's vectors |
| That choice made by a one-bit register, copied too | **+0.097 ns** | **256 MHz** | **42,585** | spread out: the end of a step, the reader, the value sum, all about +0.1 ns |

- **What changed for the calculation: nothing.** The results are bit-exact; the two small cases take 17 and 66 cycles more (317,930 and 937,413), from the end of a step decided a cycle
  later. For a whole picture this adds a few thousand cycles to about 1,019 million (estimate, the whole picture was not simulated again).
- **The engine's row setting must not change while a row is in progress,** and no beat comes in the first cycle of a step, so a register in front of it changes nothing.
- **The margin is small still.** +0.1 ns is about the difference between two placements of the same design. The worst paths are now in several places, each about +0.1 ns: the next
  gains need one register more on each, for a few hundred LUTs. Placement with the language part's blocks around it, on the board, may differ.
- DSPs: 617, block RAMs: 43, as before.

### Do the image encoder and the language part fit on the KR260 together?

2026-12-22. **A check on paper.** The image encoder and the blocks of openllm-clash are measured by Vivado, each placed alone; the new blocks of Qwen3.5-4B other than the state
unit, the merged blocks and the multiplexers are estimates. Nothing of the combined design was built.

**Two separate halves do not fit.**

| | LUTs | DSPs | Block RAM tiles | UltraRAMs | Source |
| --- | --- | --- | --- | --- | --- |
| Image encoder | 43,809 | 617 | 35.5 | 4 | measured, [above](#more-timing-margin-at-250-mhz) (LUTs counted by block, as below; 42,585 as cells) |
| Language part: openllm-clash with four positions per pass | 38,272 | 601 | 68 | 12 | measured there |
| Language part: wider vectors, heads of 256 | 4,000 | 10 | 15 | 4 | estimate, [above](#how-large-would-the-hardware-for-qwen35-4b-be) |
| Language part: state unit | 7,526 | 136 | 2 | 16 | measured, [above](#the-state-unit-built-and-measured) |
| Language part: convolution, gates, image vectors as input | 6,500 | 24 | 8 | 1 | estimate |
| **Total** | **about 100,000 (85%)** | **about 1,390 (111%)** | **about 129 (89%)** | **37 (58%)** | |
| Comfortable (AMD's UltraFast guide, quoted from memory) | 70% | 80% | 80% | 80% | |

**The two halves never work at the same time,** and they are made of the same kinds of blocks. Measured, each placed alone:

| Block | In the encoder | In openllm-clash | Can it serve both? |
| --- | --- | --- | --- |
| Matrix engine, four positions, 4-bit weights | 15,455 LUTs, 276 DSPs | 11,011 LUTs, 272 DSPs, 58 block RAMs | Yes. Both have a scale for every 128 inputs since 2026-12-22; the encoder's adds a bias and heads of 64 |
| Attention | 9,998 LUTs, 288 DSPs | 9,015 LUTs, 277 DSPs | Yes. The encoder's was built for heads of 64 and of 256; the language part also needs its causal limit and the KV cache order |
| Conversion to INT8 | 3,980 LUTs, 8 DSPs | 1,547 LUTs, 8 DSPs | Yes, the encoder's handles blocks of 64, 128 and 256 |
| Vector unit | 6,391 LUTs, 33 DSPs (LayerNorm, GELU) | 3,239 LUTs, 29 DSPs (RMSNorm, SiLU) | One unit with all four operations, perhaps 3,000 to 4,000 LUTs more than the larger one |
| Sequencer and buffers | 8,000 LUTs, 12 DSPs, 28 block RAMs | the rest of its 38,272 | No: two sequencers, one after the other |

**Shared design (estimate):** the language part as above (about 56,300 LUTs, 771 DSPs, 93 block RAMs, 33 UltraRAMs), plus what only the encoder needs: its sequencer and buffers,
LayerNorm and GELU in the vector unit, the bias in the engine, and multiplexers in front of the shared blocks.

| | LUTs | DSPs | Block RAM tiles | UltraRAMs |
| --- | --- | --- | --- | --- |
| Language part of Qwen3.5-4B | 56,300 | 771 | 93 | 33 |
| Encoder's sequencer and buffers | 8,000 | 12 | 28 | 0 |
| LayerNorm and GELU in the vector unit; bias in the engine | 5,000 | 10 | 0 | 0 |
| Multiplexers in front of the shared blocks | 2,000 | 0 | 0 | 0 |
| **Total** | **about 71,000 (61%)** | **about 790 (64%)** | **about 121 (84%)** | **33 (52%)** |

- **With the engine, the attention and the converter shared, it fits** in LUTs and DSPs, under the comfortable levels. Sharing costs no time: the encoder finishes before the language
  part begins.
- **Block RAM is the tight one,** at about 84%. The encoder's buffers (28 tiles, mostly the memory of the results of four patches) could move to UltraRAM, of which half is free, or reuse
  the vector memories of the language part while it waits.
- **Sharing only the engine is not enough:** with the attention twice, the DSPs come to about 1,080 (87%).
- **The board needs a little more:** the connection to the ARM processor and the memory (in openllm-clash: about 2,400 LUTs), and room for probes while testing.
- **Not yet known:** whether 250 MHz holds at 61% of the LUTs. The encoder alone at 36% only just reaches it; a larger design spreads wider.
- **Least certain figures:** the merged vector unit and the new blocks of Qwen3.5-4B other than the state unit; and whether the weight groups of the language part (in openllm-clash)
  match the encoder's 32.

### The language part in integers

2026-12-22. The language part of Qwen3.5-4B in the integer arithmetic of the planned hardware ([language.md](language.md),
[`python/language.py`](../python/language.py), `make chip35-language`, 13 minutes on the laptop's GPU). Before, [`chip35.py`](../python/chip35.py) rounded
the weights and the values that enter the matrices and the state, but kept norms, gates, the short convolution and the functions in floating point.
Now every step is in integers. Both get the same image vectors, from the simulated 8-bit encoder. Measured on the 50 scenes, against the unrounded model
(as in the tests before: Qwen3.5-4B with 8-bit weights by bitsandbytes):

| | Distance from the unrounded model | Same first choice |
| --- | --- | --- |
| Simulated as before (chip35.py) | 0.0946 | |
| **Integers** | **0.0862**, that is −0.0084 ± 0.0019 | 87.9% |

- **It passes** the rule fixed before the run (at most +0.01), with room to spare. **No value overflows.**
- **Slightly better than the simulation.** Probably because the simulation keeps the values between the steps in bfloat16 (8 bits of mantissa),
  where the integers keep S16.16. Not checked further.
- **Two mistakes found on the way,** each on the first two scenes before the run on all 50:
  - The results of the state unit are small, a few thousandths on average, and the gated norm behind scales them up again. In S16.16 they kept only
    a few significant bits: +0.063 on two scenes. They now come with 8 more fraction bits, at no cost in hardware: +0.042.
  - A mistake in my reciprocal square root for the factors of the state unit: the leading bit was one place too high, so the table was read at the wrong
    place. Found by computing each new step exactly in turn (`ARGS="--exact factors"`), which gave +0.006. Fixed: +0.0035 on two scenes.
- **New rules, for the hardware:** tables for SiLU, sigmoid and softplus, like the GELU table of the encoder; the norms of 2,560 values with the trick
  of the encoder; the short convolution with 16-bit weights; the factors of the state unit from integers. All in [language.md](language.md).
- **Not checked:** descriptions read by a person or by Claude (only the distance is measured); the integer encoder and the integer language part
  together; the extra layer that Qwen3.5 has for guessing several words at once, which is not used.

### One design for both halves

2026-12-22. **On paper:** [design.md](design.md). The encoder and the language part take turns on one set of calculating blocks, each with its own sequencer.

- **The blocks built for the encoder serve the language part with small changes:** the matrix engine with none; attention with a last position for
  causal attention; the conversion with the sums of the squares for the state unit; the vector unit with one table for four functions and a product of
  two vectors. Two small blocks are new: the short convolution and the gates. The state unit is built.
- **Attention runs in rounds of the four query heads that share one K and V head, for one position,** so the four queries of a round share one last
  position. Reading K and V four times per pass costs about 2.5 ms per pass (estimate), next to about 140 ms for the weights.
- **The norms of 2,560 values will be told 2,048,** a size the vector unit of openllm-clash already has. `language.py` uses 4,096 today and has to be
  run again on the 50 scenes once the vector unit is built. Done: [it passes](#the-vector-unit-for-both-halves-built-and-measured), with SiLU in finer steps.
- **Memory: about 2.4 GB for both halves (estimate),** more than the 2 GB that openllm-clash leaves to the chip. Linux has to keep to about 1.5 GB of
  the 4 GB. Not tried on a board.
- **Order of the work:** vector unit; attention and conversion; convolution and gates; the language sequencer, one layer of each kind and then all,
  bit-exact against `language.py`; both halves in Verilator; Vivado; then the memory ports of openllm-clash and the board.

### The vector unit for both halves, built and measured

2026-12-22. The vector unit of the encoder grown for the language part ([`Curves.hs`](../haskell/src/OpenVLM/Vision/Curves.hs),
[`VectorUnit.hs`](https://github.com/chris-ch/openvlm-clash/blob/6ab5a13/haskell/src/OpenVLM/Vision/VectorUnit.hs), as it was then; today [`haskell/src/OpenVLM/VectorUnit.hs`](../haskell/src/OpenVLM/VectorUnit.hs)): one table for GELU, SiLU, sigmoid and softplus; the product of a curve and a
second vector (SiLU(gate) times up, attention times sigmoid(gate)); the norms of 128 and 256 values. The norm of 2,560 values is done by the vector
unit of openllm-clash, used as a library: it has the sizes 128, 256, 512 and 2,048, so it is told 2,048 and the weights of the norm make up for the
difference. The larger small constant for the results of the state unit comes in as one more measured group of four values; the library is not changed.

**Choice of the table, measured on the 50 scenes** with `python/language.py` and its variants (limit: at most +0.01 against the simulation, 0.0946):

| Steps of the table | Norms of 2,560 told | Distance from the unrounded model | Against the simulation |
| --- | --- | --- | --- |
| all 1/32 | 4,096 (a size the library does not have) | 0.0859 | −0.0086 |
| all 1/32 | 2,048 | 0.0994 | +0.0048 |
| all 1/16 | 2,048 | 0.1048 | +0.0102, fails |
| all 1/16 | 4,096 | 0.1055 | +0.0109, fails |
| **SiLU 1/32, sigmoid and softplus 1/16** | **2,048** | **0.0966** | **+0.0020 ± 0.0021**, 87.5% same first choice |

- **The chosen one passes, and nothing overflows.** Run again with `make chip35-language`: the same 0.0966.
- **SiLU is the function that needs the finer steps;** sigmoid and softplus do not. SiLU then takes 1,024 entries of the table, the others 512 each:
  2,560 entries in all.
- **Not explained:** with steps of 1/32 everywhere, telling 4,096 scores 0.0135 better than telling 2,048, although on two scenes the norms told
  2,048 are closer to the exact norm (largest error 0.0146 against 0.0428). The difference is about six times the spread between scenes. One guess,
  not checked: the reference is itself rounded. It does not matter for the choice, since 2,048 passes.
- **Bit-exact against Python:** 72 of 72 tests (`make hardware-test`), 11 of them new: every step of the four tables, the products, the norms of
  2,560, 256 and 128 values, the last with 8 more fraction bits at two scales. The image encoder in Verilator is unchanged: the same memory as Python,
  317,930 and 937,413 cycles.
- **Vivado, the vector unit alone** (`make hardware-size UNIT=encoder_vector_unit MHZ=250`): **287 MHz** (slack +0.51 ns at 250 MHz), 5,354 LUTs,
  49 DSPs, 10.5 block RAMs. Before, for the encoder only: 300 MHz, 4,607 LUTs, 33 DSPs, 4.5 block RAMs. The product of 32 by 32 bits is split into
  two halves; in one cycle it reached only 223 MHz.
- **Not yet:** the sequencer of the language part does not use these operations yet, so nothing of the language part runs in hardware so far.

### Causal attention and the sums of the squares, built and tested

2026-12-22. Step 2 of the [plan](plan.md#what-remains-before-the-real-board): what attention and the conversion need for the language part.

- **Attention needs no change.** The design planned a last position for each round, so that later positions are left out. It is not needed:
  the sequencer sends K and V only up to the position of the round. The unit already takes any number of positions for heads of 256; only
  heads of 64 need a multiple of four. **Tested bit-exact** against `attend_all(causal=True)` of [`language.py`](../python/language.py): nine
  rounds with 1 to 41 positions, back to back and from a memory that stalls, with a key at position 30 that wins once it is there
  (`haskell/test/vectors/language-attention.txt`). No hardware changed, so no new Vivado run.
- **The conversion gives the sum of the squares of each block** of INT8 values, 2 cycles after the last values of the block: |q|² and |k|² of each
  head of 128, for the gates. At most 256 × 127², 22 bits. **Tested bit-exact** against `(q * q).sum(-1)` in `factors` of `language.py`, and against
  the squares of the INT8 values of all the encoder's cases (`haskell/test/vectors/language-converter.txt`).
- **Vivado, the converter alone** (`make hardware-size UNIT=converter MHZ=250`): **279 MHz** (slack +0.42 ns at 250 MHz), 2,559 LUTs, 8 DSPs, no block
  RAM. Before: 300 MHz, 2,300 LUTs, 8 DSPs.
- **Checks:** 76 of 76 tests (`make hardware-test`); the image encoder in Verilator still has the same memory as Python, 317,930 and 937,413 cycles.
- **Time of a round (calculated, not measured):** the four queries of one position read K and V of all positions before it. That was in the estimate
  of [one design](#one-design-for-both-halves) already, about 2.5 ms per pass.

### The short convolution and the gates, built and measured

2026-12-22. Step 3 of the [plan](plan.md#what-remains-before-the-real-board): the two blocks that only the language part needs.

- **The short convolution** ([`Convolution.hs`](../haskell/src/OpenVLM/Language/Convolution.hs)): four channels per cycle, each value and the three
  before it times four 16-bit weights of its channel, shifted back to S16.16. The three values before come with the value: they belong to the
  state of the layer, which the sequencer keeps (step 4). 8,192 channels: 2,048 cycles per position.
- **The gates** ([`Gates.hs`](../haskell/src/OpenVLM/Language/Gates.hs)): one head per cycle, 30 cycles from input to result. From beta and the speed
  (the sigmoid, the bias and softplus are steps of the vector unit), the rate of the head, the scale of V and the sums of the squares of q and k, it
  makes everything the state unit takes: the decay by the exponential of openllm-clash, used as a library, and the factors a, b, n, each product
  rounded back to 17 bits. |q| and |k| come from a new table of the reciprocal square root, 512 entries, made from the same formula as in Python.
- **Bit-exact against `language.py`** (`haskell/test/vectors/language-blocks.txt`), one input per cycle and with pauses: 512 channels with the
  largest values and weights; 768 heads with rates and biases across the range of the real model (rates 0.0147 to 74.6: their exponents are 9 to 22,
  so the shift only goes right), beta 0 and 1, decay 0 and 1, heads without length. For this the convolution and the gates in `language.py` became
  methods of their own, used both by the model and by the tests; 2 scenes give the same distance as before, 0.0954.
- **Vivado, each block alone** (`make hardware-size UNIT=convolution|gates MHZ=250`):

| Block | Fastest clock | LUTs | DSPs | Block RAM tiles | Estimate on paper |
| --- | --- | --- | --- | --- | --- |
| Short convolution | 346 MHz | 1,196 | 32 | 0 | about 2,000 LUTs, 16 DSPs |
| Gates | 274 MHz | 1,709 | 12 | 2 | a few multipliers |

- **Twice the DSPs of the estimate for the convolution:** a 32-bit value times a 16-bit weight is too wide for one DSP, so each of the 16 products takes
  two. Two channels per cycle would halve that and cost about 2,000 cycles more per position: not decided.
- **The fit check again (estimate):** it counted 6,500 LUTs, 24 DSPs and 8 block RAMs for the convolution, the gates and the image vectors as input;
  the two blocks measure 2,905 LUTs, 44 DSPs and 2 block RAMs. With the vector unit (16 DSPs more where 10 were counted), the shared design comes to
  about 816 DSPs, 65% instead of 64%, still under the comfortable 80%.
- **Checks:** 80 of 80 tests (`make hardware-test`), no warnings.

### The order of work in the language part, designed

2026-12-22. **On paper:** [language-order.md](language-order.md), the first part of step 4. Times are estimates from the cycles of the built blocks.

- **A pass reads all weights once for up to four positions:** about 1.9 GB, at least 119 ms. With the state unit, attention and the vector work,
  **about 143 ms for four positions and 133 ms for one;** the word table adds 21 ms when a next word is wanted.
- **One picture: about 27 s** (estimate): the encoder 4.1 s (measured in simulation), a prompt of about 300 positions 10.7 s, an answer of about
  80 words 12.3 s. Within the 24 to 29 s estimated before.
- **No guessing at first (agreed):** the state of the linear layers cannot take back a wrong guess without being saved after each position. So the
  answer goes one word per pass.
- **A wide memory of 10 UltraRAMs (agreed),** for gate and up of four positions side by side; with the history of the convolution, 11 UltraRAMs more
  than counted, about 44 of 64 (69%) in the shared design (estimate).

### The memory of a small language part, for the test of its sequencer

2026-12-22. Part a of step 4: [`python/language_memory.py`](../python/language_memory.py) (`make chip35-language-memory`, a few minutes on the
GPU) writes the memory of the planned board with the real weights of the first four layers (three linear, one normal), six words of a short
text, and what the memory holds after a first pass of positions 0 to 3 and a second of positions 4 and 5: x, the state of each linear layer, the
history of its convolution, K and V of the normal layer. 249 MB each, in `data/results/language-memory/`. The layout is in
[language-order.md](language-order.md#how-the-memory-is-laid-out).

- **Measured:** no value overflows; positions 0 to 3 come out the same whether the run has four positions or six, so the second pass can be
  checked on its own.
- **A linear layer has 966,669 beats of weights, a normal one 917,857:** 3% more than counted for the time of a pass, because each row also
  carries its scales. The estimate of about 27 s per picture changes by less than half a second.
- `language.py` keeps the state, the history and K and V only when asked (`capture`), so the run on the 50 scenes is unchanged.

### The frame of a pass and the MLP of the language sequencer, bit-exact

2026-12-22. Part b of step 4: [`Language/Layers.hs`](../haskell/src/OpenVLM/Language/Layers.hs) runs one pass of up to four positions
through the layers: it reads x from the memory, then per layer the norm, gate and up, SiLU(gate) x up, down and the sum back into x, and
writes x back at the end. It finds each layer's weights by its type (a normal layer every fourth). The memory reading and writing that the
encoder's sequencer used is now shared ([`Memory.hs`](../haskell/src/OpenVLM/Memory.hs)), and so is the model of the memory in the tests.

- **Measured, in Clash simulation** (`make hardware-test-language`): with the real weights of the first four layers, each running only its
  MLP (`make chip35-language-memory ARGS=--only-mlp`), x after a pass of positions 0 to 3, and after a second pass of positions 4 and 5, is
  the same bit for bit as Python's. The test memory pauses on purpose.
- **Cycles in that test:** 2,900,083 for the pass of four positions, 2,859,363 for the pass of two, about 720,000 per layer for 602,624
  beats of MLP weights. The pauses of the test memory are included, so this is not the time on the board; it does show that the number of
  positions barely changes the time, as planned: the weights are read once per pass.
- **Unchanged by the shared memory code:** the 80 fast tests, the encoder's two slow tests (317,930 and 937,413 cycles) and the whole
  picture in Verilator, still the same as Python.
- The test reads two images of 249 MB in Haskell and takes 85 minutes; it is run only on demand.

### The normal attention layer in the language sequencer, bit-exact

2026-12-22. Part c of step 4: [`Language/Layers.hs`](../haskell/src/OpenVLM/Language/Layers.hs) now runs a normal attention layer before its
MLP, in the order of [language-order.md](language-order.md#one-normal-attention-layer):

- RMSNorm, then q (with its gate), k and v through the engine into the wide memory; the norms of the 16 heads of Q and the 4 of K go back
  into the wide memory; the first 64 values of each head are rotated, and every head goes to INT8 with a scale of its own.
- Q goes straight into the engine memories, arranged so that lane h holds query head h of each round (the four query heads that share
  one head of K and V); K and V go to DRAM behind the positions before, with their scales. Nothing waits for Q in DRAM.
- After the writes are visible, each round reads K and V of the positions up to its own, as the attention unit expects; its results go to
  the second half of the wide memory, and then times sigmoid(gate) to INT8, o, plus x into the hidden memory, and the MLP.
- The start setting gains the first layer, the room of K and V (`context`, a multiple of 32), and the addresses of the angles, K, V
  and their scales. The scales of K and V of one head wait in small memories of 32 beats: at most 1,024 positions for now.

- **Measured, in Clash simulation** (`make hardware-test-language MATCH="normal attention"`): layer 3 alone with its real weights
  (`make chip35-language-memory ARGS=--normal`, 60 MB), two passes (positions 0 to 3, then 4 and 5, which look back at 0 to 3 in DRAM):
  x, K, V and their scales are the same bit for bit as Python's, the first time it ran. The test memory pauses on purpose.
- **Cycles in that test:** 1,131,788 for four positions, 1,103,013 for two, for 917,857 beats of weights: again the time hardly depends on
  the number of positions. Pauses included, so not the time on the board.
- The 80 fast tests still pass. The case of four layers that are only their MLP no longer applies: layer 3 is now a real attention layer,
  so the sequencer writes K and V where the MLP-only memory expects none (2026-12-23, it fails for that reason). It is replaced by the four
  layers whole, below.

### The linear attention layer in the language sequencer, bit-exact

2026-12-23. Part d of step 4: [`Language/Layers.hs`](../haskell/src/OpenVLM/Language/Layers.hs) now runs a linear attention layer before
its MLP, in the order of [language-order.md](language-order.md):

- RMSNorm, then qkv, z, a and b through the engine. The short convolution reads the three positions before the pass (the history, from
  DRAM) and those of the pass, then SiLU; the new history goes back to DRAM while the first position is convolved. Each head of q, k and
  v goes to INT8, with the sums of the squares of q and k, and the scale of v.
- sigmoid(b) and softplus(a + bias) in the vector unit, then the gates block gives the factors of each head and position.
- The 32 tables go through the state unit one after the other: while one table is in the unit, the next is loaded from DRAM with its
  inputs, and the one before is fetched and written back, its row exponents and lengths too. A short last command frees the bank of the
  last table for fetching.
- The norm of each head of the results (with the extra constant), times SiLU(z), to INT8, out, plus x, and the MLP.
- The start setting gains the addresses of the state and of the history.

- **Measured, in Clash simulation** (`make hardware-test-language MATCH="linear attention"`): layer 0 alone with its real weights
  (`make chip35-language-memory ARGS=--linear`, 64 MB), two passes: x, the 32 tables of the state and the history are the same bit for bit
  as Python's.
- **Cycles in that test:** 1,329,258 for four positions, 1,255,248 for two, for 966,669 beats of weights. Pauses included.
- **One mistake on the way:** the first run gave a wrong state. The test now keeps the memory it found when a part differs
  (`temp/`). Python's state unit given q in place of k reproduced that state exactly, which pointed to the reading of the engine
  memories: the blocks of k, q and v were taken one cycle late, counting the delay of the block RAM twice. The rest of the path
  (gates, factors, loading and writing back the state) was right already.
- **After part d,** the normal layer alone again gives the same results and cycles, and the 80 fast tests pass. The four layers whole
  (`make chip35-language-memory`, 249 MB; `MATCH="four layers"`), run again on 2026-12-23: x, K and V, the state and the history the
  same as Python's after both passes; 5,119,548 and 4,868,763 cycles; 7.5 hours in Clash.

### The word table and the 20 best words in the language sequencer, bit-exact

2026-12-23. Part e of step 4: after the last layer, when the start setting gives a number of words above 0,
[`Language/Layers.hs`](../haskell/src/OpenVLM/Language/Layers.hs) runs three more steps:

- it reads the exponent of the word table, the final norm and x of the positions of the pass;
- RMSNorm to INT8;
- the word table through the engine, in pieces of 8,192 rows. It has the same format as the other matrices: 4 bits, a scale per 32, 22 beats
  per row. The results are rescaled to 8 fraction bits and saturated to 24 bits, as in openllm-clash.
- Each position's results go to openllm-clash's `Candidates` block, used as a library. It keeps the 20 best words, best first; of two equal
  values, the first row wins.

- **Measured, in Clash simulation** (`make hardware-test-language MATCH="normal attention"`): layer 3 alone with its real weights, and the
  first 16,384 rows of the real word table (out of 248,320), two passes. For each position, the 20 words and their values are the same as
  Python's (`best-first.txt`, `best-second.txt`), as are x and K/V.
- **Cycles in that test:** 1,561,275 for four positions and 1,528,528 for two, pauses of the memory included. The word table adds 429,487
  and 425,515 of them, for 360,448 beats: about 1.2 cycles per beat.
- **Estimated:** the whole table (5.46 million beats) would take about 6.5 million cycles per pass, or 26 ms at 250 MHz.

### The whole language part in Verilator, on one scene

2026-12-23. Part f of step 4. Clash writes the language part as Verilog (`language_simulation`, 9 minutes), Verilator compiles it
(`make hardware-language-simulator`), and [`tools/language-simulator.cpp`](../tools/language-simulator.cpp) runs it with the memory
of the tests in Haskell. Passes follow each other without a reset, as on the board. After each pass with the word table, the test bench
compares the 20 best words of each position; at the end, the memory.

- **The small cases** (`make hardware-language-simulate`): the normal layer with 16,384 rows of the word table, the linear layer, and the
  four layers, two passes each, with a memory that pauses: memory and words the same as Python's, and the **same cycles as the tests in
  Clash, to the cycle** (1,561,275 and 1,528,528; 1,329,258 and 1,255,248). Verilator runs about 270,000 cycles per second: the four
  layers take 36 s, against 3 to 4 hours in Clash.
- **A whole scene** (`make chip35-language-memory ARGS="--scene 0"`, then `make hardware-language-scene`): scene 0 of the 50, all 32
  layers, the whole word table, 2.34 GB of memory. The prompt has 287 positions (4 words, the 256 image vectors, the question); it goes in
  72 passes of up to four positions, the word table only in the last. Then 4 words of the answer, one pass each, with the word table. The
  words of the answer are those of the scene, so that a difference cannot carry on. The memory does not pause: one beat per cycle.
- **Measured:** one pass of four positions through the 32 layers takes **35.7 to 35.9 million cycles** (143 ms at 250 MHz), as estimated
  on paper (36 million). A pass with the word table takes about 4.4 million cycles more for four positions.
- **One mistake found:** in the first run, the first pass was right and everything after it differed. The write queue shared by both
  sequencers lost writes: of two writes in one cycle the second waited in a register, which emptied only in a cycle without a first write,
  and a second write that came before then was dropped. Writing back a state table makes a first write in every cycle and a second (the
  exponents and lengths of 32 rows) every 32 rows, so three of its four beats of exponents were lost. In the tests the memory pauses, the
  queue fills, writing back stops now and then, and the register emptied. Found with a small case that showed it in 28 s (`ARGS="--scene 0
  --positions 8 --layers 1"`: layer 0 alone, the first 8 positions of the scene). Now both writes go into the queue in the same cycle, into
  two memories that take turns. The small cases give the same results and cycles as before. The encoder, which shares the queue, stays
  bit-exact in Verilator (`make hardware-simulate`), with 317,930 and 937,413 cycles in its two cases, against 317,913 and 937,347.
- **The scene passes** (2026-12-24, after the fix): after each of the 73 passes with the word table, the 20 best words are those of
  Python, and after the last pass the whole memory (x, K and V, states, histories) is the same, to the bit. 2,733 million cycles in all,
  9,540 s in Verilator (286,000 cycles per second). The first words chosen at the last 7 positions (284 to 290) are 248069, 271, 32,
  48776, 4088, 4088, 3017.
- **Measured time in cycles at 250 MHz:** the prompt of this scene, 287 positions, takes 2,581 million cycles (**10.3 s**); each word of
  the answer, a pass of one position with the word table, takes 38.05 million cycles (**152 ms**). With the encoder (4.08 s) and an
  answer of about 78 words, a picture takes **about 26 s** (estimate from the measured cycles; on paper 27 s). Not measured on a board:
  there, the memory may be slower than one beat per cycle.

## Both halves on one set of blocks

2026-12-24. Step 5 of the plan. How the two sequencers share the calculating blocks, decided while building it:

- **The four large blocks are shared:** the matrix engine, the attention unit, the conversion to INT8 and the vector unit, in
  [`Blocks.hs`](../haskell/src/OpenVLM/Blocks.hs). Each sequencer gives one record of their inputs per cycle and takes one record of
  their outputs; with its own blocks it is as before (`layers`), and the tests do not change.
- **Each sequencer keeps its own reader and write queue:** they are small. A multiplexer chooses whose bursts and writes go to the
  memory, and the other sequencer sees no beats and no accepted bursts.
- **The choice is the language sequencer's step:** while it is not idle, it has the blocks and the memory; otherwise the encoder. It
  comes from a register and changes only between two steps, when no beat is on its way. A start of one half while the other works is
  ignored. ([`Chip.hs`](../haskell/src/OpenVLM/Chip.hs))
- **The image vectors go straight into x:** an encoder image vector and one position of x of the language part are both 160 beats of
  S16.16. The software gives the encoder, as the place of its vectors, x at the first position of the picture (position 4 in the
  scenes). Nothing is copied.
- **The reference in Python:** `make chip35-language-memory ARGS="--scene 0 --picture"` runs the integer encoder of `encoder.py` on the
  picture of scene 0 and gives its image vectors, as they are, to the integer language part. Before, the language part's tests took
  the vectors of the simulated 8-bit encoder, rounded to S16.16.

**The language part alone through Vivado** (part a, `make hardware-size UNIT=language MHZ=250`, 70 minutes). Measured, placed and
routed alone for the KR260, with a register on every port:

| | Measured | On the device | Estimated on 2026-12-22 |
| --- | --- | --- | --- |
| LUTs | 67,450 | 58% | 56,300 |
| Registers | 97,933 | 42% | |
| DSPs | 811 | 65% | 771 |
| Block RAM tiles | 108.5 | 75% | 93 |
| UltraRAMs | 44 | 69% | 33 |
| Fastest clock | **180 MHz** (slack −1.568 ns at 250 MHz, 13,440 endpoints too slow) | | 250 MHz wanted |

- **Larger than estimated,** by a fifth in LUTs and block RAM, and a third in UltraRAM. Adding the encoder's sequencer and buffers as
  estimated (8,000 LUTs, 28 block RAM tiles), the chip would need about 64% of the LUTs and **about 95% of the block RAM**: too
  much. Part e measures it.
- **Too slow:** the worst path goes from the history of the short convolution, read from UltraRAM, through the sum of the convolution and
  its saturation, into the register in front of the vector unit: 13 logic levels in one cycle. Alone, the convolution reached 346 MHz,
  with registers around it. The report of openllm-clash's script lists only the 5 worst paths, so a script of our own
  ([`tools/synth-paths.tcl`](../tools/synth-paths.tcl), `make hardware-paths`) groups all the failing paths by signal.

**The whole chip through Vivado** (part e, `make hardware-paths UNIT=chip MHZ=250`, 2 h 30 min: 9 minutes of Clash, the rest
Vivado). Measured, no board. **It is placed, but it cannot be routed:** after 2 h 12 min of routing, 7,933 signals still had no
wire of their own ("5,948 node overlaps"), so there is no timing report and no list of slow paths. What the log shows:

| | After synthesis | On the device | Language part alone |
| --- | --- | --- | --- |
| LUTs for logic (LUT1 to LUT6, before packing) | 88,828 | | |
| Registers | 111,812 | 48% | 97,933 |
| DSPs | 823 | 66% | 811 |
| Block RAM tiles | 135.5 | **94%** | 108.5 |
| UltraRAMs | 44 | 69% | 44 |

- **Block RAM is short:** synthesis asked for 291 halves of tiles where 288 exist, and moved the rest into LUTs ("Resources of type
  BRAM have been overutilized"). This matches the estimate of about 95%.
- **The wires are full in one area** (tiles X5 to X36, Y191 to Y235): routing used 62% of the vertical and 66% of the horizontal
  wires of the device, and the router measured congestion level 6 of 8 there; above 5, Vivado warns that routing may fail. The
  signals that fought for the same wires are registers of the attention unit (`valueBlock`, `attending`, a register Vivado had
  copied 44 times to drive its many loads), the sums of the tile products of the engine, and a wide multiplexer of 768 bits.
  Which of these matters most is not known yet: an estimate from a few names, not a measurement.
- **Before routing, the timing was the same as for the language part alone:** −1.568 ns after placement, so the same slow path
  through the short convolution (180 MHz).
- **The script lost the placement:** it saves the design only after routing. It now saves it after placement too, so a failed
  routing still leaves a design to study.

**A picture through the whole chip in Verilator** (part d, `make hardware-chip-picture`, 5 hours on this computer, the chip
before the shared store). Measured in simulation, no board: scene 0, its picture of 1,024 patches through the 24 layers of the
encoder, whose image vectors go straight into x, then the 32 layers of the language part on the prompt and the answer.

| | Cycles | At 250 MHz (estimate) | At 180 MHz (estimate) |
| --- | --- | --- | --- |
| Encoder, 1,024 patches and 24 layers | 1,018,977,197 | 4.1 s | 5.7 s |
| Language part, 76 passes: 287 positions of prompt and 4 words of answer | 2,733,218,614 | 10.9 s | 15.2 s |
| **The whole picture** | **3,752,195,811** | **15.0 s** | **20.8 s** |

- **Bit-exact:** the image vectors in x are the same as those of `encoder.py`, and after the last pass the memory of both halves
  and the 20 best words of every answer position are the same as Python's. The chosen words are 32, 11012, 4088, 1752 and 3017,
  as in Python.
- **Each word of the answer costs 38 million cycles,** 0.15 s at 250 MHz (estimate): an answer of 50 words would add about 7.5 s.
- **The time on a board will be longer:** these cycles assume the memory answers as the simulation's does. The real delays of the
  memory shared with the ARM processor are not known until the board runs.

**Where the wires are full** (the same run, the placement kept by the new script; measured by Vivado after placement):

- **The full area is the engine's,** a column on the left of the device where the block RAMs are all used. Half of the logic
  there is the engine's, a third to a half belongs to no block (the sequencers and the multiplexer between them), a tenth is the
  sum of the values of the attention unit.
- **Each half had its own store of the engine's INT8 inputs,** with the same layout: 8 memories of 512 bits, 32 blocks deep for
  the encoder (in LUTs, about 6,300 of them) and 72 for the language part (56 block RAM tiles). Both fed the engine through a
  multiplexer of 4,096 bits next to it.
- **After placement,** 86,628 LUTs (74%), of which 9,784 as memory; 111,775 registers (48%); 135.5 block RAM tiles (94%).
  The attention's sum of values holds 43,901 registers, as designed (four sums of 48 bits for 4 × 64 multipliers). The
  converter takes 10,226 LUTs here against 2,559 alone: not explained yet.

**The store of the engine's inputs is shared** (2026-12-24): one store in the shared blocks
([`Blocks.hs`](../haskell/src/OpenVLM/Blocks.hs)), 72 blocks deep; the encoder uses the first 32. The sequencers give the place to
read, the vector to write and, for Q times K, which half of a block, one cycle earlier as before, so the timing is the same. The
language part reads the store also for the inputs of the state unit. Checked: `make hardware-test` (80 of 80, no warnings), and
on the Verilog with Verilator the encoder cases (317,930 and 937,413 cycles) and the language cases normal, linear and four layers
(1,561,275 and 1,528,528; 1,329,258 and 1,255,248; 5,119,548 and 4,868,763 cycles): the same memory and words as Python's,
in the same number of cycles. Expected (estimate): about 6,000 LUTs and the multiplexer of 4,096 bits fewer; block RAM the same.

**The whole chip through Vivado, second try: placed and routed** (part e, `make hardware-paths UNIT=chip MHZ=250`, 1 h 45 min,
with the shared store). Measured, no board; out of context, with a register on every port:

| | Measured | On the device | First try, after placement |
| --- | --- | --- | --- |
| LUTs | 80,319 | 69% | 86,628 |
| of which as memory | 7,416 | | 9,784 |
| Registers | 107,148 | 46% | 111,775 |
| DSPs | 823 | 66% | 823 |
| Block RAM tiles | 135.5 | **94%** | 135.5 |
| UltraRAMs | 44 | 69% | 44 |
| Fastest clock | **165 MHz** (slack −2.045 ns at 250 MHz, 54,855 endpoints too slow) | | |

- **It fits and it routes:** sharing the store took 6,300 LUTs away, as expected, and that was enough. Block RAM is unchanged and
  nearly full.
- **165 MHz gives about 23 s for the picture of scene 0** (3,752 million cycles; an estimate, the board's memory is not
  simulated). Still within the 2-minute target, and within the half minute of the README.
- **Where the slow paths start** (failing endpoints grouped by the register they start from): the step registers of the two
  sequencers, `state`, 20,860; the write queue, 4,077; the control of the attention's sum of values, 6,558; the inputs of the
  state unit, 2,502. The step register is decoded in the same cycle by many blocks, among them the inputs of 6,044 DSPs of the
  engine: decoding it a cycle ahead, as the engine's row already is, is the usual remedy.
- **The worst path** (−2.045 ns, 14 logic levels) starts at an UltraRAM read with no register after it, as in the language part
  alone: the read takes a large part of the cycle, and the logic after it the rest.

**Towards a faster clock, first round** (2026-12-24). Four changes, each exact: the same values in the same cycles.

- **The step decoded ahead:** what many blocks need from the step (whether a sequencer works, which beats go to the engine,
  whether the converter's vectors go to the engine) comes from a register of its own, loaded from the step's next value
  (`stepRegister`). The chip's multiplexers take `working` from each sequencer, a register that Vivado copies.
- **The engine's mode of the beat before** in a register that Vivado copies (it chooses between more than 4,096 bits): the row
  does not change right after a beat.
- **A beat for a route that takes every beat** no longer waits for `taken'`, which depends on many blocks.
- **The control of the attention's rings of sums, and the loading of the state unit's inputs,** each in one register.

Checked: `make hardware-test` (80 of 80, no warnings); in Verilator the encoder cases, the language cases normal, linear and four
layers, and the small picture on the chip: the same memory and words as Python's, in the same cycles as before.

Measured by Vivado (`make hardware-paths UNIT=chip MHZ=250`, placed and routed, no board):

| | Before | After |
| --- | --- | --- |
| Fastest clock | 165 MHz | **179 MHz** |
| Slack at 250 MHz | −2.045 ns | −1.602 ns |
| Endpoints too slow | 54,855 | 30,520 |
| Sum of their slack | −30,969 ns | −10,037 ns |
| LUTs | 80,319 | 79,630 |

- **About 21 s for the picture of scene 0** at 179 MHz (estimate, from the cycles in simulation).
- **The worst path is still the read of the wide memory** (UltraRAM, no register after it) through the bias addition into the
  register in front of the vector unit, 12 logic levels.
- **Many paths with 0 or 1 logic level miss by about 1.2 ns:** their time is wire, from one side of a full device to the other.
  250 MHz looks out of reach without fewer, shorter wires; 200 MHz may be within reach (an estimate).

**Towards a faster clock, second round** (2026-12-24). Aim: a picture in less than 20 s, so at least 188 MHz; 200 MHz if possible.

- **A register after each read of the feeders' memories** (the wide memory, x, the weights of the norms, the angles, the history
  and weights of the convolution), in both halves. Vivado can place it in the UltraRAM's own output register. What is read does
  not change; the vector unit receives each group one cycle later, so the inputs of the groups that are not memories (the step,
  the means, the biases) are delayed by one register too.
- Checked before: a norm waits at least 6 cycles before it looks at `ready`, and every measurement has at least 33 groups, so
  the first group has long reached the unit; the write queue holds 64 and stops issuing at 24, with one write per 16 groups.

Checked: `make hardware-test` (80 of 80, no warnings); in Verilator the same memory and words as Python's, a little later:

| Case | Cycles before | After |
| --- | --- | --- |
| Encoder, ends | 317,930 | 317,956 |
| Encoder, whole | 937,413 | 937,483 |
| Language, normal | 3,089,803 | 3,089,960 |
| Language, linear | 2,584,506 | 2,584,741 |
| Language, four layers | 9,988,311 | 9,989,151 |
| Small picture on the chip | 102,326,014 | 102,337,253 (+0.011%) |

Measured by Vivado at 200 MHz (`make hardware-paths UNIT=chip MHZ=200`): **185 MHz** (slack −0.418 ns), 85,611 LUTs. The
register went into the UltraRAM, as hoped, but the choices of bank and source, the saturating addition of the bias and the last
choice still took the whole cycle: 10 logic levels behind the UltraRAM's 1.0 ns. Next came many paths with 0 or 1 level from
the register of the beats that arrive from DRAM (`incoming`): one register, read by about 20 blocks all over the device, 5.2 ns
of wire alone.

Three more changes:

- **The language part's groups in two cycles:** the choices in the first, the bias of the gates added in the second (a biased
  group carries its bias in `other` meanwhile). One more cycle for each group, the same reasoning as above.
- **The register of the arriving beat may be copied** (`max_fanout` 4), in the wrapper that measures the chip (`chipTop`) and
  not in the chip itself. A first try put one more register into the chip: wrong, because a beat stays on offer until a
  sequencer takes it, so the delayed copy was taken twice. The small picture stopped at cycle 616 ("a beat taken that was not
  there"). On the board, the interface to the memory will have its own registers.
- **More effort from Vivado** (`tools/synth-paths.tcl`): placement with `ExtraTimingOpt`, physical optimisation and routing
  with `AggressiveExplore`, and one more physical optimisation after routing while a path fails.

Checked: `make hardware-test` (80 of 80, no warnings); in Verilator the language cases (3,090,113, 2,584,956 and 9,989,931
cycles) and the small picture on the chip (102,346,762 cycles, +0.020% on the first round): the same memory and words as Python's.

Measured by Vivado, placed and routed (no board):

| | First round | Second round |
| --- | --- | --- |
| Fastest clock | 179 MHz | **201 MHz** |
| Slack at 200 MHz | (−1.602 ns at 250 MHz) | **+0.025 ns**, hold +0.021 ns, no path fails |
| LUTs | 79,630 (68%) | 78,907 (67%) |
| Registers | | 112,222 (48%) |
| Block RAM, UltraRAM, DSPs | 94%, 69%, 66% | the same |

- **A picture in about 18.8 s at 200 MHz** (estimate: the 3,752 million cycles of scene 0, plus 0.02%). The aim of less than
  20 s is met; 250 MHz is not pursued further.
- The margin is thin (25 ps): a different placement, or the ports of the board, may lose it. 200 MHz is the target of the board's
  chip from now on.

## The chip for the board

2026-12-24 and 25, step 6 of the plan. The chip with the four memory ports and the register bus of openllm-clash, used as a
library (`OpenLLM.Board.MemoryPorts`, `OpenLLM.Board.RegisterBus`), and our own registers (`OpenVLM.Board.Registers`, map in
`OpenVLM.Board.RegisterMap`, described in [board.md](board.md)). `make bitstream` builds it with openllm-clash's
`tools/board.tcl`, unchanged: the block design with the ARM processor, then Vivado up to the bitstream.

- **Checked:** `make hardware-test`, 84 of 84 with four new tests of the registers (identification, settings read back, a start
  taken once, the finished bit and its interrupt, the language part's own start, candidates read and an empty one), no warnings.
  The registers drive a stand-in for the chip in these tests; the chip with the memory ports together is not simulated yet.
- **One Verilog file:** that script reads a single file, Clash writes one per block. `make bitstream` now joins them, the top first.
- **A mistake of mine, the wrong clock:** the first complete run was asked for 300 MHz, not 200, because the `MHZ` of
  `make hardware-size` (`300 250`) reached `make bitstream`. Stopped after three hours in routing. The Makefile now gives
  `bitstream` (200) and `hardware-paths` (250) their own default unless `MHZ` is given on the command line.

Measured by Vivado at 200 MHz, `Performance_Explore` (openllm-clash's strategy):

| | Chip alone (routed) | Board, after placing |
| --- | --- | --- |
| LUTs | 78,907 (67%) | 87,003 (74%) |
| Registers | 112,222 (48%) | 113,351 (48%) |
| Logic tiles (CLBs) used | | 14,541 of 14,640 (99.3%) |
| Slack after placing | | +0.008 ns |

- **Timing is met after placing, the wires are not:** routing failed after 1 h 54 min, with 2 signals not routed and 1 place used
  twice. Vivado rated the congestion level 6, where from 5 on it "can reduce routability" ("CLB routing congestion").
- **A strategy that spreads the logic made it worse** (`Congestion_SpreadLogic_high`, through the new `make bitstream-again`, which
  keeps the synthesis): 1,323 signals not routed, 898 places used twice.
- **Where the extra LUTs are** (`make hardware-parts`, after synthesis only): 87,019 for the board, 81,020 for the chip alone.
  The 6,000 more are mostly in the memory ports (`splitter`, `packer`, `output`, `spare`, a few hundred LUTs each) and in
  reading the candidates. For comparison, openllm-clash measured its own memory ports and registers at about 1,840 LUTs, with one
  smaller model. Registers' controls are not the cause: 2,728 sets, 4,470 places for a register unused (2%).
- **The placing of the first run, the router's mode for crowded logic** (`AlternateCLBRouting`): again 2 signals not routed,
  1 place used twice, after 1 h 52 min. Three small signals in one crowded spot: a weight constant (`smallConstants`), one bit of
  the hidden vector's beats (`hiddenBeats`), one register of the vector unit.
- **Routing only those three again**, everything else kept: done in 7 seconds, but the slack is then −4.799 ns, with 17,058
  endpoints failing. Under congestion the router had given up on timing everywhere. The worst paths start at the memory ports'
  register of the arriving beat (`output`) and cross the device on up to 9.45 ns of wire, without logic: detours around the
  crowded spot. After placing, the same paths met 200 MHz.
- **No easy room in the small memories:** the chip keeps 7,678 LUTs of memory in logic, mostly buffers of 32 entries of 512 or
  602 bits (the beats, and the writes with their mask and address). In block RAM or UltraRAM each would take 9 of them.
- **Two more strategies side by side** (`make bitstream-again`, which now runs several and keeps the best one that routes):
  `Performance_ExploreWithRemap` and `Congestion_SpreadLogic_low`.
  - `Congestion_SpreadLogic_low`: slack +0.028 ns after placing, then 9 signals not routed.
  - `Performance_ExploreWithRemap`: **routed completely**, the first time, but slack −2.489 ns at 200 MHz (about 134 MHz), 7,291
    endpoints failing. In the worst paths 90 to 95% of the delay is wire (6.3 to 6.8 ns, against 0.4 to 0.7 ns of logic): from
    a state register of the attention block to its buffers, and from the language sequencer to the addresses of its block RAM.
    The device is too full for short wires at 200 MHz (99.6% of the logic tiles in use).
- **Conclusion for now:** with the memory ports, the chip does not route at 200 MHz with any of five strategies.
- **Decided by the user:** the board's chip at about 165 MHz, about 23 s per picture (estimate), rather than a day or more of
  design work to use fewer wires (for example the 512-bit beat from DRAM, which reaches about 20 blocks). That work stays for
  later, when a real board can be measured.
- **Only some clocks exist:** the processor makes the chip's clock from its IOPLL, about 1,000 MHz, divided by a whole number.
  Measured in Vivado: asking for 165 or 166 MHz gives 142.86 MHz (÷7), asking for 166.67, 167 or 170 gives 166.665 MHz (÷6), and
  200 gives 199.998 (÷5). So `make bitstream MHZ=167`, for about 22.5 s per picture (estimate: 3,752 million cycles).

Measured by Vivado, `make bitstream MHZ=167`, openllm-clash's `Performance_Explore`, 2026-12-25 (about 1 h for Vivado):

| | Board, 166.665 MHz |
| --- | --- |
| Slack | **+0.041 ns**, hold +0.010 ns, 0 endpoints failing |
| Slack after placing | +0.515 ns |
| Routing | 38 min, no overlaps (against 1 h 54 min and a failure at 200 MHz) |
| LUTs | 86,809 (74%) |
| Registers | 112,500 (48%) |
| Logic tiles used | 14,552 (99.4%) |
| Block RAM, UltraRAM, DSPs | 135.5 (94%), 44 (69%), 823 (66%) |
| Power | 4.6 W (Vivado's estimate, no real activity) |

- **Step 6 is done at 166.7 MHz**, not 200: `temp/board/openvlm.bit` and `openvlm.xsa`. Worst path: from a state register of the
  language sequencer through 6 levels into a DSP that computes places.
- **About 22.5 s per picture** (estimate), within the user's limit of about 23 s.
- **Not checked:** the chip and the memory ports simulated together; anything on a real board.

## The software on the ARM processor

2026-12-25, step 7 of the plan.

### The memory of the board is two windows, not one

Found while planning the software. The KR260's 4 GB are two windows of 2 GB in the processor's address map: `DDR_LOW` at 0x0 and
`DDR_HIGH` at 0x8_0000_0000, as the block design itself reports (`RESULT address /model/m0_axi/SEG_ps_HP0_DDR_LOW: 0x0, 0x80000000`
and `..._DDR_HIGH: 0x800000000, 0x800000000`). They do not follow each other.

- **The plan did not see it:** design.md says the chip's area of about 2.4 GB "starts in the lower half", as if it went on into the
  upper one. It cannot: whatever does not fit into one window has to be in the other, at an address far away.
- **The language part alone needs about 2.3 GB (estimate):** 1.95 GB for the weights of its 32 layers, 0.35 GB for the word table.
  So no layout of the memory puts the chip into one window.
- **The chip and openllm-clash's memory ports know one area:** the Image register gives its start, and an address of 26 bits counts
  beats from there, 4 GB at most. From 0x8_0000_0000 it cannot reach the lower window.
- **A way out (proposal, not decided):** the layers' weights (1.95 GB) alone in the upper window, everything else (word table,
  encoder, x, K and V, states: about 0.55 GB) in the lower one, with Linux kept below. It needs addresses that reach both windows,
  in the memory ports of openllm-clash or in front of them, and bursts that never cross from one window into the other. A
  question for the user, because it touches the sister project.
- **The simulations are not affected:** their memory is one piece. The software keeps the place of each part of the memory in one
  table, so that it can follow whatever is decided.

### The whole board in simulation

- **A board simulator** (`tools/board-simulator.cpp`, `make hardware-board-simulator`): the design `board` in Verilator, with four
  AXI ports to a memory that answers 100 cycles late, and the register commands of openllm-clash's simulator (put, get, wait),
  plus load and save of memory. Our own, because openllm-clash's waits at most 60 million cycles (the encoder needs about 1,019
  million) and has no way to write memory, which our software needs between passes.
- **It found a mistake at the first read:** openllm-clash's memory ports keep a burst within one page of 4 KiB (64 beats), but our
  sequencers' bursts of up to 64 beats start anywhere. The simulator stopped at cycle 70 ("wrong burst"). Fixed in our board, not
  in the sister project: `pageCutter` (in `OpenVLM.Board`) cuts a burst where a page ends, into one or two pieces; the beats come
  back in the same order. Its test: eight bursts, among them ones that cross a page, become 13 pieces that each stay in one page and
  bring the same beats in order, each burst accepted once. `make hardware-test`: 85 of 85, no warnings.
- **Then the small picture case went through bit-exact** (`make board-check`, driven by `host/check.py` through the registers, as the
  software on the board would): the same image vectors, words and memory as Python's.

| Small picture case (1 language layer, encoder without layers, 264 positions) | Chip alone, simple memory | Whole board |
| --- | --- | --- |
| Encoder | 20,263,693 cycles | 21,502,847 (+6%) |
| All | 102,346,762 | 113,566,408 (+11%) |

- The extra cycles come from the memory ports and the simulated AXI memory; with 32 layers each pass reads far more beats in a row,
  so the share should be smaller (not measured yet). Simulation speed: 284,000 cycles per second.
- This closes the risk "the chip and the memory ports were never simulated together", for one memory that answers 100 cycles late.
  `--random` (pauses at random) was not run then; *run on 2026-12-31, see [below](#the-board-with-a-memory-that-pauses-at-random).*

### The software in host/

Python with uv, its own project, so that it runs on the board without the model library (numpy, Pillow, tokenizers, jinja2).

- `chip.py`: the registers and the memory, on the real board (`/dev/mem`) or simulated; the settings, a run of each half, the 20
  best words. A test checks every address and bit against `RegisterMap.hs` and the fields of both settings against the Haskell.
- `prompt.py`: the question through the model's chat template, the image word widened to 256 positions, and the places (time, row,
  column) of every position. **The same 287 words and the same places as the model library's processor** for the first two scenes.
- `picture.py`: the JPEG turned and resized as on the PC (Pillow 13, bicubic, 512 by 512), cut into 1,024 patches of 768 bytes.
  **The same bytes as in the memory of the whole encoder** that the PC wrote for scene 0.
- `memory.py`: x of each word from its 4-bit row of the word table (as `Language.embed`), the angles of each position in numpy (as
  `Language.rotation` on the GPU), and the empty state. **The same beats as the memory of scene 0** for all 291 positions of x and of
  the angles, the state and the colours.
- `describe.py`: writes all that, runs the encoder, the prompt in passes of four, then one pass per word, always the best of the 20,
  until the stop word; text, or JSON with `--json`. A test with a stand-in board checks the order of passes and of the writes.
- `python/board_memory.py` (`make board-memory`): the memory before the first picture, 2.54 GB, room for 416 positions (the prompt
  and up to 129 words). A test checks that it holds the same weights, word table, encoder weights, learned positions and angles as
  the memory of scene 0, and nothing that belongs to a picture.
- `make host-test`: 15 tests, all pass.
- **From a JPEG to a description, on the simulated board** (`make describe-board IMAGE=data/images/street-1.jpg`, 6 h 11 min
  here, 2026-12-25): the picture of scene 0 through all 24 layers of the encoder and all 32 of the language part, in the memory of
  `make board-memory`, driven only through the registers by `host/describe.py`:

  > A quiet railroad crossing at Martin Annis Crossing is shown, with a paved walkway leading to the tracks and a signpost
  > displaying the crossing name. The scene is set in an urban environment with tall apartment buildings visible in the background,
  > surrounded by bare trees and fallen leaves on the ground.

  - Right about the picture: the crossing, its sign "Martin Annis Crossing", the walkway, the tall buildings, the bare trees and
    the leaves.
  - **The first two words are those of Python's integers** ("A", then " quiet": rows 32 and 11012, the first choices of
    `language_memory.py` at positions 286 and 287). After that Python's run followed the words of the scene, not its own choices,
    so the rest has no reference in Python yet.
  - **58 words, 38.5 s of chip time at 166.7 MHz** (measured in simulation: the chip's cycle counters, divided by the clock).
- **A correction of mine: a picture takes about 38 s, not 22.5 s.** The 3,752 million cycles behind "22.5 s per picture" (and
  "18.8 s" at 200 MHz) were the picture up to its first words: the prompt and four words of answer. A description of 58 words
  adds about 45 million cycles per word (0.27 s at 166.7 MHz, estimate from the total). The user accepted 166.7 MHz on the figure
  of 23 s; at 200 MHz this description would take about 32 s (estimate).
- **A mistake of mine:** Clash, Verilator and `board_memory.py` run side by side took more than the 30 GB of the PC and stopped
  VS Code. `board_memory.py` loaded the whole model in float32 (16 GB) and joined 2.5 GB in memory; it now loads only the image
  encoder and writes the file in two parts. Heavy jobs run one after the other from now on.

## The two windows of memory, in our board

2026-12-25, solved here and not in openllm-clash, whose memory ports are used as they are (see
[the problem](#the-memory-of-the-board-is-two-windows-not-one)).

- **The way out chosen:** the chip still counts beats from 0 to the end of the memory image. In front of openllm-clash's memory
  ports, `windows` (in `OpenVLM.Board`) sends a piece of a burst below the Window register to the upper window (its page base
  from the new Upper register) and the rest to the lower window, moved down by Window beats (page base from Image). The language
  layers' weights, which come first in the image (1.955 GB, 30,542,912 beats, measured from `make board-memory`), fill the upper
  window. Everything else (about 0.59 GB) goes to the lower window at 0x5800_0000 (640 MB of room). Linux has to stay below it.
- **Bursts never cross the border:** `pageCutter` also cuts there. Writes go to the lower window only (the weights are never
  written); a write offered while a weights read is offered waits one turn, because openllm-clash's ports take one page base at a time.
- **Registers:** Window at 0x020, Upper at 0x024, Version 2. `host/chip.py` has `Places`, the same mapping in software, for loading,
  saving and writing memory on the board (two `mmap`s of /dev/mem) and in the simulator (two windows, physical addresses).
- **The simulator found a second mistake at cycle 78:** in the small case the border is beat 966,669, not a multiple of 64, so
  the lower window's pages did not line up with the chip's: a piece crossed a physical page. Fixed in `pageCutter` (pages in the
  lower window count from its start), with a test. The real memory image's border is a multiple of 64, but the chip no longer
  depends on that.
- **Checked:** `make hardware-test` 91 of 91, no warnings (new: a burst cut at the border, a page of the lower window, the three
  cases of `windows`, the registers read back); `make host-test` 16 of 16 (new: `Places`).
- **Measured, `make board-check`, two windows (upper at 0x8_0000_0000, lower at 0x5800_0000):** the small picture case is the same as
  Python's again, image vectors, words and memory. Encoder 21,486,335 cycles, all 113,549,462 (one window before: 21,502,847 and
  113,566,408; the pieces are cut a little differently), in 403 s.
- **Not checked yet:** a whole description with two windows (6 hours of simulation; the chip's work does not change, only where
  the memory is); a real board. *`--random` was run on 2026-12-31, see [below](#the-board-with-a-memory-that-pauses-at-random).*
- **The bitstream built again** (`make bitstream`, 1 h 40 min, of which 1 h 8 min routing against 38 min before), measured by
  Vivado: 166.665 MHz met, slack +0.035 ns (before +0.041), hold +0.010 ns; 83,993 LUTs (72%, before 86,809: placement varies
  from run to run, and the cutter and windows are small), 112,693 registers, block RAM, UltraRAM and DSPs unchanged (135.5, 44,
  823); 4.4 W, Vivado's estimate. The address map reports both windows for all four ports, as the design needs:
  DDR_LOW 0x0 (2 GB) and DDR_HIGH 0x8_0000_0000 (2 GB). `temp/board/openvlm.bit` is now the board's design with both windows.

## Both halves in integers, together

2026-12-25, step 8 of the plan, `make chip35-together` ([`python/descriptions.py`](../python/descriptions.py)). Until now each half was
checked in integers with the other in floating point: the integer encoder with the simulated language part, the integer language part
with the image vectors of the simulated 8-bit encoder. Here the integer encoder's image vectors go into the integer language part as
they are, as on the board.

- **Limit, fixed before the run** (the same as for each half): at most +0.01 of distance from the unrounded model, against the integer
  language part with the simulated encoder's vectors (0.0862 on 2026-12-22), and nothing overflows.
- **Descriptions, to be read:** the integer model now also writes a whole description of each scene, word after word as the board
  does: the prompt at once, then one position per word, each layer keeping its K and V, the history of its convolution and its
  states (`Language.forward` with memories); each word the best of the word table as the Candidates block gives it. Scene 0 is the
  street picture that the simulated board described: both have to give the same 58 words.

**Measured on the laptop's GPU**, 50 scenes, against the unrounded model; the same integer language part each time, only the image
vectors change:

| Image vectors from | Distance | Same first choice | More |
| --- | --- | --- | --- |
| Simulated encoder, 8-bit weights (as language.py measured it) | 0.0966 | 87.5% | |
| Simulated encoder, the chip's 4-bit weights | 0.1099 | 86.9% | +0.0133 ± 0.0028 against 8 bits |
| **Integer encoder, as on the board** | **0.1126** | 86.6% | **+0.0027 ± 0.0027 against its 4-bit simulation**; +0.0160 ± 0.0034 against 8 bits |

- **The limit as I first wrote it is not met:** +0.0160 against the 8-bit encoder, more than +0.01. **But that comparison was the
  wrong one,** and I say so after the run: it counts the 4-bit weights of the encoder, which were measured (+0.020 ± 0.007) and
  accepted on 2026-12-21, and which cost +0.0133 here. **The integer arithmetic itself adds +0.0027 ± 0.0027: it passes,** and
  nothing overflows in either half. The same as for the encoder alone on 2026-12-21 (−0.006 ± 0.005): within chance.
- **The baseline is 0.0966, not 0.0862:** the language part was changed after 2026-12-22 (norms of 2,560 told 2,048, the tables of
  SiLU, sigmoid and softplus), and 0.0966 is what `make chip35-language` gives since. Measured again here: the same.
- **Scene 0, word after word: exactly the 58 words of the simulated board** (`make describe-board`, 2026-12-25). So the Python
  integers, the chip in Verilator, the memory ports and the software in host/ agree on a whole description, and the memory kept
  between words in `Language.forward` is right. Nothing overflows.
- **The 50 descriptions** (`data/results/descriptions-integers.jsonl`, 1 h for all, of which 10 minutes for the first words):
  fluent and on the picture; all ended by themselves, 66 words on average, 93 at most. Read against the simulated chip's
  descriptions (`scenes-qwen3.5-4b-chip.jsonl`), and checked on the pictures where they differ. Mistakes of the same kind on both sides,
  in small details and digits, not counted:
  - worse here: street-2 reads the tram number as 365 (it is 306); machine-5 says the needle is near zero (it is at about 11,000
    psi); damage-2 adds a tree that the car crashed into, and a motorcycle, neither in the picture;
  - better here: damage-1 sees the crushed front of the car, which the simulation called "in good condition";
  - four descriptions begin with a space: the first word chosen has one. The software on the board can remove it.
- **Not checked:** a judgement of the mistakes, counted and shuffled, as for the 4-bit encoder; that was the test of the formats, and
  the integers change them by less than chance.

## Reconfiguring the FPGA between the two halves: the estimate

2026-12-25, step 9 of the plan. **An estimate, nothing built:** from the cycles measured in simulation and the sizes measured by
Vivado. The idea: one bitstream for the encoder, one for the language part, the FPGA loaded with the right one before each half,
so that each half has the whole device.

**Where the 38.5 s of the street picture go** (measured in total on the simulated board, 6,417 million cycles; split with the
chip's picture run of 2026-12-24 and the memory ports' +6% and +11% of `make board-check`, so the parts are estimates):

| Part | Passes | Cycles | At 166.7 MHz |
| --- | --- | --- | --- |
| Encoder | 1 | about 1,080 million | 6.5 s |
| Prompt, 287 positions, 4 per pass | 72 | about 2,870 million (40 million per pass) | 17.2 s |
| Answer, 58 words, 1 per pass | 58 | about 2,450 million (42 million per pass) | 14.7 s |

- **The language part waits for its weights:** a pass reads all 1.955 GB (30.5 million beats of 64 bytes), and the four memory
  ports bring one beat per cycle. So a pass costs the same for 1 or 4 positions, and only two things make it shorter: a faster
  clock (more beats per second), or more positions per pass (fewer passes).
- **What reconfiguring frees, and what it does not:** the four large blocks are already shared by both halves. A language-only
  bitstream drops only the encoder's sequencer and its stores: measured alone, the language part takes 58% of the LUTs, 75% of the
  block RAM and 65% of the DSPs, against 74%, 94% and 66% for the board. Room, but not a second chip.

**Three cases** (estimates; times per picture of 58 words, like the street picture):

| | Encoder | Prompt | Answer | Reconfiguring | **Total** |
| --- | --- | --- | --- | --- | --- |
| Today, one bitstream at 166.7 MHz | 6.5 s | 17.2 s | 14.7 s | | **38.5 s** (measured) |
| A. Two bitstreams, the encoder at 200 MHz, the language part still 166.7 | 5.4 s | 17.2 s | 14.7 s | about 0.4 s | **about 37.7 s** |
| B. As A, and the language part at 200 MHz too | 5.4 s | 14.3 s | 12.3 s | about 0.4 s | **about 32.4 s** |
| C. As B, and 8 positions per pass of the prompt | 5.4 s | 7.2 s | 12.3 s | about 0.4 s | **about 25.3 s** |

- **Only 166.7 and 200 MHz exist** between 143 and 250 (the processor's clock divided by a whole number). The encoder alone
  placed at 253 MHz, so 200 is likely for it. The language part alone placed at only 180 MHz (its short convolution): **case B
  needs that path made faster first**, then less full a device should help routing at 200 (not tried).
- **Reconfiguring costs time twice per picture:** a bitstream is 7.8 MB (measured: `temp/board/openvlm.bit`), which Linux loads in
  perhaps 0.1 to 0.2 s each time (estimate, to be measured on the board). With several pictures at once it
  could be twice per group instead.
- **The words of the answer barely change:** one pass per word, by decision, because guessing stays in software. Only the clock
  helps them, and at 200 MHz the memory has to deliver 12.8 GB/s; the board's DDR4 gives 19.2 GB/s at most, shared with the ARM
  processor, and nobody has measured what is really left.
- **Case C is a large step of hardware:** twice the engine's multipliers (about +12,000 LUTs and +276 DSPs, to 87% of them) and
  twice its memories for the positions of a pass, which do not fit into the block RAM (108.5 + 58 of 144 tiles) and would have to
  move to UltraRAM (20 free); attention and the state unit for 8 positions too. Its 7.2 s assume a pass of 8 positions still costs 40 million cycles,
  because the weights dominate. 16 positions do not fit at all.
- **What decides:** the real memory speed on the board. If the memory cannot deliver 12.8 GB/s, B and C lose most of their gain.

## Keeping Linux out of the chip's memory

2026-12-25. Asked by the user. **Not tried on a board.**

- **The kernel option `mem=1408M`**, as openllm-clash does with `mem=2047M`: Linux uses the memory from the lowest address up to
  1,408 MB, which is exactly 0x5800_0000, where the chip's lower part starts; everything above, in both windows, stays free.
  One line in `/etc/default/flash-kernel` instead of a changed device tree. 1.4 GB is left to Linux: enough for Ubuntu Server and
  host/ (estimate), not for a desktop.
- **`./openvlm setup` / `./openvlm undo` on the board** (`board/setup.sh`; first written as `make board-setup`, see [the guide](board-setup.md)): adds or removes the option, runs `flash-kernel` and checks that the
  option reached the boot script; refuses another `mem=` (for instance openllm-clash's) without changing anything.
- **A safety check:** `Board` reads `/proc/iomem` and stops before touching memory that Linux uses.
- **Checked:** `make host-test`, 21 of 21: the script on copies of the settings with a stand-in for `flash-kernel` (added once,
  taken away, two refusals), and the check on made-up `/proc/iomem` files (the limit active; all of the lower window; the upper
  window in use; addresses hidden without root).
- **Unknown until the board:** whether Ubuntu for the Kria boards reserves memory above 1,408 MB for itself (for instance for its
  graphics), which would make the board complain at start.

## The guide for the board, and its package

2026-12-25. Asked by the user: the same kind of guide as openllm-clash's, [board-setup.md](board-setup.md). **Not tried on a board.**

- **`make board-package`** (`tools/package-board.sh`) collects 3.4 GB in `temp/kr260/openvlm`: the chip as Linux's FPGA manager
  loads it (`bootgen`), an overlay (`board/overlay.dts`) that sets the clock to the 166,664,993 Hz Vivado reported and the memory
  ports to 128 bits (FABRIC_WIDTH 0 in our `psu_init.tcl`, the same as openllm-clash's), the software of host/, the memory
  image, the tokenizer, the street picture with its licence, the small case of `make board-check`, and Python's packages for
  the board (aarch64, Python 3.12). Built once here: the overlay read back shows the clock and the bitstream's name.
- **`./openvlm` on the board** (`board/openvlm`): setup, check, describe, report, undo, in the manner of openllm-clash's
  `./openllm`. The kernel's option is now set by `./openvlm setup` (`board/setup.sh`), no longer by a make target, because the
  board has the package, not the repository.
- **The model is loaded only when needed:** Linux keeps 1.4 GB, so it cannot keep the 2.5 GB file in its cache, and each
  description would read it from the SD card again (perhaps a minute, estimate). The chip's memory keeps it until the board is
  switched off, so `describe.py` first compares 4 KiB at 17 places that are never written (weights, word table, encoder) and
  loads only if they differ. `make host-test`: 22 of 22, with a test for both cases.
- **The memory's speed,** which decides step 9, can be measured with openllm-clash's memory test on the same board; we have no
  test of our own.

## New names for the two stages

2026-12-27. Decided by the user. **Only names change, no hardware and no arithmetic.**

- **New names:** "image encoder" is now "vision encoder", "language part" is "language decoder", and "both halves" are "both stages": they work one
  after the other and are not equal in size. The language decoder is a decoder-only model, without cross-attention to the encoder.
- **In Clash:** the modules `OpenVLM.Encoder.*` are now `OpenVLM.Vision.*`, `EncoderSpec` is `VisionSpec`, and the signal `speech` is `language`.
  Unchanged: the names of the Verilog blocks (`encoder`, `language`, `chip`, `board`), the make targets, the registers and all file names in `python/`
  and `tools/`.
- **Earlier entries in this log keep the old names,** and so do its headings; only links to moved files were corrected.
- **Checked:** with the new names replaced by the old ones, all Haskell files are the same as before; `make host-test`'s tests that need no
  model files, 13 passed, 9 skipped.
- **Not checked:** the Haskell code was not compiled, because the container was not available. `make hardware-test` has to run once.
- **`make board-package` will refuse the present bitstream,** because `Board.hs` is newer than `openvlm.bit`. `make bitstream` builds it again.
- **Checked afterwards, 2026-12-28, on the PC with the container:** `make hardware-test` 91 of 91, no warnings; `make host-test` 22 of 22.
  Merged into main. `make bitstream` built again (1 h 40 min; a first try was stopped during Clash when a session ended):
  measured by Vivado, the same as on 2026-12-25 to the last figure: 166.665 MHz met, slack +0.035 ns, hold +0.010 ns, 83,993
  LUTs, 112,693 registers, 135.5 block RAM tiles, 44 UltraRAMs, 4.4 W. As expected, since only names changed. `make
  board-package` takes it again: `temp/kr260/openvlm`, version 4d0dd20, 3.4 GB.
- **The README** was brought up to date: 72% of the LUTs (the last bitstream) instead of 74%, the two windows of memory as solved, and
  the work without a board as done.

## Independent of openllm-clash

2026-12-29. Decided by the user: openllm-clash (`../Qwen3-1.7B.clash`) was meant as a reference, not as a library for good. Nothing
here may need that folder, its container image or its Docker volumes. What was needed is copied from its commit **425b9d6** (branch
split-multipliers, which has the fix below; its main does not), under the MIT licence (Copyright (c) 2025-2026 Christophe Alexandre),
with that commit noted at the top of each copied file.

- **Haskell, copied under `OpenVLM` names:** `Arithmetic`, `VectorUnit`, `Exponential`, `Engine.Lane`, `Candidates`, `Board.Axi`,
  `Board.MemoryPorts`, `Board.RegisterBus`. The transformer of openllm-clash is not copied: `Board.hs` only needed its record types,
  and the memory ports now take `OpenVLM.Memory`'s own types, so the converters between the two are gone. Their tests are copied too:
  `CandidatesSpec`, `ExponentialSpec`, `VectorUnitSpec`, the memory-port part of its `BoardSpec` (`MemoryPortsSpec`), with
  `Reference`, `VectorFiles` and its vectors in `haskell/test/vectors/openllm/` (written by its `python/vectors.py`, not again here).
- **Vivado:** `tools/board.tcl` and `tools/synth.tcl` copied; `board.tcl` and `board-again.tcl` write `openvlm.bit` and `openvlm.xsa`
  themselves, so the copy steps in the Makefile are gone.
- **Container:** its own `.devcontainer/Dockerfile` (copied), `make image`, image `openvlm-haskell:local`, volumes
  `openvlm-cabal-state` and `openvlm-haskell-cache`; `tools/container.sh` mounts nothing else. The old image and volumes are left
  alone: openllm-clash uses them. Built on 2026-12-30 (8.4 GB), see below.
- **Python:** `python/rounding.py` (GPTQ, the 4-bit groups, the 8-bit scales, simulated INT8) and `python/integer.py` (rounding,
  saturation, conversion to INT8, the norm's square root, the exponential and their tables), only the functions used, unchanged. The
  `sys.path` to the sister folder is gone.
- **Data:** `make setup-compare` downloads Qwen3-1.7B (revision 70d244cc, as there) into `data/qwen3-1.7b`, for `make compare`.
  Downloaded on 2026-12-30 (3.8 GB); `make compare` has not run with it yet.

**The fix for Vivado 2025.2.** Vivado can build a product too wide for one DSP slice (27 x 18 bits) wrongly when registers follow it: it
spreads it over several slices, and in some the input from the neighbouring slice loses its register (AREG=0 or BREG=0), so parts of two
different numbers are added. No simulation and no timing report shows it; on openllm-clash's first board all candidates were wrong.
`wideProduct` (two slices, up to 35 x 27 bits, 4 cycles) and `sliceProduct` (one slice, 3 cycles) now split by hand, in the same number
of cycles. Our own blocks had six such products:

| Block | Product | Now |
| --- | --- | --- |
| Converter | 32 x 18 bits | `wideProduct`, plus the same register as before |
| Attention scores | 28 x 23 | `wideProduct` |
| Attention value sums | 36 x 20 | three slices, as in openllm-clash |
| Short convolution | 16 of 32 x 16 | `wideProduct` each |
| Gates | speed x rate, 31 x 17 unsigned | `wideProduct`; the rounding moves behind its last register, so the cycles stay the same. The other six products of the gates (at most 18 x 17) go through `sliceProduct` |
| Vector unit of the vision encoder | 32 x 32, as two halves of 16 bits | two `wideProduct`s; the delay line behind them is two cycles shorter |

The other products fit one slice (engine 26 x 17, state unit 27 x 18 and smaller, curves 14 x 13). `board.tcl` and `board-again.tcl`
now stop if any DSP slice has a cascaded input without its register; `synth.tcl` reports their number. CLAUDE.md has the rule.

**Checked (measured):**
- **`make hardware-test`:** 106 of 106 (the 91 before and 15 copied), without warnings, the blocks bit-exact with the same cycle counts.
  This ran in openllm-clash's image as a stand-in, without its folder mounted, so the build no longer needs it.
- **The board in Verilator:** the Verilog of `synth.sh board` (Clash warns once about `integerToInt#`, from the part numbers of the
  slices; it is not in the Verilog), then `make board-check`: one whole case, 66 passes, memory and words the same as Python's,
  113,549,462 cycles, as before.
- **`make host-test`:** 22 of 22. Every Python module imports without the sister folder.

**Checked later (2026-12-30, measured):**
- **The new image** `openvlm-haskell:local`, built by `make image`: `make hardware-test` 101 of 101 in it, without warnings (the 98 of
  [without the adapters](#without-the-adapters) and the 3 of the [memory test](#our-own-memory-test)), its packages built afresh
  into its own volumes. Nothing of openllm-clash is used any more: neither its folder, nor its image, nor its volumes.
- **A bitstream,** with the DSP check: 0 slices that may have lost a register, see [without the adapters](#without-the-adapters).
- **The copied Python functions** wrote the vectors again (`make hardware-vectors`): byte for byte the same.

## Without the adapters

2026-12-29, asked by the user: the blocks and steps that only existed to fit openllm-clash's code go, now that the code is ours.
Nothing here changes a number that the chip computes.

- **The memory ports place the bursts themselves.** They take the two windows (`Windows`: the starts of both and the border) and
  cut each burst where a page of 4 KiB ends (the AXI rule) or where the upper window ends; writes go to the lower window. So
  `pageCutter` and `windows` in front of them are gone, and the chip connects to them directly. Their tests now send bursts
  anywhere, which cross pages and the border.
- **`board.tcl` reads the folder of Verilog files** that Clash writes, so `make bitstream` no longer joins them into one.
- **The board simulator:** there was no code for talking like openllm-clash's simulator, only the comment; it is corrected.
- **Python:** the base class `Integer` came from openllm-clash only to be inherited; its conversion to INT8, RMSNorm and
  exponential are now methods of the vision encoder's model (`python/encoder.py`). `python/integer.py` keeps the rounding functions.
- **One vector unit for both stages,** `OpenVLM.VectorUnit`. The norms, the rotation and the addition of openllm-clash's unit
  work inside it on our own operations, without a second unit, a translation of the operations, or its SiLU, which this chip never
  used (our functions have their own way). The size 512, only for small test models, is gone too.
- **Tests:** the random tests of openllm-clash's vector unit (any sequence of norms, rotations and additions, with and without
  gaps, and the largest vector) run on the merged unit. The vectors of Qwen3-1.7B (`test/vectors/openllm/`) are gone, and with them
  the three cases that used them and the second test helper. The tables of the square root and the exponential, and the
  exponential at 216 distances, are written by `python/encoder_vectors.py` into `test/vectors/tables.txt`: the same numbers as
  openllm-clash's file. Our own vectors cover the norms of all our sizes, the rotation and the functions.

- **Norms of 1,024 and 2,560 values stay told 2,048,** with the factor in their weights. Decided with the user: it is our design,
  not a workaround. The unit's division stays a shift, which costs nothing in hardware. A size of 1,024 would have changed the
  rounding of the encoder's norms, and every result checked against Python would have had to be written and measured again,
  for no gain that could be seen (estimate). 2,560 is not a power of two, so it would have needed a multiplier. Only the docs and
  comments are reworded.

**Measured:**
- `make hardware-test`: 98 of 98, without warnings. The 8 vector files written again by `make hardware-vectors` after the change
  in Python are byte for byte the same.
- The memory ports, through the whole simulated board (`make board-check`): memory and words the same as Python's, 113,549,462
  cycles, the same as before.
- Vivado, the vector unit alone at 250 MHz (`make hardware-size UNIT=vector_unit MHZ=250`), against the two units of the branch
  `independent` built the same way:

  | | Two units | One unit |
  | - | - | - |
  | LUTs | 6,257 | 5,914 |
  | Registers | 7,759 | 7,251 |
  | DSPs | 49 | 45 |
  | Block RAM tiles | 10.5 | 8.5 |
  | Fastest clock | 299 MHz | 275 MHz |
  | DSP slices that may have lost a register | 0 | 0 |

  The fastest clock is lower; its worst path now ends at the address of a block RAM. 275 MHz is far above the 166.7 MHz of the chip.
- `board.tcl` reading the folder: the wrapper with the ports, written by its first part with `tclsh`, is the same as that of
  the last bitstream. Vivado itself has not run it yet.

- The merged vector unit through the whole simulated board as well (`make board-check`): the same memory and words as Python's,
  113,549,462 cycles.

- **The bitstream** (2026-12-30, `make bitstream`, 2 h 30 min, measured by Vivado): both branches together, the copied
  blocks with the wide products split and the chip without the adapters.

  | | Last bitstream (2026-12-29) | Now |
  | - | - | - |
  | Clock | 166.665 MHz, slack +0.035 ns, hold +0.010 ns | 166.665 MHz, slack +0.018 ns, hold +0.008 ns |
  | LUTs | 83,993 (72%) | 88,818 (76%) |
  | Registers | 112,693 | 111,283 |
  | Block RAM tiles | 135.5 | 134.5 |
  | UltraRAMs | 44 | 44 |
  | DSPs | 823 | 819 |
  | Power | 4.4 W | 4.6 W |
  | DSP slices that may have lost a register | not checked | 0 |

  Timing is met, with a smaller margin. The worst path is now in the sum of values of the attention, between two of its
  split products. The LUTs grew by 4,825; the most likely cause is splitting the wide products (each split adds
  a sum outside the DSPs, and copies Vivado must keep). One vector unit instead of two saved about 340 (measured alone above),
  so it cannot be the cause. Not checked block by block. 76% is still below the comfortable 80%.

## openllm-clash on a real board: what it tells us

2026-12-29. Read from openllm-clash on GitHub (commit e1b01d4, its doc/qwen3-results.md). **Measured on its chip, not ours:** this
project's chip has still not run on a board. A tester ran it on their own KR260, with Linux.

- **The fix for wide products works:** its first chip gave 280 wrong candidates of 280, the corrected one (425b9d6, the fix
  copied here) 0 of 280, all 28 layers. The wide products were the only change, so they explain the whole failure.
- **Memory:** 2 GB filled and read back three times without a wrong beat. A long read of weights gives 15.47 GB/s, 81% of the
  19.2 GB/s peak. Reading K and V of 100, 1,000 and 8,192 positions gives 52%, 76% and 79% of the peak.
- **For this chip (estimate):** at 166.7 MHz the 512-bit beat needs 10.7 GB/s, below the 15.47 measured, so long reads should
  not wait for the memory. At 200 MHz it would need 12.8 GB/s, also below. Short reads, like K and V of a few positions, run at
  about half the peak there, so our steps with short bursts may take longer than simulated. The simulation assumes a full beat
  every cycle after 100 cycles.
- **What this does not tell us:** whether our memory ports, now changed (the windows, all writes through port 0), our two
  windows and `mem=1408M` work on the board. The board stage of the plan can begin; it needs a KR260 for this chip.

## Our own memory test

2026-12-30. Asked by the user, so that the board stage needs nothing of openllm-clash: until now the memory's speed, which decides
step 9, could only be measured with openllm-clash's memory test, from its own package on the board. **Measured in simulation and by
Vivado; not run on a board.**

- **What:** a design of its own, `OpenVLM.Board.MemoryTest` (`memory_test`), with the chip's connections and our memory ports,
  `host/memory_test.py` to drive it, `./openvlm memory-test` on the board ([board.md](board.md#the-memory-test)). The idea and the
  pattern come from openllm-clash's test (commit e1b01d4, the one that ran on its board); its jobs could not be copied, because they
  use its model's reader. Ours read bursts of any length and distance, and know our two windows.
- **What it checks:** each window filled and read back with three seeds; the upper window is filled as a lower window with Window 0,
  because the memory ports write only to the lower one. Then the beats around the border, read by the chip with the windows of the
  model, against the same memory read by the software through `/dev/mem`: the same sum shows that both place every beat alike.
  That is what the model needs, and what no test on the PC can show for the real board. Then the speed of long and short reads.
- **`make hardware-test`:** 3 new tests on the model of DRAM, with and without pauses: the fill writes the pattern; checks in bursts
  of 64, 16, 4 and 1 beats, of 5 every 9 and of 64 every 100 find it, with the right sum; one changed bit is counted.
- **`make memory-test`** (Verilator, 2 MB per window, 2 s): 0 wrong beats, the border agrees. Simulated speed:

  | Read | Memory without pauses | With random pauses (`ARGS=--random`) |
  | --- | --- | --- |
  | One long read | 99.5% of the cycles bring a beat | 74.3% |
  | Bursts of 16 beats | 99.5% | 74.2% |
  | Bursts of 4 beats | 99.6% | 66.4% |
  | Bursts of 1 beat | **49.9%** | 49.8% |

  Bursts of one beat take two cycles each in our memory ports, even when the memory answers at once.
- **How often our chip reads single beats** (2026-12-30, counted from the pieces in `Language/Layers.hs` and `Vision/Layers.hs`,
  not simulated): a beat costs one cycle more only when the burst before it also had a single beat, so at most one cycle is lost
  per single-beat burst. The encoder reads none: its shortest pieces are 4 beats. The language decoder reads one at the start of
  each layer (its constants) and one per word (the word table), so at most 33 cycles of the about 47 million of a word. In the prompt, the
  scales of K and V take one beat while 32 positions or fewer are visible: at most 8 per pass of 4 positions in each of the 8 layers with a
  cache, so at most about 70 passes × 8 × 8 ≈ 4,500 cycles, 0.03 ms, against 3,752 million. (The 47 million cycles of a word are
  estimated from the 38.5 s and 22.5 s of the simulated board.) **It does not matter.**
- **`make bitstream-memory-test`** (Vivado, 4 minutes): 166.7 MHz met with slack +0.818 ns, 6,949 LUTs (6%), 8,282 registers, no
  block RAM and no DSP, 0 DSP slices that may have lost a register, 2.8 W. `make board-package` now takes both bitstreams, and
  `./openvlm report` runs the memory test first.
- **`make board-package`:** 3.4 GB with both chips, each overlay naming its own file. It first refused the chip's bitstream as older
  than `Board.hs`: switching to main had only renewed the files' dates. Clash wrote the chip's Verilog again, all 12 files the same
  as what Vivado built, so the bitstream's date was renewed by hand.
- **`make board-download`** (2026-12-30, 1.5 minutes after the package): the board's folder with the licences (ours, Qwen3.5-4B's,
  the picture's, the Python packages') and [the tester's guide](board-testers.md), packed as one `.tar.gz` of **2.9 GB**. A file
  in a GitHub release may have at most 2 GiB, so it comes in parts of 1,900 MiB: here two, with a `.sha256` file. **Checked:**
  the guide's steps in a scratch folder, both parts OK, and the unpacked folder identical to the package. Almost all of it is the
  model (2.4 GB) and the check's two memory images (424 MB each), which hardly compress.

## Only Qwen3.5-4B kept

2026-12-30. Asked by the user: everything for the models tried before Qwen3.5-4B is gone. **The results above for those models can
be repeated at commit 4ce9b8b,** with the targets they name.

- **Removed:** `python/compare.py`, `rows.py`, `causes.py`, the old `chip.py` (Qwen3-VL-2B in the chip's formats) and the old
  `describe.py`; the targets `setup-tests`, `setup-4b`, `setup-qwen35`, `setup-compare`, `compare`, `rows` and `chip-*`. What the
  code for Qwen3.5-4B used of them moved: the picture loader, the 4-bit rows, the 8-bit encoder and the GPTQ examples to
  `python/formats.py`, the examples and predictions of the 50 scenes to `python/scenes.py`, which now knows only Qwen3.5-4B.
- **Deleted:** the downloads of Qwen3-VL-2B (and its 4-bit copy), Qwen3-VL-4B, Qwen3.5-2B and Qwen3-1.7B, 23 GB.
- **`make setup`** installs the Python packages and downloads Qwen3.5-4B.
- **`make describe IMAGE=... [QUESTION=...]`** (new `python/describe.py`): one picture through the integer encoder and the
  integer language decoder, word after word as the board writes it, for anyone's own pictures. **Measured** on the street
  picture: **exactly the 58 words of the simulated board**, in 5 min 13 s on this PC (RTX 4060 laptop GPU), at most 4.2 GB of
  memory.
- **Its output, corrected the same day:** it first printed the progress of the 50-scene code it reuses ("layer 0 layer 1 ...",
  "word 1: 1 scenes go on"), which means nothing for one picture. Now three status lines on stderr, then the answer word by word
  on stdout, as `./openvlm describe` on the board. **Measured again:** the same 58 words, 4 min 56 s.
- **A question, as JSON** (`QUESTION="What name is on the sign at the top?" ARGS=--json`): one line of JSON, 72 words, 6 min.
  The answer reads the sign as "MARTIN ANNS CROSSING", not "Martin Annis", and uses Markdown (bold, blank lines). The model, not
  the integers, is a likely cause; not checked against the unrounded model.
- **Checked:** all remaining Python modules import, `make host-test` 23 of 23.

## A review of the public repository

2026-12-31. Asked by the user after a review of the public repository. The leftover branches had already been deleted by the user.

- **Accuracy in the README.** It gave the target of at most 10 descriptions with a mistake in 50, and Qwen3.5-4B's 14, without
  saying that 14 misses the target. It now says so, with a row in its table: 18 of 50, the number for the version closest to the
  chip that was judged, [4-bit weights in both stages and 8-bit activations](#does-the-image-encoder-survive-4-bit-weights),
  judged by Claude. The integer arithmetic itself was never judged by reading (see [both halves in integers](#both-halves-in-integers-together));
  only its predictions were compared. The unchanged model had 14, 14 and 22 in three judgings, which shows how much the judging moves.
- **Links.** One link pointed to a file that no longer exists, `haskell/src/OpenVLM/Vision/VectorUnit.hs` (in [the vector unit for both
  halves](#the-vector-unit-for-both-halves-built-and-measured)). The text describes that file as it was on 2026-12-22, so the link now goes to
  it at commit 6ab5a13, the last that has it, with a second link to today's `haskell/src/OpenVLM/VectorUnit.hs`. A check of every
  relative link and anchor in the 14 Markdown files of the repository found nothing else (27 anchors among them).
- **CLAUDE.md is public.** "It may become public" is corrected. What concerns only the author's computer (the folder of the sister
  project, the shared GPU and its overnight run) moved to `CLAUDE.local.md`, which `.gitignore` now names. The rules about the
  project stay.

## The netlist of the released chip

2026-12-31. **Measured on the laptop.** Asked by the user. The check of `tools/board.tcl` for suspect DSP slices finds only the one
known kind of fault of Vivado 2025.2. In openllm-clash, that fault showed only when the netlist after synthesis was simulated and
compared with the Python model. So the same is done here.

**Copied:** `tools/netlist.tcl`, `tools/netlist.py` and the netlist part of `tools/simulator.sh`, from openllm-clash commit 425b9d6, with
the source noted in each. Nothing here needs that folder. Targets: `make hardware-netlist-simulator`, `make netlist-case` and
`make check-netlist`.

**The netlist is that of the release.** The release's `.sha256` file is the same as the one made here, and both parts pass it. The
`openvlm.bit.bin` inside them is byte for byte `temp/board/openvlm.bit` (without its header, in 32-bit words with the bytes swapped,
as bootgen writes it). That file is the bitstream of the implementation run of 2026-12-30 00:42, which was placed from the
synthesis checkpoint `system_model_0.dcp` of 2026-12-29 22:16. `tools/netlist.tcl` writes the netlist from that checkpoint. Nothing
was built again.

**The models of the cells.** Verilator cannot run all of Xilinx's models, so `tools/netlist.py` has its own for most cells, and uses
Xilinx's DSP48E2 and URAM288 with small changes. Its note said it: a cell without a model stops the build, but a new mode of a
block RAM would go unnoticed. So `tools/cells.py` and `tools/cells.tcl` (new, not in openllm-clash) now compare them, on every
netlist build:

- A **mode** is a kind of cell with its settings (all parameters except the contents) and, for each input bit, whether the netlist
  ties it to 0 or 1, leaves it open, or drives it.
- For each mode found in the netlist, one cell with the settings and contents of its first instance runs in Vivado's simulator,
  as Xilinx's model and as ours side by side, for 3,000 cycles. The inputs the netlist drives get random values: addresses
  often the same, so that reads meet writes, and asynchronous resets rarely. Every output bit that the netlist uses is compared
  in every cycle.
- An input the netlist leaves open gets 0 in our model, as in Verilator, and stays open in Xilinx's.
- The build stops if one bit differs, or if a cell cannot be read. All 214,246 cells of the netlist are counted in a mode.

| Cells | Kinds | Modes | Cells in the netlist |
| --- | --- | --- | --- |
| Block RAM (RAMB36E2, RAMB18E2) | 2 | 16 | 147 |
| UltraRAM (URAM288) | 1 | 5 (2 apart from the wiring of constants: the input register on or off) | 44 |
| DSP slices (DSP48E2) | 1 | 54 | 819 |
| LUT memories (RAM32M, RAM32M16, RAM64M, RAM64M8, RAM32X1D, RAM64X1D) | 6 | 27 | 996 |
| Shift registers, flip-flops, LUTs, carry chains, multiplexers | 15 | 173 | 212,240 |
| **All** | **25** | **275** | **214,246** |

- **Modes of the block RAMs used:** two ports of 36 bits and of 18 bits; one read port and one write port of 72 bits and of
  36 bits; 9 bits wide, as read-only memory; with and without the output register. All enables are tied on, all resets off,
  no cascades, no ECC. Writes only into ports in READ_FIRST.
- **Modes of the UltraRAMs:** port A only reads, port B only writes, 72 bits, the output register on, enables on, resets off,
  the input register on in 16 of 44.
- **No cell of the netlist leaves an input open.** So the change to Xilinx's DSP and UltraRAM models, which treats every input as
  connected, changes nothing here.

**Two models were wrong for this netlist, and neither would have stopped the build:**

- **Block RAMs 9 bits wide** (8 RAMB36E2, read-only): the copied model knew only one port of 72 bits or two of 36. It would have
  read the wrong words.
- **A RAMB18E2 with one read port and one write port of 36 bits** (1 cell): my first new model took the 8 byte enables of a RAMB36E2.

The block RAM model now follows the width of each port and its enables. Three LUT memories had no model at all (RAM32X1D,
RAM64X1D, RAM32M) and now have one. Then all 275 modes behave like Xilinx's models: 12.2 million output bits compared, none
different. Reads met writes often; Xilinx's model never gave x.

**Smaller problems on the way:** xsim needs the C start files, which Vivado's own compiler does not look for where Ubuntu keeps
them (`tools/cells.tcl` sets `LIBRARY_PATH`). Verilator needs `--default-language 1364-2005`, because one of our wires is called
`inside`.

**Sizes and speed:**

- Writing the netlist: 30 s, 2.7 GB; 75 MB of Verilog.
- The comparison of the cells: about 2.5 minutes.
- The Verilator build: 14 minutes; the whole computer was at 29.5 of its 30 GB at the peak.
- The simulation: about 4,700 cycles per second with 4 threads, 450 MB, 57 times slower than the simulation from the Verilog.

**First case, language layer 0 alone** (`make check-netlist NAME=language-memory-scene-1-8`): scene 0, a linear attention layer,
8 positions in two passes, the whole word table. **Memory and the 20 best words are the same as Python's**, 8,095,895 cycles in
1,721 s.

**The case of `make check-netlist`** (`make netlist-case`, `language-memory-picture-4-8-1`) goes through both stages:

- the whole encoder with its first layer, on the 1,024 patches of scene 0;
- language layers 0 to 3 (three with linear attention, one with full attention), on the first 8 positions, 4 of them image vectors;
- the whole word table.

For it, `language_memory.py` now gives the memory room for all 256 image vectors when fewer positions are read. On the board
simulated from the Verilog (`make board-check NAME=language-memory-picture-4-8-1`), it is the same as Python's: image vectors,
memory and words, 79,606,979 cycles in 307 s. Expected on the netlist, from the speed of the first case: about 4 h 40 min.

**Measured, `make check-netlist`: the netlist of the released chip gives exactly what Python gives.**

| On the netlist after synthesis | Result | Cycles |
| --- | --- | --- |
| Encoder: patches, its first layer, the merger | 256 image vectors the same as Python's | 64,291,265 |
| Language decoder, pass 1: positions 0 to 3, layers 0 to 3 | the same memory | 4,921,737 |
| Pass 2: positions 4 to 7, then the word table | the 20 best words of each position the same | 10,393,977 |
| **All, and the memory at the end** | **the same as Python's** | **79,606,979 in 16,682 s** (4 h 38 min) |

The cycles are the same, to the last one, as from the Verilog. So in this case the chip that Vivado synthesised behaves like the
Verilog, also where `wideProduct` and `sliceProduct` split the wide products, and no fault of the kind found in openllm-clash shows.


**What this covers, and what not:**

- It is the netlist after synthesis. What `opt_design`, placement, `phys_opt_design` and routing change afterwards is not simulated,
  and neither are timing, clock domains, or the processor and its connections in the block design.
- The cells are Xilinx's simulation models, or ours compared with them on random inputs. The hardware is assumed to do what those
  models do.
- One small case, not a whole picture: 1 of 24 encoder layers, 4 of 32 language layers, 8 positions. A fault that shows only in
  other layers, at other positions, or for other values would not be found. The weights differ per layer, but the hardware is
  the same for every layer.
- It is simulated with the simulated board's memory, which answers in the same way each time, as for `make board-check`.

## The board with a memory that pauses at random

2026-12-31. **Measured on the laptop.** Asked by the user. The memory of a real board does not answer in the same way every time.
`make board-check ARGS=--random` simulates that: the four memory ports accept addresses and data only some of the time (3 cycles
in 4), deliver each beat only some of the time (15 in 16), answer one read in 8 with 200 cycles more, and writes 400 cycles late.
It had never been run with the whole chip.

**The Verilog is the release's.** The board's sources have not changed since commit 44a6b9e (22:11 on 2026-12-29), before the
synthesis of the released chip (22:13 to 22:16): since then only the memory test was added, which the board does not use. The
board simulator was built again from today's sources (`make hardware-board-simulator`, 9 minutes), and the Verilog that Clash wrote
is identical, file for file, to what was there. And on the case below, the netlist of the released chip and this Verilog take the
same 79,606,979 cycles.

**A seed:** the pauses come from a fixed generator, so `--random` alone always gives the same pauses. `tools/board-simulator.cpp` now
takes a seed after `random`, and `host/check.py` takes `--seed` (12345, the old one, by default).

**A mistake of mine on the way:** four runs side by side wrote the memory they read back into the same files of the case's folder
(`found.bin`), and a run that passed deleted it. One run stopped, and the others may have read another run's file, so none of
those four counted. `host/check.py` now gives each run its own files; then the four were run again.

**The case of `make check-netlist`** (`language-memory-picture-4-8-1`: the encoder with its first layer, language layers 0 to 3 on 8
positions, the word table), four runs side by side, 630 MB each:

| Pauses | Encoder | All | Result | Time |
| --- | --- | --- | --- | --- |
| None (above) | 64,291,265 | 79,606,979 | the same as Python's | 307 s |
| Seed 1 | 103,009,585 | 129,766,963 | the same as Python's | 1,074 s |
| Seed 2 | 102,983,889 | 129,724,610 | the same as Python's | 1,073 s |
| Seed 3 | 103,009,169 | 129,743,554 | the same as Python's | 1,084 s |
| Seed 12345 | 102,979,154 | 129,711,478 | the same as Python's | 1,075 s |

**A longer case** (`make chip35-language-memory ARGS="--scene 0 --picture --layers 4 --positions 264 --encoder-layers 1"`, then
`make board-check NAME=language-memory-picture-4-264-1 ARGS="--random --seed 7"`): the same encoder, then language layers 0 to 3 on
the whole prompt of scene 0, 264 positions in 66 passes (all 256 image vectors), and the word table. **The same as Python's:** image
vectors, memory and the words of the last pass, 723,911,112 cycles in 49 minutes (encoder 102,977,560; passes 9.3 million each, the
last 17.5 million). Without pauses it was not run; an estimate from the cycles above is about 430 million.

- **What this closes:** the chip, its memory ports and the software of `host/` give the same results however late the memory
  answers, in these cases: both stages, both kinds of attention, a full attention layer over 264 positions, the word table.
- **Not covered:** the pauses of a real memory, which follow other rules than these; more layers; the netlist with pauses (each
  run would take about 8 hours); the real board.

## The released package, as a tester gets it

2026-12-31. Release v0.1.0 (package 9778be6), downloaded with `gh release download` into an empty folder, and the steps of its
guide (`README.md` in the package, the same as [board-testers.md](board-testers.md)) followed as far as they go without a board.
The release was not changed.

**Measured:**
- `sha256sum -c` says OK for both parts; `cat …part? | tar xz` gives the folder `openvlm`, 3.4 GB.
- Every file the steps name is there. The software, `openvlm`, `setup.sh` and the guide are those of commit 9778be6, and the model,
  the tokenizer and the check's memories are identical to the files tested here. The 6 compiled Python packages (numpy, pillow, tokenizers and three more) are for arm64 and
  Python 3.12 (Ubuntu 24.04's); none is for x86.
- `./openvlm report`, run here with stand-ins for `sudo`, `xmutil` and Python (this computer cannot run arm64 programs), runs the
  memory test first, loads the memory test's chip for it, stops at the first failure, writes `report.txt` and returns 1.
  `./openvlm` alone prints its commands.

**What the report can and cannot tell:**
- **Memory:** yes. The memory test runs first, alone, and prints each window, the border and the speeds.
- **Encoder:** only its first steps. The check case (`language-memory-picture-1-264-0`) runs the encoder with **0 of its 24 layers**:
  patches, positions and merger. Its attention layers first run on the board in the description, which compares with nothing.
- **Language layers:** only layer 0, a linear-attention layer. The full-attention layers (every fourth) first run in the description.
- **The description:** the report says "all done" whatever the words are. Only the guide's "58 words" lets the tester notice a
  difference, and then nothing shows which stage went wrong.
- Smaller points: `check` and `describe` print a Python traceback, not their one-line `error:`, when the board is refused before
  they start (`Board()` is outside their `try`); the case folder holds a stray `found-vectors.bin` (2.6 MB) of an earlier run;
  after a freeze, the end of `report.txt` may not have reached the SD card.

Nothing of this has run on a real board.

## A report that names what differs

2026-12-31, asked by the user after [the check of 0.1.0](#the-released-package-as-a-tester-gets-it). The chip is the same: no new
bitstream, the same two chip files as in 0.1.0.

**What changed in the package:**
- **The check** is the case `language-memory-picture-4-264-1`: the encoder's first layer, then language layers 0 to 3 (three
  linear-attention layers and one full-attention layer) on the 264 positions of scene 0, the 256 image vectors among them. It is
  the case that gave the same results as Python's with a memory that pauses at random (seed 7, above).
- **The street picture is compared with Python's** (`make board-expected`, new `--expected` of `python/describe.py`): its 256
  image vectors after all 24 layers of the encoder, and its 58 words. Python took 303 s here (measured).
  - Python's 58 words are those of the simulated board on 2026-12-25.
  - Python's image vectors are byte for byte those of the case `encoder-picture` (1,024 patches, 24 layers), which the
    simulated encoder gave bit for bit.
  - The colours that `host/picture.py` makes from the JPEG are byte for byte those that went into Python's encoder.
- **When the image vectors differ,** `check` and `describe` write Python's in their place and go on, so that the language layers and
  the words are judged on their own.
- **The summary:** each step writes its verdicts to `report-summary.txt`, and the report ends with memory, encoder, language
  layers and words, each "same as Python's", "differs" or "not run". Only if all four are the same does it end with
  "everything is the same as Python's"; otherwise "not everything is the same as Python's". If the memory test finds a fault,
  nothing else runs; if the check stops with an error rather than a difference, the picture does not run.
- **`sync` after each step,** and every line of the memory test is flushed, so that `report.txt` is on the card if the board freezes.
- `check` and `describe` now give their one-line `error:` when the board is refused at the start, not a traceback.
- **The package holds only named files:** `tools/package-board.sh` copies a list and checks at the end that the folder holds exactly
  those (outside `packages/`). `make board-package` refuses changes to `host/`, `board/` or the guide that are not committed, and
  `make board-download` refuses any.

**A fault of 0.1.0, found by the test below:** `host/prompt.py` reads `data/qwen3.5-4b/config.json` (the number of the image word),
which the package did not hold. **Every description on a real board would have stopped with "error: No such file or directory".**
The memory test and the check did not need it. My mistake: the package was never run end to end, and the tests of `host/` read
the file from the repository. `config.json` is now in the package (7 KB, unchanged, the Qwen licence).

**The test without a board** (`make board-report-test`, new `host/tests/fake/`): the package's own `./openvlm report`, its software
run with this computer's Python, and stand-ins for `sudo`, `xmutil` and the board. The stand-in answers through the same registers
and memory as the chip, but it does not compute: it gives Python's results, or the same with one fault. It uses the chip that the
stand-in `xmutil` last loaded, and for the street picture it compares the colours that the software writes with Python's.
**Measured, 38 s for all five:**

| Fault | memory | encoder | language layers | words | Last line, exit code |
| --- | --- | --- | --- | --- | --- |
| none | same as Python's | same as Python's | same as Python's | same as Python's | "everything is the same as Python's", 0 |
| one wrong beat in the memory test | differs | not run | not run | not run | "not everything …", 1 |
| one byte of image vector 7, in both runs of the encoder | same as Python's | differs | same as Python's | same as Python's | "not everything …", 1 |
| one beat of the keys of the language layers | same as Python's | same as Python's | differs | same as Python's | "not everything …", 1 |
| the eleventh word of the street picture | same as Python's | same as Python's | same as Python's | differs | "not everything …", 1 |

The first run of the test also showed what happens on an error: the stand-in answered faster than the chip's clock allows, the
memory test stopped with "the clock should run at 166.7 MHz", and the summary said "not run" for all four parts.

**Not covered:** the chip itself (the stand-in only replays Python's results), the arm64 Python packages (this computer cannot run
them), `/dev/mem` and `xmutil` themselves, and a real board.

**The release v0.1.1** (2026-12-31), a pre-release like 0.1.0, tagged at 3361d32, the commit the package was built from (its
`VERSION` says 3361d32):
- `make board-download`: two parts, 1.99 GB and 1.45 GB, and the `.sha256` file. Unpacked 3.7 GB, so a card needs about 7 GB free
  for both; the guide says 8. The folder holds exactly the 38 files of the list, outside `packages/`.
- The two chip files, their overlays and the model are byte for byte those of 0.1.0. The notes of the release say so.
- **Downloaded again** with `gh release download` into an empty folder: `sha256sum -c` OK for both parts, the `.sha256` file the
  same as the one built, and the unpacked folder identical to the one built (`diff -r`). `make board-report-test` on that folder:
  all five cases right, as in the table above.
- Then the release v0.1.0 was deleted, page and files; its tag stays. That tag points at 4ce9b8b, not at 9778be6 (the commit its
  package was built from): it was set before the last commit of that package, and is left as it was.
- The links in the README and the tester's guide now name v0.1.1.

## Which device could analyse any image?

2026-12-21. Working backwards from the goal: which model is good enough, and what does it run on? **Nothing here was run by us.**

Scores of the published Qwen3-VL models without thinking, from their [report](https://arxiv.org/abs/2511.21631). RealWorldQA: questions about
ordinary photos. HallusionBench: does it invent things?

| | 2B (ours) | 4B | 8B | 30B-A3B | 32B |
| --- | --- | --- | --- | --- | --- |
| RealWorldQA | 63.9 | 70.9 | 71.5 | 73.7 | 79.0 |
| HallusionBench | 51.4 | 57.6 | 61.1 | 61.5 | 63.8 |

The newer [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) reports 85.3 and 69.8; probably with thinking, so not directly
comparable. It stores 35 billion weights but uses about 3 billion for each word.

| Device | Price | Model that fits (estimate) |
| --- | --- | --- |
| KR260, 4 GB | | 2B |
| Jetson Orin NX 16 GB | $999, module only, from 1,000 pieces | 8B |
| Jetson AGX Orin 64 GB | $3,499 developer kit, at most 60 W | 35B-A3B |
| Mini PC with Ryzen AI Max+ 395, 64 GB | $2,200 in November; 147 to 160 W measured with a 70B text model | 35B-A3B |
| Jetson AGX Thor | $5,499 developer kit | 35B-A3B, faster |

- **Prices:** [NVIDIA](https://developer.nvidia.com/embedded/faq), [mini PC](https://www.promptquorum.com/local-llms/gmktec-evo-x2-local-ai-workstation),
  [its power](https://www.servethehome.com/gmktec-evo-x2-review-an-amd-ryzen-ai-max-395-powerhouse/4/).
- **Speed, text only, reported by users:** Qwen3-30B-A3B at about 41 tokens/s on
  [AGX Orin](https://forums.developer.nvidia.com/t/performance-comparison-of-qwen3-30b-a3b-awq-on-jetson-thor-vs-orin-agx-64gb/345449) and 69 to 86 on
  the Ryzen. No figures with images found.
- **Memory decides (estimate):** 35 billion weights in 4 bits are about 19 GB, plus working memory. The KR260 has 4 GB, so no change to our design
  brings such a model there.
- **No model of this list is free of mistakes.** Whether a larger one passes our own tests is not known. InternVL3.5-4B was no better than
  Qwen3-VL-2B on our scenes, so published scores alone do not settle it.

## What exists already

2026-12-21, a quick search, mostly from the vendors' own pages.

| Product | What it does |
| --- | --- |
| [i-PRO X-series](https://i-pro.com/products_and_solutions/en/surveillance/newsroom/i-pro-introduces-its-first-cameras-generative-ai-edge) | Camera that watches for what you describe in words, without a cloud |
| [Avigilon AI Appliance 2X](https://www.avigilon.com/nvr-systems/ai-appliance-2x) | Box on site for many cameras, with alerts in plain language |
| [Plumerai](https://plumerai.com/developers/supported-platforms) | Software for camera makers. Small models on the camera; descriptions and alerts from 1 GB, on a GPU in the cloud |
| [Hailo-10H](https://www.codesota.com/embedded-ai/hailo-10h-llms) | Add-in chip, a 1.5B language model at 9.5 tokens/s and 2.1 W |
| [Ambarella CV7](https://www.ambarella.com/news/ambarella-launches-powerful-edge-ai-8k-vision-soc-with-industry-leading-ai-and-multi-sensor-perception-performance/) | Camera chip for 4K video and vision-language models |
| [QVAC example](https://qvac.tether.io/recipes/smart-security-camera-on-device) | Open example: a detector and Qwen3-VL-2B on a PC |

- **On an FPGA:** no product found. [BitVLA](https://arxiv.org/abs/2612.23092) (December 2026) runs a model of 2.8 billion
  parameters, from camera image to robot movement, on the KV260 with the same FPGA: 15.24 s and 96 J per step. So we would
  not be the first to run a vision model there.
- **Conclusion:** interest in describing images on site is real, but it is a busy field. An FPGA box is a showcase or serves
  niches such as inspection machines and instruments. Memory size and speed are what hold such models back, and that is
  what our design works on.
- **Rules to respect:** data protection wherever people are recognisable, no monitoring of employees' behaviour, and medical
  use is usually regulated. To be checked by a specialist before any real use.
