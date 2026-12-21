# Start prompt

Open Claude Code in this folder and paste:

```text
Read CLAUDE.md, doc/plan.md and doc/results.md. We are starting step 1 of the plan: find out whether InternVL3.5-1B or
InternVL3.5-2B understands images well enough for our purpose.

First check with nvidia-smi that the GPU is free. Then:
1. Run `make setup` to download both models (about 7 GB).
2. Write python/describe.py and a make target for it: one image and one question in, the answer out, with time and GPU
   memory. Try both models on one free image and show me the answers.
3. Propose about 30 freely licensed images of building sites, warehouses and entrances, and the right answer for each.
   About a third should be ordinary scenes. Show me the list before running any model on them.

Stop there, so that we can agree on the images, the right answers, and what counts as good enough. Then run the comparison,
and log the results. Do not commit or push until I say so.
```
