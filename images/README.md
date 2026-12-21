# Test images

`list.jsonl` has one line per image. The images themselves go to `data/images/`, which git ignores.

```json
{"id": "site-01", "url": "...", "sha256": "...", "author": "...", "licence": "CC BY 4.0", "page": "...",
 "scene": "building site, night", "event": "open_gate", "urgency": "low", "note": "why this is the right answer"}
```

The right answer is written before any model sees the image, and does not change afterwards.

`trial-01` to `trial-10` are for tuning the questions and are never counted. The images are the 1,280-pixel versions served by the source, so
that `sha256` can be checked again.

## Rules for the right answer

Agreed on 2026-12-21, before any model saw the test images.

- **Event** is what is visible, whether or not it is a problem. If there are several, the first of this list counts:
  fire_or_smoke, missing_helmet, blocked_exit, open_gate, person, vehicle, none.
- **missing_helmet** only where people do building work and a bare head, cap or hat is visible.
- **vehicle** is a car, van, lorry, forklift or digger, also when parked.
- **Urgency** says whether it matters. *high*: somebody can get hurt. *low*: worth a look, such as an open gate or something
  moving at night. *none*: normal work.

## General scenes

`scenes.jsonl` has 50 images from ten areas. Instead of an event, each line has three `facts` that a good description mentions, and
one `question` with its `answer`. Agreed on 2026-12-21, before any model saw them. A fact counts when it is said in other words too.

`scenes-judged.jsonl` has the verdict on every answer: right or wrong, facts mentioned, and what was wrong or invented.
