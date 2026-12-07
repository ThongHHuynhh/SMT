# Real-time object monitoring plan (R slices)

Goal (user, 2026-12-07): draw an area, follow the objects in it, and ask a follow-up
question about an object when it does something, e.g. "is the jar lid open when the jar
leaves the station?". No labelling, no training. Old blocks (DINOv2 examples, V-JEPA steps,
pose) stay; the new pieces are extra choices, so a graph can switch between them.

Architecture: fast eyes (detector + tracker, every frame) → zones and rules (events) →
slow brain (vision model, only on events) → Event manager (levels, alerts) → metrics.

| # | Task | Current state | Recommended state | Status |
|---|---|---|---|---|
| R1a | Real-time detector | `inference.detect` runs OWLv2 / Grounding DINO / Florence-2: about 1-3 fps on the laptop GPU | YOLOE (text prompts, real time) as one more Model in the same block; AGPL-3.0, own extra `yoloe` | done 3017432 |
| R1b | Stable object ids | `select.detection_points` uses a nearest-point tracker that loses ids when objects cross | `tracker` setting: `simple` (today, default) or `bytetrack` (supervision, MIT); points also carry their box | done 3017432 |
| R2a | Picture of the object, not a fixed region | `select.event_crops` cuts a fixed region of the frame | `follow: track`: cuts around the triggering object's box at the picture time (from an optional `points` input); fixed region stays the default | done 68dfc63 |
| R2b | Bigger vision model later | `ask_image` runs Qwen3-VL 2B in process or `qwen3-vl:2b` via Ollama | New setting `VI_VLM_MODEL` (default `qwen3-vl:2b`) picks the server model, e.g. Qwen3-VL 8B on vLLM | done 68dfc63 |
| R3 | Ready monitors on objects | Packs count and check *hands* | Packs `count-objects` (object enters a zone, once per object) and `check-object-at-exit` (object leaves a zone → picture of it → yes/no → alert); example graph `jar-station` | done a91b1ff |

Compatibility: every new setting defaults to today's behaviour; no database change; graphs
saved before load unchanged. A graph using `yoloe`, `bytetrack` or `follow: track` does not
load in an older release (unknown value): switch those settings back before rolling back.

Not in this plan (later): stations as a named group with their own results, a
question → monitor assistant, A/B compare of two graphs on one video.
