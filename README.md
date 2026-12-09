# Visual Intelligence

Teach a manufacturing procedure from a few demo videos, then monitor it live.
New procedures change data only: a node graph, a recipe and demo videos.

Plans: [docs/build-plan.md](docs/build-plan.md) (audit and phases) and
[docs/platform-plan.md](docs/platform-plan.md) (platform design, edge + AWS).

## Status

| Phase | State |
|---|---|
| F0 repo and environment | done |
| F1 platform core | done |
| F3 few-shot recognition (V-JEPA 2 node, teach, benchmark) | done; real accuracy needs labelled videos (F2) |
| F7 web UI and node editor | done (first version) |
| F2 data, F4-F6, F8-F9 | not started |

Nothing in this repo fakes model output.

## Setup

Needs [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 itself.

```bash
uv sync
uv run pytest
uv run uvicorn app.main:create_app --factory --app-dir backend --port 8000
```

Open `http://localhost:8000/health`.

## Web UI

```bash
cd frontend && npm ci && npm run build && cd ..
uv run uvicorn app.main:create_app --factory --app-dir backend --port 8000
```

Open `http://localhost:8000`. Tabs: Editor (build graphs), Run (try a graph on a video; writes nothing),
Steps (Label, Teach), Live (Camera, Deployments), Results (Metrics, Events from the live camera).
For UI development run `npm run dev` in `frontend/` (port 5173, proxies `/v1` to 8000).

## Try it

```bash
uv run vi nodes                                   # node catalogue
uv run vi validate configs/graphs/motion-demo.json
uv run vi run configs/graphs/motion-demo.json --video some.mp4 --max-side 640
uv run vi deploy configs/graphs/motion-demo.json --note "first"
uv run vi history
```

`vi run` replays a video on its own clock and writes events to the database.
The API serves the same data: `/v1/nodes`, `/v1/graphs/validate`,
`/v1/deployments` (deploy, history, `/{revision}`, `/rollback`), `/v1/events`.
Docs at `/docs`.

## Teach and measure steps (F3)

Needs the model extra once: `uv sync --extra ml` (PyTorch CUDA 12.8, about 3 GB).

1. Upload videos (Run page) and label steps (Label page, or `/v1/videos` and `/v1/videos/{id}/labels`).
   Mark 1-5 videos `demo` and the rest `test`.
   **Draft** proposes segments with Qwen3-VL 2B (save the procedure first; give steps a description);
   correct them, then Save labels.
2. Teach: **Teach** page → procedure, graph `steps-vjepa2`, set name → Teach
   (or `uv run vi teach my-steps --graph steps-vjepa2 --procedure <procedure-id>`).
3. Editor: pick the set in the "Match taught steps" node's Prototypes list, Save.
4. Score: **Teach** page → Benchmark
   (or `uv run vi benchmark --graph steps-vjepa2 --procedure <procedure-id> --out report.json`).

Swap the model in the Video embedding node's Model setting (for example the colour + motion
baseline), then teach again: prototypes only match the window, crop and model they were taught with.
`uv run vi model-bench --video clip.mp4` measures a model's load time, latency and GPU memory.

## Check the step order (process recipe)

Add **Process recipe** after Action events and list the steps in order (Inspector → Steps →
Fill from procedure, then mark optional steps and allowed repeats). It reports missing,
out-of-order and repeated steps per product cycle and a `product_completed` per product
(`verified` or `deviation`). Example graph `cylinder-inspect` adds a lid check at the
inspect-lid step.

## Alerts: one event manager per graph

Add **Event manager** (`result.event_manager`) to a graph; it needs no wires and gets every
event the graph emits. List rules in order (the first match wins): an event filter, a level
(`alert` act now, `warn` look soon, `info` stored for metrics), a message such as
`Hand in {zone}` and a cooldown per track, zone, subject or action. Matched events are saved;
`alert` and `warn` raise alert records that repeats within the cooldown add to.
`GET /v1/alerts?status=open`, `POST /v1/alerts/{id}/acknowledge` and `/close`.
Each new `alert`-level alert saves a clip of the seconds before it
(`GET /v1/alerts/{id}/clip`; newest `VI_EVIDENCE_KEEP` kept, default 500, 0 for none).
`VI_ALERT_WEBHOOK=https://...` posts each new alert as JSON (`VI_ALERT_WEBHOOK_LEVELS`,
default `["alert"]`). An enrolled edge pushes its alerts and their status to the cloud.
Plan: [docs/monitoring-plan.md](docs/monitoring-plan.md).

## Add a monitor in one step

Editor → **Add monitor** picks a ready group of nodes and Event manager rules (Safety:
restricted zone, do not touch, forbidden action; Action: count pieces, check at exit;
Procedure: taught procedure, zone procedure) and adds it under a name. It reuses the graph's
camera window, pose and detector instead of adding a second one, and colours the group.
Then draw the zones and set the question. Packs are JSON files in `configs/packs/`; the result
is a plain graph. `configs/graphs/station-full.json` is a station built from four packs.

## Models are a setting, not a node

Each function is one node (a function block) with a Model setting: Hands + body
(`inference.pose`) and Video embedding (`inference.video_embed`). Every model of a function
gives the same output, so changing the model keeps the wires and the other settings.
`uv run vi models` (or `GET /v1/models`) lists every model with its licence, source, the install
extra it needs and whether it is installed. The old per-model nodes (`model.rtmw`,
`model.mediapipe_pose`, `model.vjepa2`) are deprecated: hidden in the palette, still run in
saved and deployed graphs.

Vision-model questions use **Vision task** (Yes / No, State, Count or Actions, fixed answer
format, read strictly) or **Vision prompt** (your own prompt). The older vision nodes (Ask
about picture, Check answers, Picture at event, Observe, Validate answers, Check condition,
Observe actions) are hidden in the palette and still run in saved and deployed graphs.

## Live monitoring

1. Deploy a graph (Editor → Deploy), e.g. `desk-station`.
2. Open **Live**, set the source: `0` for the first USB camera, an `rtsp://` or `http(s)://`
   stream, or `video:<id>` to play an uploaded video as if it were a camera.
3. Press **Start**. Events are stored; counts, zones and the skeleton show over the camera.

Cameras are opened and closed on **Cameras → Devices** (**Open** / **Close**). Live opens
the cameras it needs when it starts and leaves them open when it stops; **Close** is refused
while Live (or an editor test run) uses the camera. The editor's **▶ Once** / **↻ Continuous**
reads only open cameras: open the camera on Devices first (Live need not run). A workflow's
camera id (e.g. `cam0`) is found in Live's camera list, then as a camera set up on Devices
under that name, then as Live's one source. When Live and an editor run both wait for the
in-process vision model, Live goes first.

Turn on **Auto** to start monitoring whenever the server starts (an edge PC after a reboot).
A new deployment restarts the live run by itself. Live monitoring runs on `VI_ROLE=edge` or
`all`, not on a cloud-only server.

## Edge and cloud

One edge PC per station runs Live; the cloud (`VI_ROLE=cloud`) holds deployments per station
and receives events. Only the edge calls out (https).

1. Cloud: `uv run vi devices add station-1 --name "Line 1 PC"` → a one-time code (24 h).
2. Edge (with `VI_STATION_ID=station-1`): `uv run vi edge enroll https://cloud.example.com <code>`.
3. Cloud: `uv run vi deploy graph.json --station station-1` (or `POST /v1/stations/station-1/deployments`).
   The edge deploys it within `VI_SYNC_S` seconds (default 10) and pushes its events.
4. Check: `uv run vi edge status` on the edge, `uv run vi devices list` on the cloud.

The cloud API has no login yet: keep it behind a VPN or an authenticating proxy.
A lost or stolen edge: `vi devices revoke <device-id>`.
The edge also downloads the taught sets its deployment uses; Live restarts when one changes.

Teach on a GPU machine: set `VI_TEACH_WORKER=queue` and the SQS settings on the server, share
its data folder with the GPU machine (e.g. EFS), and run `uv run vi worker` there.

## Metrics

The **Metrics** page turns stored events into numbers per hour, shift or day: counts,
distinct tracks, sums, means, medians, 95th percentiles, maxima, or share of time (e.g.
idle). Pick the events with the same filter as the logic nodes. Examples are copied in from
`configs/metrics`. Periods use the site calendar: `VI_TIMEZONE` (e.g. `Europe/London`;
empty = this machine's zone) and `VI_SHIFTS` (JSON list, default
`["06:00-14:00","14:00-22:00","22:00-06:00"]`).

## Draft a graph from a goal

Editor → **Draft**: write the goal ("count glasses put on the tray; alert if a cycle takes
over 90 s"), press Draft, review the result, then **Open**: the graph opens under a new
name, unsaved. Draw the zones it lists, Save, and Deploy yourself. The LLM never deploys
and is not part of the running graph.

Pick who drafts in the dialog's **Settings** (also `uv run vi assist test`):

| Provider | Needs |
|---|---|
| Local model (default) | An OpenAI-compatible server, e.g. Ollama (`ollama pull <model>`), and its model name. The prompt is about 8K tokens: give the server a context of 16K or more (Ollama: `OLLAMA_CONTEXT_LENGTH=16384`). |
| Claude API | An API key (saved in Settings or `ANTHROPIC_API_KEY`). |
| OpenAI API | An API key and a model name (`OPENAI_API_KEY` also works). |
| Claude subscription | Claude Code installed; sign in once with `uv run vi assist login claude`. |
| Codex | Codex CLI installed; `uv run vi assist login codex`, or set Login to Existing. |

Keys are never shown again after saving. Drafts are kept in `data/assist/drafts/`.

## Hand and body tracking

Needs the pose extra once: `uv sync --extra ml --extra pose` (`ml` gives RTMW the GPU).

The Hands + body node (`inference.pose`) outputs `pose` data (COCO 17 body points, 21 points
per hand, as shares of the camera frame) from the model chosen in its Model setting: MediaPipe
(Google, CPU; hands only, body lite, full or heavy) or RTMW (OpenMMLab RTMW + YOLOX person
detector, GPU; lightweight, balanced or performance). Model files download on first use to
`data/models` (`VI_MODEL_DIR`) and are checked against pinned SHA-256 hashes.

Run the example graph `pose-rtmw` or `pose-mediapipe` on a video in the Run page: the
skeleton is drawn over the video (Pose toggle) and a lane shows hands seen per frame.

## Find objects by name

Needs the ml extra once: `uv sync --extra ml`.

The Find objects node (`inference.detect`) returns boxes for the object names typed in
Prompts (e.g. `glasses`, `glasses case`), from the model in its Model setting: OWLv2 base
(default), Grounding DINO tiny or Florence-2 base. Weights download on first use from Hugging
Face at pinned revisions. Points from objects (`select.detection_points`) turns boxes into
tracked points with subject `object:<name>`, so the zone, counter and timer nodes work on
objects as they do on hands. Example graph `desk-objects` counts glasses put in the spot; the
Run page draws the boxes over the video.

Compare the detectors on your own frames:

```
uv run vi bench-detect template --video <file or video id> --prompts glasses "glasses case" --out labels.csv
# fill the present column with 1 or 0 (frames are saved next to the CSV)
uv run vi bench-detect run --labels labels.csv --out report.json
```

## Ask about a picture

Picture at event (`select.event_crops`) takes a picture when an event happens (e.g. 1 s after
glasses enter the spot); Ask about picture (`inference.ask_image`) asks a vision model any
question about it in the background; Check answers (`logic.answer_events`) reads the answer as
yes/no, a number, one of a list or free text and stores a `state_checked` event. Example graph
`desk-check`. Models: Qwen3-VL 2B in this process (needs `uv sync --extra ml`, about 4.4 GB GPU
memory) or Qwen3-VL 2B via Ollama (`ollama pull qwen3-vl:2b`; server address `VI_VLM_URL`).

To count products over a shift, use a counter on the object or zone events and a metric;
ask the vision model about what one picture shows.

**Results → Model calls** lists each vision-model call of Live and editor runs: the pictures
and prompt sent, the answer, and the verdict with its reason from the node that read it
(Check answers, Validate answers, Vision task, Vision prompt). Kept in server memory only
(newest 500 calls, 64 MB), gone on restart; `GET /v1/model-calls`.

**Live → Workflow** shows the running workflow with the end results per camera (verdict,
value, why) and, for any node, what it got and gave over the last 2 minutes; a result opens
the model calls behind it. Server memory only; `GET /v1/live/nodes`, `GET /v1/live/results`.

## This exact item

Box features (`inference.image_embed`, DINOv2) gives each detector box a feature vector;
Match examples (`logic.match_examples`) renames each box after the most similar item of an
example set, e.g. `model-a` / `model-b` for two kinds of glasses, or `unknown`. Add a few
cropped pictures per item:

```
uv run vi examples add --set glasses --label model-a --image a1.jpg a2.jpg
uv run vi examples add --set glasses --label model-b --video <file or video id> --ts 12.5 --box 0.4 0.6 0.6 0.8
uv run vi examples list
```

Example graph `desk-match` (needs a set `desk` with labels `my-glasses` and `my-phone`).

## Settings

Environment variables, or a `.env` file in the working folder.

| Variable | Default | Meaning |
|---|---|---|
| `VI_ROLE` | `all` | `edge`, `cloud` or `all` |
| `VI_DATA_DIR` | `data` | Runtime data: database, deployments |
| `VI_DATABASE_URL` | SQLite in `VI_DATA_DIR` | SQLAlchemy URL |
| `VI_STATION_ID` | `station-1` | Station name written on every event |
| `VI_VLM_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible server for the "via Ollama" vision models |
| `VI_BLOB_BACKEND` | `local` | `local` (`VI_DATA_DIR/blobs`) or `s3` (needs `uv sync --extra aws`) |
| `VI_S3_BUCKET`, `VI_S3_PREFIX` | empty | Bucket and key prefix for `s3` |
| `VI_QUEUE_BACKEND` | `memory` | Job queue: `memory` (this process) or `sqs` |
| `VI_SQS_QUEUE_URL` | empty | Queue URL for `sqs` |
| `VI_AWS_REGION`, `VI_AWS_ENDPOINT_URL` | empty | AWS region; endpoint of a stand-in (moto, LocalStack) instead of AWS |
| `VI_TEACH_WORKER` | `local` | `local`: the server runs teach jobs; `queue`: `vi worker` runs them (needs `sqs`) |
| `VI_SYNC_S` | `10` | Edge: seconds between deployment pulls and event pushes (once enrolled) |

## Docker

```bash
docker compose -f docker/compose.yaml up --build
```
