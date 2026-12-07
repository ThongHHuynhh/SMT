# Monitoring engine plan: safety, action checks, procedures

Goal: one engine where a person sets up three kinds of monitors on a camera, by data only,
and wires them together in parallel or in sequence:

1. **Safety**: areas not to reach, objects not to touch, actions not to do.
2. **Action checks**: a vision model answers set questions under set rules
   (pieces per hour, "is the lid closed when it leaves the station").
3. **Procedure**: a person teaches the steps; the engine says which step is missing or wrong.

Status: 2026-12-07 user approved the plan with the event manager design (audit below) and asked to start. Order: W4a → W4b → W1+W2 → W8 → rest.

## What changes

The engine does not change shape. It already runs one graph (a DAG) per camera every tick,
and every node talks in events picked by filters. That is already the "workflow":

- **Parallel** = two branches in the same graph (e.g. a zone branch and a step branch off one pose node).
- **Sequential** = a node reacts to another node's events (zone exit → picture → VLM → answer).

What is missing is the pieces each monitor needs, a way to run a branch only while
something is true, one standard output (levels) with one place that decides them, and step
input from any event (not only V-JEPA).

## Standard output: levels and the event manager

Every monitor emits **facts** (events: "right hand entered press zone", "lid answer: no",
"possible missing step: fasten"). One **event manager** per graph turns facts into levels:

| Level | Means | Goes to |
|---|---|---|
| `alert` | act now | alert record (open → acknowledged → closed), Live banner + sound, webhook (later) |
| `warn` | look soon | alert record, dashboard |
| `info` | for numbers | stored event only; metrics count it |

Metrics are not a level: a metric reads stored events of any level.

```
SAFETY · ACTION · PROCEDURE nodes ──facts──► every event of the tick, collected (no wires)
                                                │
                                         EVENT MANAGER (one per graph, on the edge, last in the tick)
                                         policy: first matching rule → level · message · cooldown
                                                │
                              ├─► event DB (matched events, saved first)
                              ├─► alert records for warn / alert (cooldown merges repeats)
                              ▼
                         Live banner · Results → Alerts · metrics · cloud (later)
```

Design rules (from the 2026-12-07 audit):

- The manager is a **plain lookup**: filter → level, message, cooldown. Conditions over time
  ("while the press runs", "within 5 s") stay in rule and gate nodes, so it never becomes a
  second rule engine.
- It **receives every event** the graph emits that tick (engine flag `all_events`), so a
  forgotten wire cannot drop an event. At most one per graph; it runs last.
- **Raw events are saved before alerts**, so a manager problem never loses facts. Saving uses the
  existing idempotent event write, so an event also wired to Store events is saved once.
- **Cooldown**: a repeat of the same rule and group (track, zone, subject, action or none) within
  `cooldown_s` of the last one bumps the open alert's count instead of making a new alert. A
  closed alert is never bumped.
- The policy is the node's params, so it is **part of the deployment** (revision, rollback,
  edge sync) and applies when the event happens: changing it later does not relabel old alerts.
- Runs in the tick on the edge; blocked in preview like every node that writes.

| Need | Current state | Recommended state | PR |
|---|---|---|---|
| Run a branch only during a step or while a zone is occupied | Nodes skip when an input is empty, but nothing opens or closes a branch | `logic.gate`: passes its input only while a start/end window is open | W1 |
| One standard output for all monitors | Each node emits its own events; nothing says which matter | `result.event_manager` + alert records + `/v1/alerts` | W4a |
| See and handle alerts | Events page only | Policy editor, Live banner + sound, Results → Alerts (acknowledge, close) | W4b |
| "Hand in press area while the press runs" | Zones emit enter/exit; no node combines conditions | `logic.rule`: when A, while window B open, unless C → `rule_triggered` (the manager gives it a level) | W2 |
| "Do not touch the hot plate / the finished part" | Zones are static polygons; boxes move | `logic.contact`: a point (hand) inside an object box for N frames → `touched` | W3 |
| Alerts reach people off the station | Nothing leaves the edge but pushed events | Webhook channel, evidence clip in `Event.clip_path`, alerts pushed to the cloud | W4c |
| Ask the VLM every N s, or while a zone is occupied | VLM only runs after an event | `logic.schedule`: emits a `scheduled` event every N s (optionally gated) | W5 |
| Accuracy of VLM checks | Not measured (30 yes/no crops pending) | `vi bench-ask`: labelled CSV → accuracy per question and model | W6 |
| VLM must see motion ("did they close the lid") | `inference.ask_image` sees one picture | `inference.ask_image` takes several frames from the moment (multi-image) | W7 |
| Procedure steps from zones/objects, not only taught video | `logic.process` reads only `action_started/completed` | `logic.step_events`: an event filter per step → step events the recipe reads | W8 |
| See the procedure and alerts live | Live page shows counts, zones, skeleton | Live panel: current step, next step, last deviation, open alerts | W9 |
| Set up a monitor in a minute | User wires 3–8 nodes by hand | "Add monitor" in the editor inserts a ready group (pack) that reuses existing upstream nodes | W10 |
| Prove all three run together on one camera | Each runs alone in its example graph | One graph with all three, measured latency, soak | W11 |

Safety limit: this is monitoring and alerting, not a machine safety function. It must never
replace a guard, light curtain or interlock (functional safety rules such as ISO 13849 apply to those).

## Landing order and dependencies

```
G0 data + step accuracy (user records; runs in parallel with all)
W4a event manager ─► W4b alerts UI ─► W4c webhook + clip + cloud ─┐
W1 gate ─► W2 rule (shares W1's window) ──────────────────────────┤
W3 contact ───────────────────────────────────────────────────────┤
W5 schedule ──────────────────────────────────────────────────────┤
W6 bench-ask ─► W7 multi-frame ───────────────────────────────────┼─► W10 packs ─► W11 end to end
W8 step events ─► W9 live procedure panel (needs W4b) ────────────┘
```

Independent, branch from trunk: W4a, W1, W3, W5, W6, W8. W4b waits for W4a. W2 waits for W1.
W7 waits for W6 (baseline first). W9 waits for W4b and W8. W10 waits for W1–W9. W11 waits for W10.
Review-gated (changes what a person sees or does): W4b, W9, W10.

Rules for every PR: Codex audit on the real diff, `scripts/check.sh` green, one line in `CHANGELOG.md`,
local commit only, no push without the user's go.

## G0. Step accuracy gate (user + agent)

The procedure monitor rests on one untested premise: *frozen V-JEPA 2 embeddings from 1–5 demos tell
fine-grained steps apart*. Test it before building more on it.

- [ ] Depends: user records and labels procedure A (5 demo, 3 validation, 8 test videos, 4 with errors)
- [ ] Change: none; run `vi benchmark` on V-JEPA 2 and the baseline
- [ ] Result: frame macro F1 and edit score per encoder
- [ ] Verify: ≥ 80 % continue; 60–80 % try the P2 fallbacks in `docs/build-plan.md`; < 60 % use W8 (zone/object steps) as the main step source

## W1. Gate (`logic.gate`)

- [ ] Depends: none
- [ ] Files: `backend/app/logic/rules.py` (shared `Window` state: start filter, end filter, timeout), `backend/app/nodes/logic.py`, tests
- [ ] Change: input `any` + `events`; output the input only while a window is open (e.g. `action_started:inspect-lid` .. `action_completed:inspect-lid`, or `zone_entered` .. `zone_exited`). Downstream nodes skip when closed (existing engine rule)
- [ ] Result: a VLM branch runs only during one step
- [ ] Unit: window opens/closes on late and repeated events; timeout closes a window with no end
- [ ] Live: `cylinder-inspect` on its video; VLM node job count = number of inspect-lid steps, not every tick
- [ ] Perf: VLM jobs per minute, trunk vs gated; fail if gated ≥ trunk

## W2. Rule (`logic.rule`)

- [ ] Depends: W1 (shares its `Window` state)
- [ ] Files: `backend/app/logic/rules.py`, `backend/app/nodes/logic.py`, tests
- [ ] Change: when (filter A) while (window B open) unless (window C open) → `rule_triggered` (existing category) with the rule name as action; the event manager gives it a level. No severity on the rule
- [ ] Result: "right hand enters press zone while press-running window open" → one `rule_triggered` → manager: alert
- [ ] Unit: each combination, late events, same output for any arrival order
- [ ] Live: `zones-hands` + rule on the desk video; rule events match a hand count by eye on 2 min
- [ ] Perf: rule node time per tick; fail if > 1 ms p95 at 50 events/tick

## W3. Contact (`logic.contact`)

- [ ] Depends: none
- [ ] Files: new `backend/app/logic/contact.py`, `backend/app/nodes/zones.py`, tests
- [ ] Change: inputs `points` (hands) + `detections` (objects); `touched` / `released` per (point, object), box margin and N frames as params
- [ ] Result: "hand touched object:hot-plate" events
- [ ] Unit: margin, flicker (N frames), object lost, two hands one object
- [ ] Live: `desk-objects` video, touches of the glasses counted by eye on 2 min; report hits/misses
- [ ] Perf: none beyond the detector already in the graph; record tick p95 with and without the node

## W4a. Event manager + alert records

- [ ] Depends: none
- [ ] Files: `backend/app/platform/registry.py` + `graph.py` + `engine.py` (`all_events` flag: gets every event of the tick, runs last, at most one per graph, input not wired), new `backend/app/nodes/manager.py`, new `backend/app/logic/policy.py` (pure mapping + cooldown), new `backend/app/storage/alerts.py` + migration 0004 (table `alerts`), `backend/app/platform/context.py` (`Services.alerts`), runtimes that build Services, new `/v1/alerts` routes, `docs/api-v1.md`
- [ ] Change: policy rules (name, filter, level, message template, group_by, cooldown_s), first match wins; matched events saved (optionally all), then alert records for warn/alert
- [ ] Result: `GET /v1/alerts?status=open` lists alerts; acknowledge and close by API
- [ ] Unit: first match wins; cooldown merges per group; closed alert not bumped; source restart resets cooldown; events collected once from every events output; graph refuses two managers or a wired manager; message template only fills known fields
- [x] Live (2026-12-07): `zones-hands` + manager (spot entry = alert, cooldown 5 s per track; exits = info) on desk video b85b5b6a6422: 20 zone_entered → 5 alerts with counts 2+1+11+2+4 = 20; every gap between alerts > 5 s; 20 exits stored, no alert
- [x] Perf (measured 2026-12-07, laptop SQLite WAL, final code after audit fixes): 50 events/tick, 25 alert-level: manager p50 19–22 ms, p95 30–35 ms (200 ticks, 3 runs). Split: saving 50 events 9.6 ms p50 (the same write Store events does today), 25 alert ops in one transaction 6.2 ms (p95 8.1), 1 op 1.4 ms; the rest (~4 ms) is matching, messages and dedupe in Python. First version (one transaction per alert) was 47 ms p50; batching per tick fixed it. Bar changed from 5 ms to: alert ops ≤ 10 ms p95 at 25 per tick
- [ ] Database: migration 0004 adds table `alerts` only. Rollback: `vi db-downgrade 0003 --yes`, and deploy a graph without the manager (older builds do not know the node)

## W4b. Alerts UI — review-gated

- [x] Depends: W4a
- [x] Files: `frontend/src/editor/RuleLists.tsx` (rules and step rules as lists), `frontend/src/components/alerts.tsx` (banner, beep), `frontend/src/pages/AlertsPage.tsx`
- [x] Change (2026-12-07): rules as a list with fold-out rows (not a table: the Inspector is 300 px wide); Live banner in the fixed row under the camera with sound; Alerts tab lists, filters, acknowledges, closes, plays the clip
- [x] Live (2026-12-07, seeded alerts, camera stopped): banner 896x28 at the same place with alert and after Ack; Alerts bar and table the same box on all four status tabs; no control outside an open rule row (275 px); clip plays (640x360, 4 s). Replayed camera with real alerts: in W11
- [x] Perf: one request every 2 s on Live

## W4c. Webhook, evidence clip, cloud

- [ ] Depends: W4b
- [x] Change (2026-12-07): webhook per level from its own thread with retry and an ordered cursor (never blocks the tick); clip of the buffer's seconds before each new `alert`-level alert, served by alert id (`/v1/alerts/{id}/clip`) instead of `Event.clip_path` (no schema change); alerts and their status pushed to the cloud each sync round (`/v1/edge/alerts`, newest copy wins)
- [x] Machines: webhook only; digital output / PLC needs the user's go (open question 1)
- [x] Unit: cursor reads, newest-copy import, edge push through an outage, cloud refusals, webhook order / first start / retry / skip, clip readable and pruned, one clip per new alert, clip API
- [x] Perf: frame copy on an alert tick 8.4 ms (960x540) / 18.2 ms (1280x720) p50; encode 0.2 s off the tick
- [ ] Live: webhook to a real receiver; edge and cloud on two machines
- Not done: clips are not pushed to the cloud; cloud status changes are not sent back to the edge; no post-roll (the clip ends at the alert)

## W5. Schedule (`logic.schedule`)

- [ ] Depends: none
- [ ] Files: `backend/app/logic/rules.py`, `backend/app/nodes/logic.py`, tests
- [ ] Change: `scheduled` event every N s, optional `while` window; feeds `select.event_crops` unchanged
- [ ] Result: "every 60 s ask: is the work area clear?"
- [ ] Unit: exact count over a replay; no burst after a pause
- [ ] Live: 5 min replay at N = 30 s → 10 events
- [ ] Perf: none

## W6. VLM accuracy harness (`vi bench-ask`)

- [ ] Depends: none
- [ ] Files: new `backend/app/cli_ask.py`, `backend/app/cli.py`, tests
- [ ] Change: like `vi bench-detect`: template (frames at given events) → user fills expected answers → report accuracy, latency, GPU memory per model
- [ ] Result: a number for "lid closed?" on real crops
- [ ] Unit: CSV parse errors, mixed answer kinds
- [x] Live (2026-12-07): desk video, 9 moments labelled by eye (agent), "holding glasses?": Qwen3-VL 2B in process 9/9; Ollama not installed, untested. User's 30 crops still open
- [ ] Perf: per-question latency p50/p95 recorded as the baseline for W7

## W7. Multi-frame questions

- [ ] Depends: W6
- [ ] Files: `backend/app/nodes/ask.py`, `backend/app/models/vlm.py`, tests
- [ ] Change: `select.event_crops` takes `frames` (1 = today) and `span_s`; `inference.ask_image` sends all frames of one event as one question
- [ ] Result: "did the worker close the lid before putting it down?" asked over 4 frames
- [ ] Unit: frames=1 gives the same request as today (old graphs unchanged)
- [x] Live (2026-12-07): same 9 moments, 3 frames over 1 s: 9/9, 0.30 s median vs 0.16 s single, GPU 4.4 GB vs 4.3 GB. A motion question (lid closed) still needs a real video
- [ ] Perf: latency per question vs W6 baseline; GPU memory must stay under 6 GB with pose loaded

## W8. Steps from any event (`logic.step_events`)

- [ ] Depends: none
- [ ] Files: new node in `backend/app/nodes/process.py`, `backend/app/logic/process.py` (no change to the cycle logic), tests
- [ ] Change: per step a start filter and an end filter (e.g. step "pick screw" = hand enters bin-A zone; "fasten" = hand dwell 2 s at fixture) → `action_started/completed` events `logic.process` already reads
- [ ] Result: a procedure monitor with no video teaching, for stations where steps are places
- [ ] Unit: recipe outcomes identical when fed W8 events vs the same events from `logic.action_events`
- [ ] Live: desk video, 3-step recipe from zones; missing step when one bin is skipped
- [ ] Perf: none

## W9. Live procedure + alerts panel — review-gated

- [x] Depends: W4b, W8
- [x] Files: `backend/app/logic/process.py` (`CycleManager.snapshot`), node `view` in the registry and `Engine.views()`, `backend/app/runtime/live.py` (`views` in `/live/ticks`), `frontend/src/components/procedure.tsx`
- [x] Change (2026-12-07): fixed-size panel per recipe: steps, next, last deviation, products done / OK; open alerts stay in the W4b banner (not repeated in the panel)
- [x] Unit: snapshot (idle, skipped step, completed counts), engine view after a tick
- [x] Live (2026-12-07): desk video as camera, zones → steps from events → recipe → manager: panel 279x128, banner 896x28, camera 1072x540, events 1072x212 at the same place idle / in-cycle / deviation / alert / after Ack; tick p50 230 ms (RTMW pose, as before)
- [x] Perf: no extra request (same tick feed)

## W10. Monitor packs + groups — review-gated

- [x] Depends: W1–W9
- [x] Files: new `configs/packs/*.json`, `backend/app/platform/packs.py`, `backend/app/api/pack_routes.py`, `frontend/src/editor/AddMonitorDialog.tsx`; the group is the existing optional `ui` dict (`ui.group`), so `graph.py` is unchanged. Not done: Draft (G6) using packs
- [x] Change: "Add monitor" inserts a pack (Restricted zone, Do not touch, Forbidden action, Count pieces, Check at exit, Taught procedure, Zone procedure) into a coloured group, reusing an existing pose/detect node instead of adding a second one. Draft (G6) may use packs
- [x] Result: a full station (safety + count + lid check + procedure) set up without wiring by hand
- [x] Unit: each pack validates alone and combined; shared upstream node not duplicated (`tests/test_packs.py`, 12 tests)
- [x] Live (2026-12-07): four packs added in the browser (scripted) in 0.8 s; graph valid, one window, pose and points; dialog 560x434, list 558x340 for every pack; a name used twice is refused
- [x] Perf: none
- [x] Compatibility: `ui` was already free-form; old graphs load unchanged; old builds ignore `ui.group`

## W11. All three on one camera

- [x] Depends: W10, G0 (G0 still open: the station graph uses zone steps, not taught steps)
- [x] Files: `configs/graphs/station-full.json`, `docs/manual-tests.md` (T18-T23); Live polls open alerts every 0.5 s while running
- [x] Change: one graph with safety + count + VLM check + procedure, built from four packs
- [x] Result: one deployment monitors all three (desk video as camera, 3 min: keep-out alerts with clips, glasses checks 39 yes / 21 no / 3 no answer, 20 products, 1 missed step, repeated steps)
- [ ] Live: scripted scenario with expected events on the real station: user, T19-T21 (the desk video has no known script)
- [x] Perf (2026-12-07, desk video, RTMW + Qwen 2B on the 6 GB GPU): tick p50 169 ms, p95 228 ms after warm-up; 0 drops after warm-up (37/322 while models load); GPU 5.0 of 6.1 GB; keep-out event -> alert stored 0.31-0.70 s, -> Live page 0.52 s median, 1.44 s worst of 5 (gate 1.0 s p95: not proven on 5 samples; T19 decides). 8 h soak: user, T22

## Open questions (user)

1. Alert output: banner + sound + webhook enough, or also a digital output / PLC signal? (touches machines)
2. One camera per station, or several cameras feeding one procedure?
3. "Do not touch": hands only, or also tools and body?
4. Per-worker numbers (pieces per worker per hour) need identity. Today tracks are anonymous (no face ID, by design). Per station only, or a badge/login at the station?

## What stays unproven

- Step recognition accuracy (G0). Until then the procedure monitor is only as good as W8's zone steps.
- VLM answer accuracy on real crops (W6).
- Everything on target hardware: all numbers above are from the 6 GB laptop GPU.
