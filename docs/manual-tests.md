# Manual tests (to do by the user)

Tests that need the real station, a real camera, an account or a human count. Each row
says what to do, what to note down, and what "pass" means. Tick and date them here.

| # | Test | How | Note down | Pass when |
|---|---|---|---|---|
| T1 | M1 count accuracy (recorded) | Record 1-2 min at the desk: put the glasses down in one marked spot N times (count them). Upload on Run, draw the spot zone on the `desk-station` graph, run it | Your count N; `placements` final count; tune `min_gap_s` if needed | Counted = N (or within 1 per 20) |
| T2 | M1 live, real camera | Deploy `desk-station`; Live → source `0` (laptop webcam) or the station camera; Start; place the glasses N times | N vs the Counts panel; any dropped ticks or camera errors | Count matches; camera stays connected |
| T3 | Camera unplug / replug | During T2, unplug the USB camera 30 s, plug it back | Events page: camera_disconnected / camera_reconnected; Live keeps counting after | Both events stored; counting resumes |
| T4 | Full shift | Run T2 for one shift with Auto on; reboot the PC once | Metrics → placements per hour vs your tally for 2-3 hours; memory and dropped ticks on Live | Hourly counts match; monitoring restarts after reboot |
| T5 | Metrics calendar | Set `VI_TIMEZONE` and `VI_SHIFTS` for the site; open Metrics | Shift boundaries and labels | Periods match the real shifts |
| T6 | Step recognition (F2/F3 gate) | Label 3 demo + 3-5 test videos of one procedure on the Label page; `vi teach`, `vi benchmark` | macro F1, edit score | Decide whether step recognition is good enough |
| T7 | Local model (G6) | Install a local model server (e.g. Ollama), pull a model, set its context to 16K+ (`OLLAMA_CONTEXT_LENGTH=16384`); Editor → Draft → Settings: model name, Test, then Draft | Whether drafts compile; time per draft | A described goal gives a graph that validates |
| T8 | Claude subscription (G6) | `uv run vi assist login claude` (opens Anthropic's sign-in); provider Claude subscription; draft a goal | Draft quality, time | Draft validates |
| T9 | Codex (G6) | `uv run vi assist login codex`, or use your existing Codex login; provider Codex; draft a goal | Draft quality, time | Draft validates |
| T10 | Claude API / ChatGPT API (G6) | Paste an API key in the assistant settings; Test; draft a goal | Draft quality, cost on the vendor dashboard | Draft validates |
| T11 | Licences before commercial use | Check RTMW training-data licence (Cocktail14) | Outcome | Allowed, or switch to MediaPipe |
| T12 | Object count (G5b) | Same recording as T1; Run with `desk-objects` (draw the spot zone if your desk differs) | `placements` count vs your N and vs `desk-station` (hands) | Objects count = N, closer than the hand count |
| T13 | Detector choice (G5b) | `uv run vi bench-detect template --video <video> --prompts glasses "glasses case" --out labels.csv`; open the saved frames, fill `present` with 1/0; `uv run vi bench-detect run --labels labels.csv --out report.json` | Precision, recall, ms per frame per model | Pick the model with the best recall at an acceptable speed |
| T14 | State check (G5c) | Run `desk-check` on 2-3 recordings where the answer is sometimes "no" (e.g. glasses taken away within 1 s); Events page, hover the Verification cell | Model answer vs what you saw, per check (aim for 30) | 27 of 30 right or better |
| T15 | Number / choice answers (G5c) | In `desk-check`, set Check answers to kind `number` and the question to "How many pairs of glasses are on the desk? Answer with a number."; run | Number per check vs what you saw | Right on most checks; otherwise keep counting with counters |
| T16 | This exact item (G5d) | Crop 3-5 pictures of each of your two similar glasses; `uv run vi examples add --set desk --label my-glasses --image ...` (and a second label, e.g. `other-glasses`, plus `my-phone` for the example graph); Run `desk-match` on a video using both pairs | Box names on the Run page vs the real pair, on 30 boxes | 27 of 30 right or better |
| T17 | Ollama (G5c option) | Install Ollama, `ollama pull qwen3-vl:2b`; in `desk-check` set Ask about picture's Model to "via Ollama"; Live with the desk video as camera | Answers, Live tick time vs the in-process model | Answers come back; ticks stay at the stride |
