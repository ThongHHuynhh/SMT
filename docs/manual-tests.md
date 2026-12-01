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
