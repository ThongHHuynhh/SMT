# Visual intelligence MVP: audit and build plan

Goal: prove that a new physical procedure can be taught from 1 to 5 demo videos and monitored live with no code changes.
Smallest proof: the CLI experiment from section 23 of the spec, on one fixed camera, with measured F1.

## Environment found (measured 2026-11-30)

| Item | Found | Spec assumes |
|---|---|---|
| OS | Windows 11 Pro. WSL2 distro `Nvidia_SDKM_Ubuntu_22.04_JetPack_7.2.1`, stopped | Ubuntu |
| GPU | NVIDIA RTX PRO 500 Blackwell laptop, 6 GB VRAM, driver 597.13 | CUDA GPU, size not stated |
| Python | Not installed | 3.11 |
| Project folder | Empty, not a git repo | - |

## Audit findings

| # | Sev | Task | Current state / problem | Recommended state / solution | Next step |
|---|---|---|---|---|---|
| 1 | Critical | Hardware | Qwen3-VL-4B in bf16 needs about 9 GB for weights alone (estimate: 4.4B params x 2 bytes). It does not fit in 6 GB. The VLM and video encoder cannot stay loaded together. | Run on a Linux box with 24 GB or more of VRAM. Use the laptop for dev with Qwen3-VL-2B or 4-bit 4B, loaded on demand. | Answer question 1. |
| 2 | Critical | Core premise | Everything rests on one untested premise: frozen video embeddings from 1 to 5 demos separate fine-grained steps. The 90% macro F1 target has no evidence behind it. The spec says "measure first" but sets no pass bar and no fallback. | Make phase P2 a written go/no-go with a pass bar, a stop bar and ordered fallbacks. | Record data, run the baseline before any runtime or UI code. |
| 3 | Critical | Ground truth | Every metric in section 18 needs labelled videos. The spec lists test scenarios but has no recording protocol and no label format. | Per procedure: 5 teach, 3 validation, 8 test videos (4 with deliberate errors), 2 or more operators. Labels in one CSV: `video, step_id, start_s, end_s`. | Record procedure A first. |
| 4 | High | Step boundaries | Qwen3-VL timestamps on video are coarse. The spec feeds them straight into prototypes. | VLM proposes step names and order. Boundaries come from DTW alignment of demo embeddings, then human correction (JSON edit in CLI, UI later). | Build in P3. |
| 5 | High | Counting | YOLO needs per-product training. Grounding DINO is too slow to run every frame. Counting has no detector that works without training. | MVP counting: user-drawn ROI or line plus motion change, or a digital input. Grounding DINO at low rate only to confirm. | Measure count error in P4. |
| 6 | High | Scope | 7 pages, NL rule compiler, parallel steps, composite and sensor conditions, PLC, Postgres path, access control. Too much for an MVP. | MVP: CLI, runtime, process engine, SQLite, 3 pages (Teach and recipe edit, Live monitor, Review and analytics). NL compiler and the rest after P8. | Agree the cut. |
| 7 | High | Licenses | From memory, verify: Ultralytics YOLO is AGPL-3.0. DINOv3 has its own Meta license. Assembly101 is non-commercial. Qwen3-VL and Grounding DINO are Apache-2.0. ByteTrack is MIT. | Check each license file before use. No AGPL code in a product unless licensed. | Answer question 2. |
| 8 | Medium | Latency | "Under 3 s" with a 2 s window and N confirming windows at 0.5 s stride costs 2 + (N-1) x 0.5 s before inference. With N = 2 only 0.5 s is left. | Define latency as "action ends to event emitted". Measure on the target GPU. | Measure in P0 and P6. |
| 9 | Medium | Camera view | Frozen embeddings change with camera pose. The spec does not require the same view in teach and monitor. | Fixed camera per workstation, same pose for teach and monitor. Crop to the work area before encoding. | Write as a requirement. |
| 10 | Medium | OS | Spec targets Ubuntu. Dev machine is Windows. Blackwell GPUs need a PyTorch build for CUDA 12.8 or newer. | Develop in a fresh WSL2 Ubuntu distro (not the JetPack SDK one) so code runs unchanged on Linux. | Do in P0. |

Keep as written: teach/monitor split, deterministic engine, raw predictions separate from constrained ones, VLM as candidate evidence, no employee scoring.

## Build order

Each phase ends in a check. Do not start the next phase until the check passes.

| ID | Name | Deliverable | Pass check | Depends |
|---|---|---|---|---|
| P0 | Environment | WSL2 Ubuntu, uv, Python 3.11, PyTorch (CUDA 12.8+), transformers, git repo | Script loads V-JEPA 2 ViT-L and the chosen Qwen3-VL. Prints peak VRAM and latency per 2 s clip, 5 runs, median and spread. | Q1 |
| P1 | Data | Procedure A recorded and labelled | Script validates labels: no gaps or overlaps, every step present in each correct demo. | P0 |
| P2 | Recognition baseline (gate) | Window embeddings, kNN and prototype matching, unknown threshold tuned on validation set | Frame macro F1 and edit score on test videos, for 2 or more encoders (V-JEPA 2 vs a per-frame image encoder). Proposed gate: 80% or more continue, 60 to 80% try fallbacks, under 60% after fallbacks stop and rethink. | P1 |
| P3 | Teach pipeline | VLM step names and order, DTW alignment, recipe JSON with Pydantic validation, manual edit | Proposed: auto boundaries within 1 s of labels for 80% of steps. Recipe validates. | P2 |
| P4 | Process engine | Graph executor, cycle manager, counter. Pure code, no models. | Section 18 unit tests pass. Run on label streams first, then on P2 output. Report missing-step recall and deviation precision. | P2 |
| P5 | CLI experiment | `teach` makes a recipe from 3 demos. `monitor` writes `timeline.json` and `events.json` for a 4th video. | End to end on procedure A. All section 18 metrics reported. | P3, P4 |
| P6 | Live runtime | Camera thread, bounded queue, ring buffer, inference worker, async VLM worker. Video file as fake camera on the same path. | File-as-stream metrics match P5 within noise. 8 h soak with flat memory. Unplug and replug camera recovers. | P5 |
| P7 | App | FastAPI, SQLite, WebSocket, 3 pages | Teach, monitor and review driven in a browser. | P6 |
| P8 | Generalization | Procedures B and C | Code diff between procedure runs is empty. Metrics reported per procedure. | P7 |
| Later | Extras | NL rule compiler, tracking, PLC, Postgres, Docker | - | P8 |

### P2 fallbacks, in order

1. Crop to the work-area ROI.
2. Raise sampling FPS or window length.
3. Keep several prototypes per step (kNN), not one mean.
4. Add embeddings of hand crops.
5. Recipe-constrained smoothing (Viterbi), with raw predictions kept separate.
6. Train a linear head on frozen features. Foundation model weights stay unchanged.

## Open questions

1. Target hardware? Recommended: Linux box with 24 GB or more of VRAM for runtime, laptop for dev with the 2B VLM. Is the JetPack WSL distro a sign that the target is a Jetson?
2. Commercial product or internal tool? This decides the YOLO, DINOv3 and Assembly101 choices.
3. Which real station and procedure is procedure A, and can you record it now?
