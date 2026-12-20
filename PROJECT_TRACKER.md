# Project Tracker — GNMGaussianAvatar

Updated: 2026-12-20

## Current position

**Active — backend comparison has a measured baseline; full avatar acceptance remains open.**
The current render is a flat-color geometry probe, not a photoreal appearance
result. No scenery dataset is part of the active work.

## Milestones

| ID | Milestone | Status | Evidence / exit condition | Estimate remaining |
|---|---|---|---|---:|
| M0 | Isolated repo and source pins | Complete | Independent GitHub repo; GNM, msplat, mpsplat, and MetalSplat revisions pinned. Reproducible commands are in README. | — |
| M1 | Existing GNM fit baseline | Partial | Reused shared identity NPZ with exactly one shared 253-D identity across three views; 383-D expression arrays present. Re-run baseline timing/memory in this repo. | 15–30 min |
| M2 | GNM-bound Gaussian adapter | Partial pass | NumPy and PyTorch MPS unit checks pass. 22.5k probe splats evaluated across neutral, smile, jaw, blink, asymmetric, and three fitted views. Signed-distance regional penetration gate remains open. | 30–60 min |
| M3 | Metal render comparison at 512×512 | Baseline complete | Same 26,701 Gaussian arrays, 512×512 camera, and zero radius clipping. MetalSplat 456.5 renderer FPS; mpsplat 7.67 FPS. Both outputs visually inspected; parity metrics recorded. | — |
| M4 | Dynamic deformation comparison | Partial | 120 changing jaw-drop frames at fixed head pose. MetalSplat 141.8 delivered FPS (7.03 ms p50 / 7.26 ms p95); mpsplat 7.27 FPS (137.29 ms p50 / 139.44 ms p95). This is a short diagnostic, not the required 60-second changing-expression-and-pose run. Flat-color only. | 30–60 min |
| M4a | Real-time deformation optimization | Partial pass | Refreshed hot-path timing: GNM NumPy mesh evaluation 2.16 ms p50; MPS attachment update 2.95 ms p50; combined 5.10 ms p50 for 26.7k splats. This is below the 15 ms engineering target in this benchmark, but no 60-second profile or pose stress test has passed. | 30–60 min |
| M4b | Reference expansion and camera calibration | Not started | Target 8–12 consistent views; validate shared identity, calibrated reprojection residuals and held-out view/expression split before expensive fitting. Three existing views remain smoke-test inputs. | Estimate after calibration audit |
| M4c | Audio-to-GNM controller | Not started | Evaluate Wav2ARKit or compatible alternative, calibrate to native GNM parameters, validate expression controls, lip sync and streaming latency. Keep identity fixed. | Estimate after controller smoke test |
| M5 | Photorealistic appearance training | Not started | Optimize GNM-attached splats against reference views; retain one view and expression set for holdout. Report PSNR/SSIM and independent visual review. | 2–4 h |
| M6 | Animation and novel-view validation | Not started | 180-degree rotation, expressions, talking head, held-out camera. Confirm no detachments/penetrations. | 2–3 h |
| M7 | Final delivery | Not started | Watch final video; save checkpoint, final images/video, memory and FPS reports, guide, and quality report. | 1–2 h |

## Measured evidence to date

- Four attachment unit tests pass, including a live PyTorch MPS case.
- GNM + attachment smoke run: 22,500 probe Gaussians; expression update
  typically about 35 ms per state after warm-up on MPS; first neutral state
  includes initialization overhead. Process peak RSS: about 1.56 GB.
- Identical-input 512×512 renderer baseline, 26,701 splats, zero radius clip,
  tile size 16, 120 measured frames each: MetalSplat 456.50 FPS, 1.57 GB peak
  process RSS; mpsplat 7.67 FPS, 1.59 GB peak process RSS. First completed
  shader/render frame was 11.7 ms for MetalSplat and 146.0 ms for mpsplat.
  Peak RSS is not GPU-memory use.
- Render parity: PSNR 45.06 dB, global SSIM 0.99968, mean absolute RGB error
  0.00108, silhouette IoU 0.98657. The outputs show the same simple flat-color
  head with small edge/softness differences. Visual parity is not photorealism.
- Dynamic jaw-only diagnostic at 512×512: MetalSplat 141.85 delivered FPS over
  120 changing-expression frames (7.03 ms p50, 7.26 ms p95); mpsplat 7.27 FPS
  (137.29 ms p50, 139.44 ms p95). MetalSplat clears 30 FPS in this short
  jaw-only fixed-camera run; the 60-second expression + pose acceptance gate
  has not been tested.
- Current deformation hot path: GNM NumPy p50 2.16 ms; MPS attachment update
  p50 2.95 ms; combined p50 5.10 ms. These are separate from renderer latency.
- Both 512×512 outputs were opened and visually inspected. They are blurred,
  flat palette probes with no trained texture or hair and cannot pass the
  photorealistic avatar objective.
- `msplat` 1.1.4 completed a 1,500-step Metal smoke training on the three
  character views at 300×410. Held-out profile PSNR was 2.35 dB / SSIM 0.00054;
  this failed appearance check and is not being represented as a good head fit.

## Open issues

- Extend the MetalSplat dynamic run to at least 60 seconds with changing
  expression and head pose; record dropped frames, median/p95, and RSS.
- mpsplat misses 30 FPS by about 4.1× even with radius clipping disabled; do
  not use it as the real-time backend unless its rasterizer is improved.
- Per-process GPU utilization and MPS device-memory peak are unavailable in
  the current renderer APIs; device-level telemetry remains unreported.
- Calibrate the reference cameras from the saved GNM fit before appearance
  optimization; guessed camera poses caused the poor held-out run above.
- Replace flat palette rendering with trained Gaussian appearance and verify
  likeness against the original views.
- Add region-specific attachment and penetration checks, including frame
  orientations (the current render parity loop updates centers and scales;
  quaternion deformation is not yet applied in this loop).
- Acquire and calibrate 8–12 consistent reference views before training.
- Implement native GNM audio-driven control and validate actual rendered
  speech synchronization.
- Render and inspect the final expression and head-rotation video after visual
  quality improves.

## Additional acceptance gates

- M2/M6 anatomical gate: inspect region-specific attachments, local-frame
  transforms, degeneracy, non-finite state, unintended penetration and
  detachments for inner/outer lips, eyelids, eyeballs, teeth and tongue during
  extreme and asymmetric expressions. A neutral render alone cannot pass.
- M5 appearance gate: use 8–12 consistent reference views as the target; no
  expensive training before identity/camera validation and holdout selection.
  Report training and held-out results separately; label expressions without
  independent reference as qualitative.
- M6 real-time gate: 512×512 changing facial expression and head pose for at
  least 60 seconds on M5 16 GB; sustained ≥30 delivered FPS. Per-frame
  engineering targets: controller 3 ms, GNM deformation and attachment 15 ms,
  Gaussian rendering 10 ms, overhead 5 ms (total 33 ms). Record median/p95
  end-to-end latency, dropped frames, and peak process RSS. Measure the real
  streaming audio path separately from precomputed animation.
- M4c/M6 speech gate: evaluate actual audio-aligned lip movement and
  articulation, including closures, vowels, visible tongue and teeth;
  report buffering/look-ahead and distinguish live from offline operation.

The additional milestones are not yet validated. Re-estimate the overall
schedule after reference calibration, profiling and controller smoke tests;
the earlier estimate did not separately budget these new gates.

## Change log

- 2026-12-20: Added the project charter and this tracker. Recorded current M5
  measurements and negative-control held-out metrics without assigning
  unsupported quality scores.

- 2026-12-20: Added reference coverage/calibration, deformation performance,
  audio-to-GNM control, and anatomical attachment acceptance gates. Existing
  benchmark measurements and milestone status retained.

- 2026-12-20: Completed matched 512×512 baseline and short jaw-only end-to-end
  benchmark for both renderers. Recorded parity numbers and visual limits;
  full-duration motion, 8–12-view calibration, audio control and anatomy gates
  remain open.
