# Project Tracker — GNMGaussianAvatar

Updated: 2026-12-20

## Current position

**Active — 512×512 backend comparison is next.** No garden dataset was
downloaded. Existing large-scene references are not being run.

## Milestones

| ID | Milestone | Status | Evidence / exit condition | Estimate remaining |
|---|---|---|---|---:|
| M0 | Isolated repo and source pins | In progress | Repo exists beside GNMFaceFactory; GNM, msplat, mpsplat, and MetalSplat revisions pinned. Commit and reproducibility audit pending. | 10 min |
| M1 | Existing GNM fit baseline | Partial | Reused shared identity NPZ with exactly one shared 253-D identity across three views; 383-D expression arrays present. Re-run baseline timing/memory in this repo. | 15–30 min |
| M2 | GNM-bound Gaussian adapter | Partial pass | NumPy and PyTorch MPS unit checks pass. 22.5k probe splats evaluated across neutral, smile, jaw, blink, asymmetric, and three fitted views. Signed-distance regional penetration gate remains open. | 30–60 min |
| M3 | Metal render comparison at 512×512 | Not started | Render same 26,701-Gaussian GNM head with mpsplat and MetalSplat. Record warm FPS, per-process peak RSS, image metrics, and inspect both outputs. | 20–30 min |
| M4 | Dynamic deformation comparison | Partial at 256×256 | GNM expression and pose states render; 4-second diagnostic video was inspected. It is flat-colored and not a final visual result. At 512, measure deformation separately from render time. | 30–60 min |
| M4a | Real-time deformation optimization | Not started | Profile the current ~35 ms deformation path; target 15 ms GNM + attachment update without sacrificing quality. Record synchronized median/p95 latency and peak RSS. | Estimate after profiling |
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
- MetalSplat render at 256×256: 26,701 splats; steady render-only rate about
  770–800 FPS after warm-up. This excludes GNM deformation and is not the
  requested 512×512 end-to-end result.
- `mpsplat` imports successfully in the M5 PyTorch MPS environment. No 512×512
  head render has been measured yet.
- `msplat` 1.1.4 completed a 1,500-step Metal smoke training on the three
  character views at 300×410. Held-out profile PSNR was 2.35 dB / SSIM 0.00054;
  this failed appearance check and is not being represented as a good head fit.

## Open issues

- Complete the identical-input 512×512 mpsplat vs MetalSplat benchmark.
- The current adapter benchmark measures MPS but does not measure per-process
  GPU utilization or MPS device-memory peak.
- Calibrate the reference cameras from the saved GNM fit before appearance
  optimization; guessed camera poses caused the poor held-out run above.
- Replace flat palette rendering with trained Gaussian appearance and verify
  likeness against the original views.
- Render and inspect final expression and head-rotation video after visual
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
