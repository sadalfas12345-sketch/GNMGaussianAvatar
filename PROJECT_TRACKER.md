# Project Tracker — GNMGaussianAvatar

Updated: 2026-12-22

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
| M4a | Real-time deformation optimization | Partial pass | Full official GNM identity/expression/root-yaw call on PyTorch MPS plus attachment update: 12.30 ms p50 for 26.7k splats in the 60-second run. MPS GNM output matches NumPy with maximum vertex error 4.5e-8 m. | 30–60 min |
| M4b | Reference expansion and camera calibration | Calibration gate passed; holdout audit partial | Nine generated candidate views; GLR V4 detected all nine with 729 points each on LiteRT Metal. Shared-identity GNM PnP calibration passes predeclared thresholds for all nine: inlier fraction ≥0.60, median ≤4 px, p95 ≤8 px. These are generated candidates, not captured footage. | 30–60 min |
| M4c | Audio-to-GNM controller | Offline prototype measured; visual gate open | Wav2ARKit produced 133 learned 52-channel frames from 4.42 s speech in 99.5 ms. Official OpenXR-to-GNM conversion and PyTorch MPS/MetalSplat rendered a 34,748-Gaussian clip at 99.2 FPS (9.70 ms p50 / 10.09 ms p95); peak process RSS 1.60 GB. Audio-derived jaw gain 3 and lip gain 1.5 made speech more visible, but inspection shows colored inner-mouth splats leaking around the cheeks. This is a failed diagnostic. A per-frame outer-surface Metal depth render reduced interior Gaussian visibility 24.84%→1.20%, but the inspected clip still has broken mouth detail. No streaming or ground-truth sync test. | 2–4 h |
| M4d | Expression reference registration | Single open-vowel reference calibrated; appearance transfer failed | Generated one same-camera open-vowel reference, ran official GLR V4, refit the fixed camera from 437 stable-point inliers, and optimized seven OpenXR mouth channels. Across 99 mouth landmarks, median reprojection error fell from 9.01 px to 2.27 px and p95 from 11.73 px to 4.18 px. Color transfer still leaks onto the cheeks in animation and is rejected. This is one generated expression view, not an independent validation set. | 1–3 h |
| M5 | Photorealistic appearance training | In progress; visual gate failed | Matched 250-step 512×545 MPS fits: degree-0 RGB 27.15 dB / 0.8829 SSIM, 38.72 s, 815 MB RSS; degree-1 SH 26.96 dB / 0.8881 SSIM, 38.96 s, 816 MB. SH gains 0.0053 SSIM but loses 0.19 dB PSNR. A 500-step SH follow-up took 78.56 s / 816 MB and lowered held-out PSNR by 0.14 dB; SSIM rose only 0.0005 while background opacity spill increased 8.1%→11.6%. The watched reference/250/500 comparison shows stronger scalp speckling at 500 steps. More iterations do not fix the appearance. Proxy offset restriction (5 mm cap) reduced held-out SSIM by 0.0111; same-budget in-frame weighted hair sampling was visually unchanged and scored 0.0011 SSIM below uniform; adding a 3 px depth test improved the profile sample-coverage diagnostic by 1.3 points but remained 0.0009 SSIM below uniform. No score assigned. See `evidence/appearance/rgb_vs_sh_degree1_512_three_views.png`, `evidence/appearance/degree1_render_coverage_diagnostic.png`, `evidence/appearance/sh_degree1_250_vs_500_holdout.png`, plus `evidence/appearance/proxy_offset_bound_comparison.png`, `evidence/appearance/hair_sampling_proxy_comparison.png`, and `evidence/appearance/hair_sampling_visibility_proxy_comparison.png`. | 4–8 h, uncertain |
| M6 | Animation and novel-view validation | Partial; flat-color 60-second gate passed | MetalSplat sustained the existing 60-second changing GNM jaw + head-yaw loop at 512×512: 124.65 FPS, p50 7.18 ms, p95 12.42 ms, zero frames over 33.33 ms, 1.66 GB peak process RSS. The larger 34,748-Gaussian offline speech loop reached 99.2 FPS over 4.42 seconds; it has not passed the 60-second gate and its actual video fails mouth-appearance review. Full appearance, streaming audio, 180-degree sweep and final visual gate remain open. | 3–6 h after M5 |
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
- Full official GNM PyTorch MPS identity/expression/root-yaw calls matched
  NumPy output with maximum vertex error 4.47e-8 m across neutral, smile, jaw,
  blink, asymmetric and head-yaw states. The MPS GNM median was 3.74 ms across
  those states, so it is correct but not faster than the roughly 2.26 ms NumPy
  median on this mesh.
- 60-second changing jaw + root-yaw benchmark using full GNM PyTorch MPS:
  7,474 frames, 124.65 delivered FPS, 7.18 ms p50 / 12.42 ms p95, zero frames
  over 33.33 ms, 1,659,338,752 bytes peak process RSS. This validates the
  controller-free deformation/render loop, not speech or final appearance.
- Nine candidate references ran through official GLR V4 `vit_large`; all nine
  produced 729 landmarks and visible overlays. LiteRT logged its GPU Metal
  accelerator as registered. Per-image detection and inference took 2.74–4.34
  s; model and detector initialization took 0.27 s; peak process RSS was 3.51
  GB.
- Shared-focal camera fitting to the existing GNM identity passed 9/9 views.
  Inlier fractions range 0.727–0.900, median inlier reprojection error 2.44–
  2.78 px, and p95 5.19–6.63 px. Regional residuals are in the report. The
  camera fit did not change identity or train appearance.
- Low-resolution appearance pilot: 26,701 attached Gaussians, 8 training
  views, 100 iterations, all 8 training views sampled each step, 128×136 MPS.
  With view_04 held out, the held-out three-quarter result was 28.92 dB PSNR /
  0.9357 SSIM. Visual inspection confirms the shape and view are plausible but
  soft and not photoreal. In a separate profile holdout, the result was only
  14.89 dB / 0.5104 SSIM and visibly failed the hair silhouette. Both outcomes
  are retained as positive/negative validation cases, not final quality scores.
- The 128px trained checkpoint was re-evaluated with official GNM OpenXR
  conversion for neutral, smile, jaw-open, blink and asymmetric smile. All five
  renders show the expected native GNM movement; visual detail remains too soft
  for acceptance. Comparison: `evidence/appearance/deformation_smoke_128.png`.
- 512px appearance iteration: 26,701 splats, 8 views, 250 iterations per
  variant, 8 views per optimization step, MPS. The broad bounded-offset model
  took 38.70 s and reached 27.56 dB / 0.8796 SSIM on a withheld three-quarter
  view. The profile was in training and remains visibly artifacted. Restricting
  offsets to 5,265 dark skin-surface splats took 39.00 s and reduced the
  withheld result to 25.67 dB / 0.8657 SSIM. Neither run is photoreal or passes
  the appearance gate. Comparisons are in `evidence/appearance/`.
- Matched scale comparison on MPS: with the same 8-view batch, held-out view_04
  was 28.76 dB / 0.8820 SSIM at scale factor 0.30 and 28.34 dB / 0.8877 SSIM
  at 0.40. The 0.30 render is sharper but visibly more dotted; the 0.40 render
  is smoother but still soft. Neither passed visual review.
- Reference-derived hair-shell diagnostic: a 256³ silhouette visual hull and
  multiview dark-hair filter produced 8,047 GNM-bound shell samples in 2.36 s.
  Exact candidate-triangle attachment reduced shell offsets from the earlier
  18.5 mm mean / 33.9 mm p95 to 13.1 mm mean / 27.1 mm p95. A 34,748-splat
  512px fit took 36.55 s and reached 27.58 dB / 0.8841 SSIM on the held-out
  view. The profile still visibly stipples and the held-out metric is below the
  matched no-shell 0.40 run; the shell remains rejected for final appearance.
- One generated open-vowel reference was landmarked with official GLR V4. The
  camera was refit from 437 stable landmarks; fitting seven OpenXR mouth
  channels reduced error over 99 mouth landmarks from 9.01 px median / 11.73 px
  p95 to 2.27 px / 4.18 px. The projection overlay is retained. A separate
  attempt to seed tooth, gum and tongue appearance from that view produced
  cheek leakage in the rendered speech clip and was rejected after video
  inspection. This proves a single pose alignment, not a complete dynamic
  correspondence or appearance pass.
- Offline Wav2ARKit check: CPU ONNX provider, 4.422 s generated speech, 133
  frames at 30 Hz, 52 ARKit channels, 99.47 ms inference (0.0225 real-time
  factor). All 52 ARKit channels are explicitly mapped; 11 OpenXR channels are
  unmapped. The mapped curves drove the official OpenXR-to-GNM conversion and
  an MPS/MetalSplat video renderer at 115.25 FPS (7.95 ms p50 / 10.92 ms p95,
  1.58 GB peak process RSS). The actual clip was inspected and failed visual
  quality because the head is still flat-color. This is offline audio
  inference, not live streaming.
- Both 512×512 outputs were opened and visually inspected. They are blurred,
  flat palette probes with no trained texture or hair and cannot pass the
  photorealistic avatar objective.
- `msplat` 1.1.4 completed a 1,500-step Metal smoke training on the three
  character views at 300×410. Held-out profile PSNR was 2.35 dB / SSIM 0.00054;
  this failed appearance check and is not being represented as a good head fit.

## Open issues

- Extend the MetalSplat dynamic run beyond jaw + root yaw to smiles, blinks,
  asymmetric expression, gaze and wider head-yaw coverage; inspect close-up
  motion video.
- mpsplat misses 30 FPS by about 4.1× even with radius clipping disabled; do
  not use it as the real-time backend unless its rasterizer is improved.
- Per-process GPU utilization and MPS device-memory peak are unavailable in
  the current renderer APIs; device-level telemetry remains unreported.
- Replace the soft low-resolution fit with stable profile hair volume and
  higher-frequency appearance while retaining a genuine unseen-view test.
- Diagnose why the profile holdout fails; its 14.89 dB / 0.5104 SSIM result is
  the current appearance negative control.
- Add region-specific attachment and penetration checks, including frame
  orientations (the current render parity loop updates centers and scales;
  quaternion deformation is not yet applied in this loop).
- The nine-view calibration gate passed, but the references are generated
  candidates. Validate identity and lighting consistency before training.
- Implement native GNM audio-driven control and validate actual rendered
  speech synchronization.
- Render and inspect the final expression and head-rotation video after visual
  quality improves.
- Replace pointwise mouth material seeding with validated dynamic occlusion or
  a correspondence-aware expression appearance fit. The current generated
  reference is a single view and the inspected mouth-seed video has colored
  splat leaks; do not use that checkpoint as the final avatar.
- Collect a small held-out expression set and test regional lip, eyelid, tooth
  and tongue correspondence before resuming full appearance transfer.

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

- 2026-12-21: Ran official GLR V4 on nine generated candidate views, fitted a
  shared-focal camera set against the existing GNM identity, and visually
  checked front/profile overlays. The numeric camera gate passed 9/9. Ran the
  full GNM PyTorch MPS path with changing jaw and root yaw for 60 seconds at
  512×512; it delivered 124.65 FPS with zero frames above 33.33 ms. The probe
  remains flat-color and does not establish final appearance or audio sync.
- 2026-12-21: Added a low-resolution, multiview MetalSplat appearance pilot
  with trainable bounded local offsets and scale. Three-quarter holdout passed
  the numeric pilot at 28.92 dB / 0.9357 SSIM, but visual softness remains a
  failure; the profile holdout remains a clear negative control at 14.89 dB /
  0.5104 SSIM. Verified native GNM smile, jaw, blink and asymmetric control on
  the trained checkpoint. Measured an offline Wav2ARKit-to-GNM path and
  inspected its video; it also fails final appearance quality.
- 2026-12-21: Trained 512px appearance variants on MPS and inspected held-out
  three-quarter and trained profile images. The broader-offset result reaches
  27.56 dB / 0.8796 SSIM on the withheld view but still has visible scalp and
  profile artifacts. Rendered and watched the learned-audio-driven 512px clip:
  84.65 FPS for 4.42 seconds with separate head yaw. It is a failed visual
  iteration, not the final demo.
- 2026-12-22: Ran a matched 512px scale-factor sweep and a denser, reference-
  derived GNM hair shell. The 8,047-point shell improved the profile silhouette
  but did not improve held-out PSNR/SSIM and still showed obvious scalp dots.
  Generated one open-vowel reference and calibrated its fixed camera and seven
  OpenXR mouth controls with official GLR: 99 mouth landmarks improved from
  9.01 px median / 11.73 px p95 to 2.27 px / 4.18 px. A sampled tooth/tongue
  appearance transfer and depth-gated speech render were then watched; cheek
  leaks remain, so both stay rejected. The 34,748-splat 4.42 s diagnostic ran
  at 99.2 FPS, but this does not satisfy the 60-second visual acceptance gate.
- 2026-12-22: Tested anisotropic visual-hull hair splats with local frames
  attached to GNM triangles. An 80-step proxy and a 250-step 512px MPS fit
  preserved the five tested GNM states, but the inspected profile still has
  scalp/ear speckling and a pale under-jaw gap. The 512px dark-surface run
  measured 26.19 dB / 0.8745 SSIM in 36.78 s at 780 MB peak RSS; this run is
  not numerically comparable to the earlier all-offset fit. The visual gate
  failed, so the result is recorded and the all-offset full-resolution follow-
  up was stopped at proxy scale.
- 2026-12-22: Split the hair shell scale from the skin scale and tested a
  1.0 hair multiplier at 128×136. The proxy reached 28.74 dB / 0.9418 SSIM
  on `view_04`, but inspection showed denser scalp coverage with stronger
  ear/face dots and the same pale under-jaw gap. No 512px follow-up was run;
  appearance remains failed.
- 2026-12-22: Replaced scan-order shell subsampling with a seeded uniform
  sample at the same cap and compared matched 128px proxy fits. The holdout
  remained essentially unchanged at 28.71 dB / 0.9417 SSIM; the inspected
  profile still shows the same dots and jaw gap. This rejects scan-order
  subsampling as the main appearance cause.
- 2026-12-22: Measured per-view RGB for shared visible GNM samples and tested
  robust skin-only affine normalization to `view_00.png`. Median pairwise
  shared-skin RGB difference rose from 0.0510 to 0.0541; held-out raw
  PSNR/SSIM fell from 28.71/0.9417 to 27.97/0.9364. The profile remains
  dotted and darker. Rejected normalization; the multiview variation is not a
  simple global exposure shift.
- 2026-12-22: Compared degree-1 view-dependent spherical harmonics against a
  matched degree-0 RGB fit with the same 34,747 GNM-bound Gaussians, eight
  training views, withheld view 04 and 250 MPS iterations. The RGB baseline
  scored 27.15 dB / 0.8829 SSIM in 38.72 s at 815 MB process RSS; SH scored
  26.96 dB / 0.8881 in 38.96 s at 816 MB. SH adds 0.0053 SSIM and loses
  0.19 dB PSNR. After visually inspecting the front, three-quarter and profile
  renders, both remain below the appearance gate. Opacity diagnostics show
  97.5–99.1% of reference foreground pixels above 0.5 coverage, while stray
  opacity remains visible around some silhouettes; broad raster coverage is
  not the principal cause of the face and hair artifacts. No quality score was
  assigned.

- 2026-12-22: Extended the matched degree-1 SH fit to 500 iterations (78.56 s, 816 MB peak RSS). Held-out view 04 moved from 26.96/0.88815 to 26.82/0.88862 PSNR/SSIM. Background opacity coverage above 0.1 increased from 8.14% to 11.62%. The inspected reference/250/500 image comparison shows increased scalp speckling; reject longer training as the remedy and retain the 250-step checkpoint as the better matched candidate. Appearance remains failed.

- 2026-12-22: Ran two 128×136, 80-step MPS pilots with 34,747 total and 8,046 hair Gaussians. A 5 mm center-offset cap lowered holdout SSIM by 0.0111 versus the 30 mm cap and showed more silhouette gaps. A same-budget 8-view in-frame density-weighted shell sample scored 29.29 dB / 0.95282 versus uniform 29.41 dB / 0.95393; the three-view contact looked nearly unchanged. Both fixes are rejected, with no 512px follow-up.

- 2026-12-22: Added a depth-visible step to the same-budget hair sampler (3 px cell, 4 mm depth tolerance). Average candidates counted per view fell from 8.0 to 3.35. The proxy holdout reached 29.30 dB / 0.95303, below uniform at 29.41 / 0.95393. The heuristic profile dark-hair ROI coverage within 15 px rose only 45.9%→47.2%, and inspection showed no meaningful visual change. Do not run this sampler at 512px yet.

- 2026-12-22: Increased visual-hull resolution from 256³ to 384³ while keeping 8,046 hair splats. Shell build time rose 2.38→6.96 s and proxy holdout fell from 29.41/0.95393 to 29.28/0.95323. Rejected; no 512px fit.
- 2026-12-22: Replaced the speech diagnostic's sparse center-depth test with a per-frame MPS outer-surface depth render. The 4.42 s clip ran at 77.74 FPS (12.64 ms p50 / 13.33 ms p95, 1.60 GB RSS); the extra depth pass took 2.45 ms p50. It reduced mean interior visibility to 1.20%, but the inspected video still has obvious mouth splats and poor teeth/tongue articulation. This is not final and does not pass the 60-second streaming gate. Evidence: `evidence/animation/mps_outer_depth_speech_diagnostic.mp4`.

- 2026-12-22: Traced the persistent hair-edge artifacts to degenerate visual-hull normals in 3,755 sampled shell locations and singular local orientation frames (p95 orthogonality error 1.414; 3,441 of 8,046 hair splats in the prior checkpoint). Added outward-displacement fallback normals, a nonparallel tangent basis, and generator-side orthogonality/determinant validation. The corrected shell has 8,046/8,046 finite orthonormal frames (512px p95 error 5.24e-7, max 9.82e-7), and remains stable under neutral, smile, jaw opening, blink, asymmetric expression and 0.2 rad head yaw.

  A matched 250-step 512x545 MPS fit took 39.77 s and 822 MB peak process RSS. Held-out view 04 improved from 26.9618/0.888146 to 27.7539/0.892780 PSNR/SSIM (+0.7921 dB / +0.004634). The front, three-quarter and profile render comparison was inspected. Facial detail remains soft, scalp speckles remain, and profile hairline/bun appearance is still incorrect. Geometry diagnostics pass; appearance gate fails and no quality score is assigned. Evidence: `evidence/appearance/512_corrected_hair_frames_three_view_comparison.png` and `evidence/attachment/`.

- 2026-12-22: Investigated the face blur and profile hair gap instead of accepting a parameter-only adjustment. A matched 512px render-only scale sweep showed a coverage/detail tradeoff: 0.5x scales reached 0.01276 mean luma gradient but only 80.45% foreground pixels above 0.5 coverage; 1.0x reached 97.54% coverage but only 0.00456 gradient and visibly blurred detail. A four-samples-per-skin-triangle proxy (103,486 total splats) raised view-04 SSIM by 0.0185 versus 34,747 splats at the same 0.2x initial scale, but lost 0.49 dB PSNR and the inspected front/three-quarter/profile showed no meaningful visual improvement. It is rejected; no full-resolution run. Doubling the hair shell from 8,046 to 16,092 increased holdout by only 0.33 dB / 0.00150 SSIM and did not visually fix the bun silhouette or scalp speckles. Degree-2 SH also produced no useful improvement over degree 1 (−0.278 dB / +0.000084 SSIM). These diagnostics narrow the issue to appearance placement/reconstruction rather than simply too few samples or too-low SH degree; appearance still fails and no quality score is assigned. Evidence: `evidence/appearance/scale_sweep_front_512.png`, `skin_density_proxy_three_views.png`, `hair_shell_8k_vs_16k_proxy.png`, and `sh_degree1_vs_2_proxy_three_views.png`.

- 2026-12-22: Carried the 4x area-stratified skin sampler into one 512x545 fit after its small-scale SSIM improvement. At 103,486 total Gaussians and 250 iterations, the 0.2x scale fit took 48.20 s / 902 MB RSS and reached 27.8833 dB / 0.891325 SSIM on held-out `view_04`; the 0.3x fit took 52.19 s / 903 MB and reached 27.5404 / 0.892577. The 34,747-splat corrected baseline reached 27.7539 / 0.892780. Inspected the actual front, three-quarter and profile at both density scales. The 0.2x fit restores some skin detail but has visible colored scalp speckles and small under-chin artifacts; 0.3x is still soft. Profile bun and hairline remain wrong. Neither passes, and no score is assigned.

  Tested degree-3 SH at proxy scale: 28.8246 / 0.952314 versus degree-1 29.2267 / 0.952698. Render-only suppression of hair SH also produced white coverage holes, so the trained hair SH is retained. Evidence: `evidence/appearance/dense_skin_512_three_views.png`, `dense_skin_512_scale_sweep.png`, `sh_degree1_vs_3_proxy_three_views.png`, `hair_sh_dc_only_comparison.png`.

- 2026-12-22: Investigated the profile hair silhouette with a 384-cubed visual hull and 32,184 hair attachments (58,885 total splats) at proxy scale. Uniform sampling reached 29.3470 dB / 0.953397 on the holdout; 8,046- and 16,092-point shells reached 29.2267/0.952698 and 29.5544/0.954199. The inspected 8k/16k/32k profiles remain visibly similar, with the same weak bun boundary and scalp speckles. Tested visibility-balanced selection with the existing mean-density weights, then stronger inverse-density weights and maximum-across-view aggregation. Holdout stayed 29.37/0.9520, 29.14/0.9498 and 29.27/0.9508 respectively; inspected comparisons showed no meaningful bun improvement. No 512px run was made. This rejects shell count and these sampling heuristics as the profile fix; appearance remains failed. Evidence is under `evidence/appearance/hair_shell*`.

- 2026-12-22: Rendered and inspected a 4.42-second audio-driven diagnostic using the 103,486-splat dense-skin checkpoint. The learned Wav2ARKit curves were converted through OpenXR and official GNM on MPS; MetalSplat also ran on MPS. The 133-frame loop measured 44.97 FPS, 21.78 ms p50 / 22.27 ms p95, including an outer-depth pass at 4.99 ms p50; peak process RSS was 1.62 GB. Mean interior visibility after the depth test was 0.77%. The watched frames still show broken, speckled lips and no clean teeth/tongue articulation, although head yaw is visible. This is a failed diagnostic, not the final animation, and does not demonstrate streaming or 60-second playback. Evidence: `evidence/animation/dense_skin_scale030_speech_diagnostic.mp4` and `.json`.

- 2026-12-22: Fixed the expression optimizer's zero-start finite-difference
  issue: channels initialized at exactly zero were only perturbed by about
  1e-10. With positive probes, the aligned smile fit improved from 14.91 px
  median to 1.89 px (p95 4.23 px); the blink fit reached 5.68 px RMSE.
  Generated and GLR-aligned smile/blink reference photos are recorded as
  synthetic references, not independent captures. A 512px MPS appearance fit
  learned the open-vowel target while retaining three neutral anchors; the
  open-vowel target moved from 25.40 dB / 0.8552 SSIM to 32.83 dB / 0.9472.
  Separate local smile and blink appearance branches improved their training
  targets only modestly (smile SSIM 0.8265→0.8445; blink 0.8025→0.8163).
  The inspected front/smile/blink comparison still has lip speckles, eyelid
  artifacts and the earlier scalp/hairline defects. Do not accept the branch
  iteration or assign a score. Evidence: `evidence/expressions/`,
  `evidence/appearance/expression_branch_training_comparison.png`, and
  `evidence/appearance/expression_branches_512_report.json`.

- 2026-12-22: Rendered and watched a 5.42-second 512px audio demo with a
  one-second OpenXR smile lead-in and learned Wav2ARKit speech curves, using
  official GNM expression conversion and separate low-amplitude root yaw.
  The 163-frame loop measured 21.60 FPS, 44.91 ms p50 / 58.66 ms p95, and
  1.63 GB peak process RSS. The watched clip has subtle speech articulation
  and visible lip/cheek speckles; it fails the visual gate and the 30 FPS
  end-to-end target. The clip is a diagnostic, not a final demo:
  `evidence/animation/expression_and_speech_512_diagnostic.mp4`.

- 2026-12-22: Reduced the auxiliary per-frame occlusion render for the 512×512 speech demo. At 256×256 occlusion resolution, the 163-frame / 5.42-second clip improved from 21.60 FPS (44.91 ms p50) to 27.14 FPS (36.51 ms p50, 39.15 ms p95; 1.62 GB peak RSS). Stage p50: GNM deformation+attachment 9.19 ms, aperture/projection CPU work 5.20 ms, outer-depth pass 4.09 ms, final 512 render 3.78 ms, frame copy/write 1.04 ms. A 128×128 pass was slower at 26.72 FPS and is rejected. Both revised clips were inspected: expression and speech move, but visible lip/cheek speckles remain and the 30 FPS target is still missed. No score assigned. Keep the 256px diagnostic as the faster candidate, not an accepted final. Evidence: `evidence/animation/expression_and_speech_512_occ256.mp4` / `.json`; rejected 128px run under `expression_and_speech_512_occ128.*`.

- 2026-12-22: Investigated the weak mouth instead of attributing it to the renderer alone. The existing expression-supervised checkpoint had nearly suppressed the native oral Gaussians: median opacity was 0.089 for teeth (773 points), 0.088 for gums (627), and 0.094 for tongue (700), while skin and lips were about 0.92. The video renderer also used all 20 mouth landmarks, including the outer lip contour, as the interior-splat visibility mask. Replaced it with the standard inner-mouth contour (indices 60–67) and tested an 0.85 opacity floor for teeth/gums/tongue, restricted to that aperture. The 5.42-second learned-audio clip was watched: jaw/lip motion and visible oral geometry increased; cheek/lip contamination is reduced, but teeth remain sparse/dark and skin/hair speckles persist. It measured 60.66 FPS over 163 frames (16.33 ms p50 / 16.93 ms p95, 1.62 GB RSS); this short run does not establish sustained playback. Visual gate still fails; no quality score assigned. Evidence: `evidence/animation/expression_and_speech_512_inneraperture.mp4` and `.json`.

- 2026-12-22: Extended the inner-aperture / 0.85 interior-opacity candidate to a 60-second repeated cached-curve render (1,800 frames at 512×512). On PyTorch MPS + MetalSplat, average render-loop throughput was 40.79 FPS, p50 16.31 ms, p95 49.83 ms, peak process RSS 1.64 GB. Average throughput clears 30 FPS, but the p95 exceeds the 33.33 ms frame budget, so a paced real-time gate is not claimed. The actual 60-second clip was sparsely inspected; the repeated 5.42-second speech cycle remains visible, while sparse/dark teeth and skin/hair speckles still fail visual quality. No score assigned. Evidence: `evidence/animation/gnm_audio_avatar_sustained_60s_diagnostic.mp4` and `.json`.
