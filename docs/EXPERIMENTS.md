# M5 appearance and audio experiments

The current results are development evidence, not an accepted avatar. See
[`../quality_report.json`](../quality_report.json) and the visual comparisons
under [`../evidence/appearance/`](../evidence/appearance/).

## MPS appearance fit

The trainer keeps the fitted 253-D GNM identity and topology fixed. It starts
with GNM triangle attachments, samples colors from calibrated reference views,
then optimizes per-splat color, opacity, bounded center offsets and scale with
MetalSplat autograd. Checkpoints stay out of Git because they are large.

Run from the repository root in a Python environment with PyTorch MPS, GNM,
MetalSplat, OpenCV and Pillow installed:

```bash
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src \
  /path/to/python scripts/train_gnm_gaussians_mps.py \
  --width 512 --iterations 250 --views-per-step 8 \
  --scale-factor 0.55 --max-offset 0.03 --offset-mode all \
  --holdout view_04.png \
  --output outputs/appearance_overlap512 \
  --checkpoint checkpoints/gnm_gaussian_overlap512.pt
```

`view_04.png` is excluded from optimization and used as an unseen three-quarter
view. For the profile negative control, use `--holdout view_06.png`. The script
writes per-view PSNR and SSIM, training time, process peak RSS, learned scale
and offset bounds, renders, and a local checkpoint. It does not assign a
passing realism score.

To inspect the saved appearance on native GNM expressions:

```bash
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src \
  /path/to/python scripts/render_gnm_gaussian_checkpoint.py \
  --checkpoint checkpoints/gnm_gaussian_overlap512.pt \
  --width 512 --view view_04.png \
  --output outputs/checkpoint_validation512
```

## Audio-driven GNM clip

The pinned Wav2ARKit model is Apache-2.0. Weights are not committed. Fetch and
verify the revision and both ONNX files with:

```bash
python3 scripts/download_wav2arkit.py
```

The input must be mono 16 kHz signed PCM WAV. Run learned audio inference in an
environment with ONNX Runtime:

```bash
PYTHONPATH=src /path/to/audio-python scripts/infer_wav2arkit.py \
  path/to/speech_16k.wav --output outputs/audio_demo/audio_curves.npz
```

Then use the trained GNM-bound appearance checkpoint. Head yaw is a separate
small demo curve; Wav2ARKit predicts facial motion, not head pose:

```bash
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src \
  /path/to/mps-python scripts/render_audio_driven_head.py \
  --audio path/to/speech_16k.wav \
  --curves outputs/audio_demo/audio_curves.npz \
  --checkpoint checkpoints/gnm_gaussian_overlap512.pt \
  --output outputs/audio_demo/avatar_speech.mp4
```

The measured clip is offline, not a live streaming controller. Its video and
reports were inspected and remain below the visual acceptance gate because of
scalp holes, profile defects and facial softness.

## Recorded comparisons

- The 128px three-quarter holdout reached 28.92 dB PSNR / 0.9357 SSIM but was
  visibly soft.
- The 128px profile holdout reached 14.89 dB / 0.5104 SSIM and failed visibly.
- The 512px overlap run reached 27.56 dB / 0.8796 SSIM on the unseen
  three-quarter view; the face is recognizable, but scalp coverage and profile
  artifacts remain.
- A scalp-only offset run was measured separately because unrestricted offsets
  had created artifacts. It reduced the 512px three-quarter result to 25.67 dB
  / 0.8657 SSIM and is retained as another failed iteration.

The score fields remain `null` until the criteria have an independent,
calibrated visual benchmark; these PSNR and SSIM values are evidence, not a
photorealism score.

## 2026-12-22: surface-oriented hair proxy

The 256³ visual-hull shell contains 8,047 dark-hair samples. Each Gaussian is
bound to a GNM triangle and uses a local anisotropic scale of 4.0 × 2.5 × 0.8
mm, with its tangent projected from a posterior flow direction. Skin splats
keep the GNM triangle frame. This was intended to replace round scalp dots
with directional hair coverage while retaining attachment under expressions.

The 80-step MPS proxy at 128×136 reached 29.22 dB / 0.9442 SSIM on held-out
`view_04.png` in 3.71 s, with 766 MB process peak RSS. The five-state native
GNM render took 0.252 s for neutral, smile, jaw open, blink, and asymmetric
states. A visually inspected 512px render showed speckling around the ear and
face plus shell gaps, so the proxy failed the visual gate.

A separate 250-step 512×545 dark-surface fit took 36.78 s and reached 26.19
dB / 0.8745 SSIM on `view_04.png`, with 780 MB process peak RSS. Its five-state
render took 0.258 s. The profile shows directional hair strokes, but scalp
coverage remains uneven and a pale gap is visible beneath the jaw. This run
used `dark_surface` offset optimization and is not numerically comparable to
the prior 250-step all-offset fit. It is rejected visually. The comparison
image and raw reports are in `../evidence/appearance/oriented_hair_*`.

A separate 80-step proxy used `--hair-scale-factor 1.0`, leaving base skin
scale at 0.4. It reached 28.74 dB / 0.9418 SSIM on the same held-out view in
3.77 s with 765 MB peak RSS. The fuller scalp still has ear/face dots and the
under-jaw gap, so no 512px follow-up was run.

To check scan-order sampling alias, the visual-hull cap was changed to a
reproducible seeded uniform sample, keeping the count effectively the same
(8,047 to 8,046 hair splats). Its matched 80-step 128px fit scored 28.71 dB /
0.9417 SSIM on the same holdout, versus 28.74 dB / 0.9418 for the linear
sample. The inspected profile looks effectively unchanged: ear and face dots
plus the under-jaw gap remain. Scan-order sampling is not the primary defect.

The shared visible skin samples showed view-dependent color variation. A
robust per-channel affine fit to `view_00.png` was tested on the same 128px
proxy using only GNM skin triangles to estimate transforms. Across 27 view
pairs, median shared-skin RGB delta increased from 0.0510 to 0.0541; median
pairwise mean delta rose from 0.0687 to 0.0709. Median pairwise p95 delta
slightly decreased from 0.1961 to 0.1923. Raw held-out `view_04.png` fell from
28.71 dB / 0.9417 SSIM to 27.97 dB / 0.9364 SSIM. The profile render became
darker without fixing the dots or jaw gap. This global affine normalization
is rejected; the color variation is not a simple per-view exposure offset.
The per-view transforms and visual comparison are in
`../evidence/appearance/color_normalization_*`.

The profile attachment-centre overlay projects each neutral GNM-bound
Gaussian through the calibrated `view_06` camera and uses the same 3px-cell
depth tolerance as color sampling. It shows 7,871 visible base GNM centers
and 2,233 visible hair-shell centers at 512px. This is a sampling-layout
diagnostic, not evidence of accurate continuous surface coverage.

The next appearance iteration needs a better coverage/visibility model for
the shell and scalp boundary before more full-resolution fits. Increasing
Gaussian count alone is not justified by these results.

## 2026-12-22: scale sweep, hair shell, and open-mouth alignment

The 512px scale sweep used the same eight training views, `view_04.png` as
holdout, and eight views per step. A 0.30 initial scale produced 28.76 dB /
0.8820 SSIM in 32.96 s; 0.40 produced 28.34 dB / 0.8877 SSIM in 34.76 s.
The smaller splats look sharper but more dotted. Neither is a visual pass.

The hair-shell generator carves a 256³ visual hull from the eight calibration
views, filters by multiview dark-hair observations, and binds 8,047 shell
samples to candidate GNM skin triangles. Testing 24 candidate triangles per
sample reduced mean / p95 offset to 13.1 mm / 27.1 mm. The resulting 34,748
Gaussian fit took 36.55 s and scored 27.58 dB / 0.8841 SSIM on `view_04.png`.
The profile bun outline is more present, but scalp stippling remains and the
holdout metric is lower than the no-shell 0.40 fit. The visual comparison is
`evidence/appearance/shell_compare_profile_512.png`.

To make the speech test diagnosable, one same-camera open-vowel reference was
generated from the neutral `view_03.png`. Official GLR detected 729 points.
Using 437 stable landmarks to refit the camera and 99 mouth landmarks to fit
seven OpenXR controls reduced mouth reprojection error from 9.01 px median /
11.73 px p95 to 2.27 px / 4.18 px. This is evidence for that one camera and
expression only.

Sampling teeth, gum and tongue colors from that image initially caused color
leakage. The animated 512px diagnostic, after a lip-aperture and dynamic
2px-cell outer-surface depth test, still shows those colored splats across the
cheeks. We watched the video. It is rejected and is not the final demo. The
34,748-Gaussian loop rendered 133 frames at 99.74 FPS, 9.70 ms p50 / 10.09 ms
p95, and 1.60 GB peak process RSS. That short offline result does not validate
the 60-second playback gate.

Reproduce the expression fit and the failed transfer diagnostic with:

```bash
PYTHONPATH=src:vendor/GNM /path/to/python \
  scripts/fit_openxr_expression_to_reference.py
PYTHONPATH=src:vendor/GNM /path/to/python \
  scripts/seed_mouth_appearance.py \
  --checkpoint checkpoints/gnm_gaussian_hair_shell512_r256.pt \
  --output checkpoints/gnm_gaussian_hair_shell512_mouthseed.pt
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src /path/to/mps-python \
  scripts/render_audio_driven_head.py \
  --checkpoint checkpoints/gnm_gaussian_hair_shell512_mouthseed.pt \
  --audio outputs/audio_demo/speech_16k.wav \
  --curves outputs/audio_demo/audio_curves.npz \
  --jaw-gain 3 --lip-gain 1.5 \
  --output outputs/audio_demo/diagnostic.mp4
```

The 2D mouth fit is a useful diagnostic, but the appearance transfer and
animated result remain below acceptance. Do not use the seeded checkpoint as
the final avatar.

## 2026-12-22: matched view-dependent appearance and coverage diagnostics

Compared degree-1 spherical harmonics (SH) with a degree-0 RGB baseline using
34,747 identical GNM-bound Gaussians, the same eight training views, `view_04`
as holdout, 250 iterations and the same MPS backend. The RGB run reached
27.1523 dB / 0.8829 SSIM in 38.72 s with 815 MB peak process RSS. SH reached
26.9618 dB / 0.8881 SSIM in 38.96 s with 816 MB RSS: SSIM improved by 0.0053,
while PSNR dropped by 0.1906 dB. The rendered front, held-out three-quarter
and profile images were inspected; both remain too soft, and hair plus
silhouette artifacts remain visible. This small metric change is not a visual
pass.

MetalSplat accumulated-opacity diagnostics report foreground coverage above
0.5 for 97.4–99.1% of pixels across the matched neutral views, depending on
checkpoint and view. Mean foreground coverage is 0.957–0.983. Thus broad
raster coverage is present, but opacity also spills into 8.1–23.3% of pixels
outside the thresholded foreground mask, most strongly around the profile
silhouette. These alpha statistics do not prove surface correspondence or
appearance quality; the detached-looking hair-edge opacity agrees with the
visual defects. Evidence with renders and coverage maps is
`../evidence/appearance/degree1_render_coverage_diagnostic.png`; the matched
RGB/SH view comparison is `../evidence/appearance/rgb_vs_sh_degree1_512_three_views.png`.

A same-configuration 500-step degree-1 SH follow-up took 78.56 s on MPS with
816 MB peak process RSS. On held-out `view_04`, PSNR fell from 26.9618 to
26.8173 dB and SSIM rose only from 0.88815 to 0.88862. Training-set mean PSNR
rose from 31.40 to 31.53 dB. The inspected three-way comparison against the
source and 250-step render shows stronger scalp speckling at 500 steps, while
background pixels with opacity coverage above 0.1 increase from 8.14% to
11.62%. This supports overfitting/appearance-placement error rather than a
simple shortage of optimization steps. The comparison is
`../evidence/appearance/sh_degree1_250_vs_500_holdout.png`.

## 2026-12-22: offset and fixed-budget hair-sample diagnostics

At 128×136, the degree-1 SH proxy with the previous 30 mm maximum center
offset reached 28.9563 dB / 0.95080 SSIM on withheld `view_04`. Capping learned
offsets at 5 mm kept the same 34,747 Gaussians and 80 steps, reduced p95
center offset from 15.41 mm to 5.00 mm, and lowered the holdout to 27.8699 dB /
0.93968. Inspection of front and profile proxies shows more bright silhouette
gaps. The tighter offset cap is rejected.

The hair-shell generator now offers a multiview-balanced sampler while keeping
the budget at 8,046 hair Gaussians. On a matched 128×136 proxy, post-filter
uniform sampling reached 29.4098 dB / 0.95393 SSIM in 3.91 s; the 8-pixel
in-frame density-weighted sampler reached 29.2882 dB / 0.95282 in 3.91 s.
Both shell builds took about 2.4 s and both were visually inspected across
front, withheld three-quarter and profile. Their proxy appearance is nearly
unchanged; weighted sampling is slightly worse. This implementation counts
in-frame projected candidates, not depth-visible samples, so it does not
establish true multiview coverage. A simple thresholded dark-hair ROI also
shows sparse projected centers in profile (45.9–46.8% of dark pixels within
15 px for the two samplers); this is a diagnostic, not a quality score. No
512px follow-up is warranted from this pilot.

Reproduce the balanced shell with:

```bash
PYTHONPATH=vendor/GNM:src /path/to/python \
  scripts/build_reference_hair_shell.py \
  --resolution 256 --max-points 8046 \
  --sampling-mode multiview_balanced \
  --output outputs/references/hair_shell_balanced8046
```

The three-view proxy comparison is
`../evidence/appearance/hair_sampling_proxy_comparison.png`; the offset-cap
comparison is `../evidence/appearance/proxy_offset_bound_comparison.png`.

The in-frame density test was too optimistic because all 8 views counted every
point falling inside the image even when another hair-shell point was in
front. The sampler now uses a 3-pixel depth buffer with a 4 mm tolerance
before counting 8-pixel density cells. Candidate in-frame training-view count
falls from 8.0 to 3.35. The same 8,046-point, 80-step proxy reached
29.3028 dB / 0.95303 SSIM in 3.92 s, still below post-filter uniform sampling
at 29.4098 / 0.95393. The watched front/three-quarter/profile contact is still
nearly unchanged. A thresholded dark-hair ROI has 47.2% of profile pixels
within 15 px of shell centers, compared with 45.9% for uniform sampling; the
small gain does not close the visible profile coverage gap. No 512px fit was
run.

## 2026-12-22: finer hair shell and rendered-depth mouth occlusion

A 384³ visual hull was built from the same 8 training views and sampled down
to the same 8,046 hair Gaussians as the 256³ candidate. Shell generation rose
from 2.38 s to 6.96 s; the 128×136, 80-step MPS fit reached 29.2849 dB /
0.95323 SSIM, below the 256³ uniform fit at 29.4098 / 0.95393. The inspected
front, held-out three-quarter and profile contact has no meaningful visual
improvement. No full-resolution follow-up was run.

The audio-driven renderer now uses a separate MetalSplat render of the outer
surface to obtain per-pixel depth before revealing native GNM tooth, gum and
tongue splats. This replaces the sparse center-only depth grid. It rendered
133 frames (4.42 s) at 77.74 FPS; total frame latency was 12.64 ms p50 /
13.33 ms p95, including a 2.45 ms p50 / 2.72 ms p95 outer-depth pass. Peak
process RSS was 1.60 GB. After the depth filter, only 1.20% of interior
Gaussians remain visible on average, down from 24.84% with the previous method.
We inspected the actual video: mouth-area splats remain obvious and the
teeth/tongue do not articulate cleanly. The short clip exceeds 30 FPS, but its
visual gate fails and it does not establish a 60-second streaming-audio run.
The failed clip and machine-readable report are in
`../evidence/animation/`.

## 2026-12-22: singular hair frames traced and corrected

The hair-shell builder previously accepted zero visual-hull gradients and could project its fixed tangent axis parallel to a shell normal. This created rank-deficient local rotation matrices: 3,441/8,046 hair splats in the old 512px checkpoint had p95 orthogonality error 1.414. The builder now falls back to the shell point displacement from its GNM surface anchor (then the GNM face normal if needed), selects the least-aligned basis axis when the preferred tangent degenerates, and rejects frames whose orthogonality error exceeds 1e-4. The generated 256-cubed shell reported 3,755 fallback normals; all 8,046 corrected frames passed.

The corrected checkpoint was tested across neutral, smile, jaw opening, blink, asymmetric expression and 0.2 rad head yaw. Corrected hair-frame orthogonality p95/max were 5.24e-7/9.82e-7, with no degenerate bound triangles. A matched 250-iteration 512x545 MPS appearance fit took 39.77 s at 822 MB peak RSS and improved held-out view 04 from 26.9618 dB / 0.888146 SSIM to 27.7539 dB / 0.892780. This establishes a numeric improvement after fixing the singular frames. It does not pass appearance review: the inspected front, three-quarter and profile remain soft, retain colored scalp speckles and have a visibly incorrect profile hairline/bun. Keep the appearance score null. Evidence: `../evidence/attachment/gnm_region_attachment_invalid_baseline.json`, `../evidence/attachment/gnm_region_attachment_orthonormal512.json`, and `../evidence/appearance/512_corrected_hair_frames_three_view_comparison.png`.

## 2026-12-22: appearance scale, sample density and SH capacity diagnosis

Using the corrected 512px checkpoint and the exact front camera, a render-only scale sweep exposed the current tradeoff. At 0.5x scale, mean absolute luma gradient was 0.01276 and foreground coverage above 0.5 was 80.45%; visible holes dominate. At 0.75x, these were 0.00697 and 95.04%. At 1.0x, coverage reached 97.54% but mean gradient fell to 0.00456, and fine texture is visibly blurred. Full-frame front PSNR/SSIM against resized `view_03` were 20.27/0.702, 26.92/0.853 and 32.49/0.919 respectively. The images, not the pixel metrics alone, were inspected. Changing scale alone does not meet appearance quality.

A matched 128x136, 80-step proxy compared one attachment per skin triangle with four area-stratified barycentric samples per triangle, both initialized at 0.2x surface scale and using the same eight training views and held-out `view_04`. The dense version increased total Gaussians from 34,747 to 103,486, raised holdout SSIM from 0.93474 to 0.95326, and lowered PSNR from 29.701 to 29.207 dB. Training took 9.14 s versus 3.56 s; process RSS was 851 MB versus 775 MB. The inspected front, three-quarter and profile show no useful detail improvement, so density is not being escalated to full resolution.

Separately, a 16,092-point hair shell (same 256-cubed hull and camera set) was compared with the 8,046-point shell. At 128px, holdout increased only 0.3276 dB / 0.00150 SSIM (29.5544/0.95420 versus 29.2267/0.95270). The profile comparison still shows speckled scalp and a wrong bun silhouette. A matched degree-2 SH proxy scored 28.9487/0.95278 versus degree 1 at 29.2267/0.95270 and looked materially unchanged. Reject both increases as visual fixes. Evidence is in `../evidence/appearance/scale_sweep_front_512.png`, `skin_density_proxy_three_views.png`, `hair_shell_8k_vs_16k_proxy.png`, and `sh_degree1_vs_2_proxy_three_views.png`. Appearance remains failed; no 0–100 score is assigned.

## 2026-12-22: full-resolution dense-skin follow-up

Carried the four-samples-per-skin-triangle sampler to one 512x545 run after the 128px proxy indicated improved SSIM at smaller scale. Both full-resolution runs used 103,486 total GNM attachments, 8 training views, held-out `view_04`, 250 MPS steps and 8 views per step. At 0.2x initialization, training took 48.20 s, peak process RSS 902 MB and the holdout reached 27.8833 dB / 0.891325 SSIM. At 0.3x it took 52.19 s / 903 MB and reached 27.5404 / 0.892577. The 34,747-splat corrected comparison was 27.7539 / 0.892780. The inspected front, three-quarter and profile show some restored skin detail at 0.2x, while colored scalp speckles and tiny under-chin artifacts remain; 0.3x is softer. Both have the wrong profile bun/hairline and fail appearance quality.

A degree-3 SH proxy scored 28.8246 / 0.952314 versus degree 1 at 29.2267 / 0.952698. A render-only check that removed or halved the hair SH residuals exposed white holes at scalp edges; keep the trained coefficients for now. This does not imply they are correct, only that suppression makes coverage worse. Evidence: `../evidence/appearance/dense_skin_512_three_views.png`, `../evidence/appearance/dense_skin_512_scale_sweep.png`, `../evidence/appearance/sh_degree1_vs_3_proxy_three_views.png`, and `../evidence/appearance/hair_sh_dc_only_comparison.png`. Do not declare the appearance stage complete.

## 2026-12-22: profile hair shell sampling diagnosis

To inspect the posterior bun, raised the hair shell from 8,046 to 16,092 points at 256-cubed hull resolution, then to 32,184 points at 384-cubed resolution. The 128x136, 80-step proxy holdout was 29.2267/0.952698 (8k), 29.5544/0.954199 (16k), and 29.3470/0.953397 (32k). The inspected profiles do not show a meaningful coverage improvement; scalp speckles and a weak bun boundary remain.

At 32,184 points, compared uniform selection with depth-visible multiview weighting. Default mean aggregation produced 29.3674/0.952032; stronger inverse-density weighting (power 1.5, no uniform mixture) produced 29.1425/0.949820. Maximum-across-view aggregation produced 29.2694/0.950780. The corresponding front, three-quarter and profile images were inspected; none makes the bun silhouette materially better. No full-resolution follow-up was run. The shell generator retains these configurable options for future datasets, but these settings are not promoted. Evidence: `../evidence/appearance/hair_shell_8k_16k_32k_proxy.png`, `hair_shell32k_sampling_proxy.png`, `hair_shell32k_sampling_power_proxy.png`, `hair_shell32k_mean_vs_max_weights.png`.

## 2026-12-22: dense-skin audio animation diagnostic

Rendered the learned Wav2ARKit motion curves (OpenXR mapping followed by official GNM conversion) on the 103,486-splat 512x545 appearance checkpoint. GNM ran on PyTorch MPS / Apple Metal and the MetalSplat renderer ran on MPS. For 133 frames / 4.422 s, the loop delivered 44.97 FPS at 21.78 ms p50 / 22.27 ms p95; the separate outer-depth pass was 4.99 ms p50 / 5.15 ms p95. Peak process RSS was 1.62 GB. The depth test left a mean 0.77% of interior Gaussian centers visible. We inspected frames from the actual clip: lip shapes are broken and speckled; teeth and tongue do not read cleanly. Head yaw is visible. The visual animation gate fails despite the short-run throughput. This is offline, not streaming, and not a final video. Evidence: `../evidence/animation/dense_skin_scale030_speech_diagnostic.mp4` and `../evidence/animation/dense_skin_scale030_speech_report.json`.
