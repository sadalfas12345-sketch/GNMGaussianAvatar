# Project Charter — GNMGaussianAvatar

## Purpose

Build a reusable, photorealistic, animatable Gaussian head avatar whose facial
anatomy and motion come from Google's GNM and whose appearance is trained as
Gaussian splats. Target hardware is an M5 Mac with 16 GB unified memory.

## Product objective

Produce a head-only Gaussian avatar initialized directly on a personalized GNM
mesh. Bind every splat to a GNM triangle with barycentric coordinates and a
local frame. GNM expression and pose changes must update splat position,
orientation, and scale while keeping eyes, lips, teeth, tongue, and head motion
attached to their corresponding GNM regions.

Train appearance from the existing consistent multiview character references,
using a differentiable Metal renderer. Evaluate at least one withheld view and
withheld expressions. Do not use Tripo-to-GNM registration, FLAME, or
diffusion-generated animation frames.

## Scope

### Included

- Independent repository at `/Users/totoro/GNMGaussianAvatar`.
- Pinned GNM and Gaussian-renderer dependencies with their source licenses.
- M5 Metal rendering and differentiable optimization.
- Native GNM identity and expression parameters, articulated eyes/jaw, and
  GNM head pose.
- Low-resolution geometry and motion gates before higher-resolution fitting.
- Fixed-camera facial motion, talking-head, 180-degree head rotation, and
  novel-camera demonstrations.
- Saved checkpoints, diagnostics, visual comparisons, timing/memory results,
  quality report, and reproducible terminal guide.

### Excluded

- Changes to the sibling `GNMFaceFactory` repository.
- Torso or body avatar geometry.
- Tripo registration or geometry transfer.
- Large scenery datasets and scenery benchmarks.
- CUDA-only execution for the M5 deliverable.

## Technical decisions

- The GNM-to-triangle adapter is original project code and has no FLAME or
  Tripo dependency.
- Test `mpsplat` from `zacsmms/mpsplat` and retain the working MetalSplat
  PyTorch/MPS renderer. Compare both on the same 512×512 head and splat inputs.
- Use `msplat` only as an optional reference implementation; its public Python
  trainer owns its Gaussian model and does not currently accept the live GNM
  attachment state needed for the animated head.
- No garden or other scenery dataset is part of this project plan.

## Acceptance criteria

1. The unmodified pinned GNM Head and Prediction baseline runs with recorded
   device, time, and peak process memory.
2. `mpsplat` and MetalSplat render the identical 26.7k-Gaussian head at 512×512;
   record warm render FPS and per-backend peak process RSS.
3. GNM neutral, smile, jaw opening, eye closure, asymmetric expression, tongue
   motion, and head rotation retain triangle attachments and finite Gaussian
   state. Measure deformation latency separately from rendering.
4. Regional checks cover lips, eyelids, nose, jaw, eyes, teeth, and tongue;
   reject detachments, self-intersections, and opposing-surface penetration.
5. Appearance training uses the GNM reference fit, reports training and held-out
   metrics separately, and does not treat training-view reconstruction as
   novel-view quality.
6. Sustained 512×512 playback reaches at least 30 FPS while the GNM state
   changes. Report backend, Gaussian count, resolution, warm-up policy,
   rendering FPS, deformation latency, process peak memory, and any unavailable
   device-level memory/utilization telemetry.
7. Watch the actual final video and inspect the actual images before assigning a
   visual score or calling the result complete.

## Additional quality and real-time gates (2026-12-20)

These gates supplement the acceptance criteria above. They do not replace or
relax them.

### A. Reference coverage and calibration

- The existing three views are sufficient for smoke tests, not proof of a
  photorealistic avatar spanning 180 degrees of yaw.
- Target 8–12 consistent reference views of the same identity, covering the
  front, both three-quarter views, both profiles, and additional useful
  viewpoints. Preserve consistent appearance and document any differences in
  expression, lighting, or generated identity.
- Before expensive appearance fitting, calibrate all reference cameras against
  the shared GNM identity and verify reprojection overlays and measured
  residuals. Reject or replace inconsistent or poorly calibrated views.
- Reserve at least one calibrated view and separate expression references for
  evaluation; do not optimize against held-out targets. For expressions with
  no independent reference, label the result qualitative rather than claiming
  numerical validation. Unobserved regions remain an uncertainty, not a
  validated reconstruction.

### B. End-to-end real-time performance

The measured ~35 ms GNM deformation step already exceeds the 33.3 ms frame
budget at 30 FPS, before rendering. Optimize and profile the deformation path
rather than assuming faster rasterization alone will solve this.

| Runtime component | Engineering target per frame |
|---|---:|
| Facial animation controller | 3 ms |
| GNM deformation and Gaussian attachment updates | 15 ms |
| Gaussian rendering at 512×512 | 10 ms |
| Remaining runtime overhead | 5 ms |
| Total | 33 ms |

These are engineering targets, not measured performance. Profile the actual
warm pipeline, synchronizing GPU timing where needed. Record median and p95
latency, sustained delivered FPS, dropped frames, peak process RSS, and device
telemetry only when reliably available. Test at least 60 seconds of changing
expression and head pose on the M5 16 GB. A renderer-only FPS result or a
precomputed pose sequence is not proof of real-time audio-driven animation.
Preserve anatomical and visual quality when optimizing.

### C. Audio-driven facial animation

- Add a distinct audio-to-GNM controller milestone. Evaluate Wav2ARKit or
  another compatible audio-driven model and calibrate its outputs to native GNM
  expression parameters; do not assume ARKit and GNM parameter spaces match.
- Combine speech articulation with GNM-native or procedural emotion, gaze,
  blinking and head motion, keeping identity fixed throughout. Verify which
  controls are actually supported by the pinned GNM model; do not assume a
  dedicated skeletal jaw joint if jaw motion is expression-driven.
- Validate speech onset/offset, lip closures, vowel shapes, tongue and teeth
  visibility, and audio-video alignment using actual rendered talking-head
  clips. Report controller latency, required look-ahead or buffering, and
  whether audio is processed live or offline.
- Demonstrate a sustained live or streaming audio-driven path before claiming
  a real-time talking head. No diffusion renderer is required by this design.

### D. Anatomically faithful dynamic attachment

- Check Gaussian attachments and local frame transforms independently for
  inner/outer lips, upper/lower eyelids, eyeballs, teeth, tongue, nose and
  surrounding facial skin. Preserve the intended anatomical part and avoid
  cross-surface binding.
- Validate positions, orientations and scales under neutral, extreme and
  asymmetric expressions; jaw opening and closure, tight eye closure, gaze,
  tongue movement, and head rotation. Check degenerate triangles, non-finite
  state, unintended detachments, and opposing-surface penetration.
- Use region-specific diagnostics and inspect close-up test renders.
  Distinguish anatomically expected contact from erroneous penetration.
  Require passing dynamic gates, not merely a convincing neutral render, before
  approving final appearance and animation.

## Schedule estimate

The comparable 512×512 backend benchmark is estimated at 1–2 hours. The full
photorealistic fitting, regional validation, animation, and final visual review
are estimated at a further 6–10 engineering hours after the benchmark, subject
to reference-camera calibration and any defects discovered at the low-resolution
gate. These are work estimates, not quality guarantees.

## Constraints and risks

- Current references contain three generated still views. Camera calibration
  and identity consistency metrics need to be verified before training claims.
- The current colored head render is only a geometry and motion diagnostic.
- `mpsplat` has been imported on the M5 but not yet benchmarked with the GNM
  head. Its first use runtime-compiles Metal shaders.
- Apple APIs expose no reliable per-process MPS utilization or device-memory
  peak through the current Python renderers; report process peak RSS and label
  device telemetry unavailable rather than inventing it.
- A passing renderer benchmark does not establish photorealistic appearance.
