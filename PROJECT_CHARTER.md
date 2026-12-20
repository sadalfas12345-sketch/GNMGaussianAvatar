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
