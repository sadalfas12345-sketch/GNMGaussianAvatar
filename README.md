# GNMGaussianAvatar

Independent GNM-driven Gaussian head work. This checkout does not alter
`GNMFaceFactory`.

## Current verified artifacts

- `outputs/metal_head/three_angles.png` — M5 MetalSplat render from the
  personalized GNM mesh, front / three-quarter / profile.
- `outputs/metal_head/expression_pose_grid.png` — GNM smile, jaw open, blink,
  asymmetric mouth, tongue out, and left/right head-yaw states.
- `benchmarks/m5_gnm_attachment.json` — GNM-to-triangle attachment timings and
  MPS numerical checks.
- `benchmarks/backend_visual_parity_512.json` — numeric parity on identical
  flat-color head renders; not a photorealism metric.
- `outputs/backend_512/` — inspected 512×512 images and per-backend reports.
- `benchmarks/msplat_m5.json` — upstream `msplat` Metal smoke-training result
  on the three reference views. Its low held-out score is a failed appearance
  result, not a quality claim.

The colored images are geometry and motion diagnostics. They are not a
photorealistic result and have no realism score.

## Design

Each Gaussian stores a GNM triangle id, barycentric coordinates, a triangle
local offset, local orientation, and local scale. Every deformed GNM mesh
re-evaluates the local frame, center, orientation, and scale. The adapter is
implemented in `src/gnm_gaussian_avatar/attachment.py`; it has no FLAME or
Tripo dependency.

The M5 renderer is [MetalSplat](https://github.com/rayanht/msplat) for the
upstream Metal training/render baseline. A differentiable PyTorch/MPS backend
is also pinned for the custom deforming-head render path because `msplat`'s
Python trainer owns its Gaussian state internally. Both run without CUDA.

Pinned source:

- GNM: `vendor/GNM`, commit `201a9cfb3a0b124ea591466c1ecd9bf8b4dcfd09`
- msplat: `vendor/msplat`, commit `6b819711fa7c90f054567cb4fb4937743367afdd`
- MetalSplat differentiable renderer: `vendor/metalsplat`, commit
  `84e8c3a433f71c107e9387d3f72a765436c11f6e`

The GNM adapter is original project code. The two Gaussian backends remain
separate dependencies under their upstream licenses.

## Reproduce the M5 checks

Use macOS on Apple Silicon. `msplat` publishes a CPython 3.12 macOS arm64 wheel;
use that wheel because the available Command Line Tools installation does not
include Apple's `metal` compiler needed to build from source.

```bash
git submodule update --init --recursive
uv venv --python 3.12 .venv-msplat
uv pip install --python .venv-msplat/bin/python msplat==1.1.4 numpy pillow
.venv-msplat/bin/python scripts/bench_msplat.py
```

For GNM and the differentiable Metal renderer, use the installed project
environment with JAX/MPS and PyTorch/MPS:

```bash
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src \
  /path/to/python scripts/bench_gnm_mps.py
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src \
  /path/to/python scripts/render_gnm_head_metal.py --resolution 256
```

For the matched 512×512 backend comparison, include the mpsplat checkout on
`PYTHONPATH` and use the same environment for both runs:

```bash
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src:vendor/mpsplat \
  /path/to/python scripts/bench_render_backend_512.py --backend metalsplat --frames 120
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src:vendor/mpsplat \
  /path/to/python scripts/bench_render_backend_512.py --backend mpsplat --frames 120 --radius-clip 0
```

The script reports static renderer FPS, GNM and attachment timing separately,
and a short 120-frame dynamic jaw-only end-to-end run. The current measured
baseline is 456.5 / 7.67 static FPS and 141.8 / 7.26 dynamic FPS for
MetalSplat / mpsplat respectively. It does not meet the 60-second changing
expression plus head-pose gate.

The full GNM PyTorch deformation path and a sustained MetalSplat run can be
measured separately:

```bash
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src \
  /path/to/python scripts/bench_gnm_mps_expression.py
PYTHONPATH=src:vendor/GNM:vendor/metalsplat/src:vendor/mpsplat \
  /path/to/python scripts/bench_render_backend_512.py --backend metalsplat \
  --frames 30 --gnm-device mps --dynamic-seconds 60
```

For reference candidates, `scripts/calibrate_reference_views.py` runs the
official GLR V4 large landmark model over the nine cropped view images, and
`scripts/fit_reference_cameras.py` estimates one shared focal scale and per-view
GNM camera extrinsics. The GLR runtime requires its model dependencies and
LiteRT Metal accelerator; the nine-view report and overlays are saved under
`outputs/references/`.

`/path/to/python` must provide the GNM dependencies and PyTorch MPS. Neither
command selects CPU as a fallback.

## Not complete yet

There is no trained photorealistic checkpoint, held-out-view quality result,
exported animated Gaussian asset, or final demonstration video yet. The current
reference sheet has three generated still views. Full-quality training and
regional collision checks remain open; no success claim is made for them.
