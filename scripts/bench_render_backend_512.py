#!/usr/bin/env python3
"""Same GNM-bound head benchmark for mpsplat and MetalSplat at 512 square."""
from __future__ import annotations
import argparse, json, resource, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion
from gnm_gaussian_avatar import GaussianAttachment

N = 512

def peak_rss_bytes():
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(v if sys.platform == "darwin" else v * 1024)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mpsplat", "metalsplat"], required=True)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--radius-clip", type=float, default=0.0)
    ap.add_argument("--tile-size", type=int, default=16)
    ap.add_argument("--gnm-device", choices=["numpy", "mps"], default="numpy")
    ap.add_argument("--dynamic-seconds", type=float, default=0.0,
                    help="Run dynamic GNM expression and head-yaw loop for this wall duration")
    ap.add_argument("--out", type=Path, default=Path("outputs/backend_512"))
    a = ap.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS unavailable; refusing CPU fallback")
    if a.backend == "mpsplat":
        from gsplat import rasterization
        from gsplat import __version__ as backend_version
    else:
        from metalsplat import Camera, GaussianModel, render
        backend_version = "0.2.0"

    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    xr = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    converter = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4, pca_gnm=gnm, openxr_gnm=xr)
    fit = np.load("assets/gnm_fit/fitted_parameters.npz")
    binding_data = np.load("outputs/metal_head/gnm_attachment.npz")
    identity = fit["identity"].reshape(-1, gnm.identity_dim)[0]
    zero_expr = np.zeros(gnm.expression_dim, np.float32)
    zero_pose = np.zeros((gnm.num_joints, 3), np.float32)
    neutral = np.asarray(gnm(identity, zero_expr, zero_pose, np.zeros(3, np.float32)), np.float32)
    gnm_torch = None
    identity_mps = zero_pose_mps = translation_mps = None
    if a.gnm_device == "mps":
        from gnm.shape import gnm_pytorch
        gnm_torch = gnm_pytorch.GNM.from_gnm(gnm).to("mps")
        torch.set_default_device("mps")
        identity_mps = torch.as_tensor(identity[None], dtype=torch.float32, device="mps")
        zero_pose_mps = torch.as_tensor(zero_pose[None], dtype=torch.float32, device="mps")
        translation_mps = torch.zeros((1, 3), dtype=torch.float32, device="mps")

    def evaluate_gnm(expression, yaw=0.0):
        if gnm_torch is None:
            pose = zero_pose.copy()
            pose[0, 1] = np.float32(yaw)
            vertices = np.asarray(gnm(identity, expression, pose, np.zeros(3, np.float32)), np.float32)
            return torch.as_tensor(vertices, dtype=torch.float32, device="mps")
        expression_t = torch.as_tensor(expression[None], dtype=torch.float32, device="mps")
        pose_t = zero_pose_mps.clone()
        pose_t[0, 0, 1] = float(yaw)
        with torch.no_grad():
            vertices = gnm_torch(identity_mps, expression_t, pose_t, translation_mps)[0]
        return vertices
    attachment = GaussianAttachment.bind(
        neutral, gnm.triangles, binding_data["triangle_ids"], binding_data["barycentric"],
        scales=binding_data["scales"],
    )
    faces = torch.as_tensor(gnm.triangles, dtype=torch.long, device="mps")
    neutral_t = torch.as_tensor(neutral, dtype=torch.float32, device="mps")
    means, rotations, scales = attachment.evaluate(neutral_t, faces)
    colors = torch.as_tensor(binding_data["colors"], dtype=torch.float32, device="mps")
    opacities = torch.full((len(means),), .95, dtype=torch.float32, device="mps")
    quats = torch.zeros((len(means), 4), dtype=torch.float32, device="mps")
    quats[:, 0] = 1.0

    center_np = (neutral.min(0) + neutral.max(0)) * .5
    distance = float(np.max(neutral.max(0) - neutral.min(0)) * 1.8)
    eye = torch.as_tensor(center_np + distance * np.array([0., 0., 1.]), dtype=torch.float32, device="mps")
    target = torch.as_tensor(center_np, dtype=torch.float32, device="mps")
    fx = fy = 512 * 1.85
    background = torch.tensor([.08, .08, .09], dtype=torch.float32, device="mps")
    if a.backend == "metalsplat":
        camera = Camera.look_at(eye, target, torch.tensor([0., 1., 0.], device="mps"), fx, fy, 256., 256., N, N)
        splats = GaussianModel(means, scales=scales, quats=quats, opacities=opacities, colors=colors).to("mps")
        def render_once():
            with torch.no_grad():
                return render(splats, camera, background=background)
    else:
        right = camera.R_wc if False else None
        # Identical look-at transform and intrinsics, in gsplat's convention.
        forward = target - eye
        forward = forward / forward.norm()
        right = torch.linalg.cross(forward, torch.tensor([0., 1., 0.], device="mps"), dim=-1)
        right = right / right.norm()
        down = torch.linalg.cross(forward, right, dim=-1)
        Rwc = torch.stack([right, down, forward], dim=0)
        twc = -Rwc @ eye
        viewmat = torch.eye(4, dtype=torch.float32, device="mps")
        viewmat[:3, :3] = Rwc
        viewmat[:3, 3] = twc
        K = torch.tensor([[fx, 0., 256.], [0., fy, 256.], [0., 0., 1.]], dtype=torch.float32, device="mps")
        def render_once():
            rgb, alpha, _ = rasterization(
                means, quats, scales, opacities, colors, viewmat[None], K[None],
                width=N, height=N, packed=False, backgrounds=background[None],
                radius_clip=a.radius_clip, tile_size=a.tile_size,
            )
            return rgb[0]

    # Compile/warm kernels before measuring completed frame throughput.
    first_start = time.perf_counter()
    image = render_once()
    torch.mps.synchronize()
    first_render_seconds = time.perf_counter() - first_start
    for _ in range(10):
        render_once()
    torch.mps.synchronize()
    start = time.perf_counter()
    for _ in range(a.frames):
        image = render_once()
    torch.mps.synchronize()
    render_seconds = time.perf_counter() - start
    a.out.mkdir(parents=True, exist_ok=True)
    image_np = (image.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(image_np).save(a.out / f"{a.backend}.png")

    channels = np.zeros((1, xr.expression_dim), np.float32)
    channel_ids = {str(n): i for i, n in enumerate(xr.expression_names)}
    channels[0, channel_ids["jaw_drop"]] = .8
    jaw_expr = converter.openxr_to_pca(channels)[0]
    gnm_times, attach_times, combined_times = [], [], []
    deformed_states = []
    for _ in range(20):
        st = time.perf_counter()
        deformed_t = evaluate_gnm(jaw_expr)
        torch.mps.synchronize()
        gnm_times.append(time.perf_counter() - st)
        st = time.perf_counter()
        attachment.evaluate(deformed_t, faces)
        torch.mps.synchronize()
        attach_times.append(time.perf_counter() - st)
        combined_times.append(gnm_times[-1] + attach_times[-1])
        deformed_states.append((deformed_t, attachment.evaluate(deformed_t, faces)))

    # End-to-end dynamic path: change jaw amplitude, evaluate native GNM,
    # update attached splats, and render each frame at 512 square.
    dynamic_count = min(a.frames, 120) if a.dynamic_seconds <= 0 else 0
    dynamic_ms = []
    dynamic_start = time.perf_counter()
    i = 0
    while (i < dynamic_count) if a.dynamic_seconds <= 0 else (time.perf_counter() - dynamic_start < a.dynamic_seconds):
        amp = 0.2 + 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * i / 48))
        yaw = 0.28 * np.sin(2 * np.pi * i / 90)
        st = time.perf_counter()
        frame_expr = jaw_expr * np.float32(amp)
        deformed_t = evaluate_gnm(frame_expr, yaw)
        dyn_means, dyn_rotations, dyn_scales = attachment.evaluate(deformed_t, faces)
        if a.backend == "metalsplat":
            with torch.no_grad():
                splats.means.copy_(dyn_means)
                splats.raw_scales.copy_(dyn_scales.clamp_min(1e-8).log())
            image_dyn = render(splats, camera, background=background)
        else:
            rgb_dyn, _, _ = rasterization(
                dyn_means, quats, dyn_scales, opacities, colors,
                viewmat[None], K[None], width=N, height=N, packed=False,
                backgrounds=background[None], radius_clip=a.radius_clip,
                tile_size=a.tile_size,
            )
            image_dyn = rgb_dyn[0]
        torch.mps.synchronize()
        dynamic_ms.append((time.perf_counter() - st) * 1000)
        i += 1
    dynamic_count = len(dynamic_ms)
    dynamic_seconds = sum(dynamic_ms) / 1000
    report = {
        "backend": a.backend,
        "backend_version": str(backend_version),
        "host": "Apple M5",
        "device": "PyTorch MPS / Apple Metal",
        "gnm_evaluation_device": "PyTorch MPS" if a.gnm_device == "mps" else "NumPy CPU (mesh transferred to MPS)",
        "resolution": [N, N],
        "gaussian_count": int(len(means)),
        "radius_clip_pixels": a.radius_clip,
        "tile_size": a.tile_size,
        "render": {"first_completed_frame_seconds_including_shader_warmup": first_render_seconds, "steady_frames": a.frames, "steady_render_seconds": render_seconds, "fps": a.frames / render_seconds},
        "deformation": {"gnm_mesh_eval_p50_ms": float(np.median(gnm_times) * 1000), "mps_attachment_update_p50_ms": float(np.median(attach_times) * 1000), "combined_p50_ms": float(np.median(combined_times) * 1000), "samples": len(gnm_times)},
        "dynamic_end_to_end": {"frames": dynamic_count, "seconds": dynamic_seconds, "delivered_fps": dynamic_count / dynamic_seconds, "frame_latency_p50_ms": float(np.percentile(dynamic_ms, 50)), "frame_latency_p95_ms": float(np.percentile(dynamic_ms, 95)), "frames_over_33_33ms": int(np.sum(np.asarray(dynamic_ms) > (1000 / 30))), "expression": "varying native GNM jaw-drop amplitude and root head yaw; render included"},
        "peak_process_rss_bytes": peak_rss_bytes(),
        "gpu_utilization": "not exposed per process by the backend; not sampled",
        "gpu_memory_peak": "not exposed by the backend; process peak RSS is reported separately",
        "visual_artifact": f"{a.out / (a.backend + '.png')}",
        "dynamic_visual_artifact": f"{a.out / (a.backend + '_' + a.gnm_device + '_dynamic.png')}",
        "visual_quality_note": "Flat palette geometry probe; not a photorealistic quality test. Cross-backend PSNR/SSIM and visual review are separate.",
    }
    (a.out / f"{a.backend}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    Image.fromarray((image_dyn.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(
        a.out / f"{a.backend}_{a.gnm_device}_dynamic.png"
    )
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
