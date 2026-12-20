#!/usr/bin/env python3
"""Render low-resolution colored GNM-bound head samples using MetalSplat."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion
from metalsplat import Camera, GaussianModel, render
from gnm_gaussian_avatar import GaussianAttachment


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=Path, default=Path("assets/gnm_fit/fitted_parameters.npz"))
    p.add_argument("--out", type=Path, default=Path("outputs/metal_head"))
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--skin-gaussians", type=int, default=12000)
    args = p.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MetalSplat requires Apple MPS; no CPU fallback in this check")
    args.out.mkdir(parents=True, exist_ok=True)
    model = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    xr = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    converter = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4, pca_gnm=model, openxr_gnm=xr)
    fit = np.load(args.fit)
    ident = fit["identity"].reshape(-1, model.identity_dim)[0]
    expr = np.zeros(model.expression_dim, np.float32)
    rotations = np.zeros((model.num_joints, 3), np.float32)
    translation = np.zeros(3, np.float32)
    neutral = np.asarray(model(ident, expr, rotations, translation), np.float32)
    face_ids = model.triangle_indices_for_group("skin")
    # Crop the neck/shoulder portion because this project delivers a head-only
    # avatar. Keep vertices around the GNM chin while excluding lower neck.
    skin_centers_y = neutral[model.triangles[face_ids]].mean(axis=1)[:, 1]
    face_ids = face_ids[skin_centers_y >= 0.145]
    rng = np.random.default_rng(101)
    # One centroid splat per skin triangle gives dense, reproducible coverage;
    # random sampling is reserved for actual appearance optimization.
    chosen = face_ids
    bary = np.full((len(chosen), 3), 1 / 3, dtype=np.float32)
    # A small palette separates eyes, lips, tongue and teeth for the geometry gate.
    region_specs = [
        ("skin", chosen, bary, [0.72, 0.49, 0.39]),
        ("upper_lip", model.triangle_indices_for_group("upper_lip"), None, [0.60, 0.20, 0.22]),
        ("lower_lip", model.triangle_indices_for_group("lower_lip"), None, [0.67, 0.25, 0.28]),
        ("sclera", model.triangle_indices_for_group("scleras"), None, [0.90, 0.92, 0.88]),
        ("iris", model.triangle_indices_for_group("irises"), None, [0.40, 0.24, 0.15]),
        ("pupil", model.triangle_indices_for_group("pupils"), None, [0.035, 0.025, 0.02]),
        ("tongue", model.triangle_indices_for_group("tongue"), None, [0.79, 0.29, 0.34]),
        ("upper_teeth", model.triangle_indices_for_group("upper_teeth_and_gums"), None, [0.92, 0.88, 0.76]),
        ("lower_teeth", model.triangle_indices_for_group("lower_teeth_and_gums"), None, [0.92, 0.88, 0.76]),
    ]
    ids_all, bary_all, colors_all, scales_all, region_bindings = [], [], [], [], []
    for name, ids, b, color in region_specs:
        if not len(ids):
            continue
        if b is None:
            count = min(700, len(ids) * 2)
            ids = rng.choice(ids, count, replace=True)
            b = rng.dirichlet([1., 1., 1.], size=count).astype(np.float32)
        else:
            count = len(ids)
        binding = GaussianAttachment.bind(neutral, model.triangles, ids, b)
        region_bindings.append((name, binding))
        ids_all.extend(ids.tolist())
        bary_all.extend(b.tolist())
        colors_all.extend([color] * count)
        tri = neutral[model.triangles[ids]]
        edge_lengths = np.stack([
            np.linalg.norm(tri[:, 1] - tri[:, 0], axis=-1),
            np.linalg.norm(tri[:, 2] - tri[:, 1], axis=-1),
            np.linalg.norm(tri[:, 0] - tri[:, 2], axis=-1),
        ], axis=-1)
        sigmas = np.clip(edge_lengths.mean(axis=-1) * 1.6, 0.0015, 0.0045)
        scales_all.extend(np.repeat(sigmas[:, None], 3, axis=1).tolist())
    np.savez_compressed(
        args.out / "gnm_attachment.npz",
        triangle_ids=np.asarray(ids_all, dtype=np.int32),
        barycentric=np.asarray(bary_all, dtype=np.float32),
        colors=np.asarray(colors_all, dtype=np.float32),
        scales=np.asarray(scales_all, dtype=np.float32),
    )
    faces_t = torch.as_tensor(model.triangles, dtype=torch.long, device="mps")
    colors = np.asarray(colors_all, np.float32)
    scales = np.asarray(scales_all, np.float32)
    height = width = args.resolution
    bounds = np.stack([neutral.min(0), neutral.max(0)])
    center = (bounds[0] + bounds[1]) * .5
    radius = float(np.max(bounds[1] - bounds[0]) * 1.8)
    fx = fy = float(width) * 1.85
    camera_specs = {"front": (0., 0.), "three_quarter": (0.55, 0.), "profile": (1.45, 0.)}
    t0 = time.perf_counter()
    timings = {}
    panels = []
    for name, (yaw, pitch) in camera_specs.items():
        angle_start = time.perf_counter()
        eye = torch.tensor(center + radius * np.array([np.sin(yaw), np.sin(pitch), np.cos(yaw)]), dtype=torch.float32, device="mps")
        target = torch.tensor(center, dtype=torch.float32, device="mps")
        camera = Camera.look_at(eye, target, torch.tensor([0., 1., 0.], device="mps"), fx, fy, width/2, height/2, width, height)
        points = []
        for _, binding in region_bindings:
            centers, _, _ = binding.evaluate(torch.as_tensor(neutral, device="mps"), faces_t)
            points.append(centers)
        means = torch.cat(points)
        if name == "front":
            point_xyz = means.detach().cpu().numpy()
            point_rgb = np.clip(colors * 255, 0, 255).astype(np.uint8)
            with (args.out / "gnm_initial_cloud.ply").open("w") as ply:
                ply.write("ply\nformat ascii 1.0\n")
                ply.write(f"element vertex {len(point_xyz)}\n")
                ply.write("property float x\nproperty float y\nproperty float z\n")
                ply.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
                for xyz, rgb in zip(point_xyz, point_rgb, strict=True):
                    ply.write(f"{xyz[0]} {xyz[1]} {xyz[2]} {rgb[0]} {rgb[1]} {rgb[2]}\n")
        splats = GaussianModel(means, scales=torch.as_tensor(scales, device="mps"), colors=torch.as_tensor(colors, device="mps"), opacities=torch.full((len(means),), .95, device="mps")).to("mps")
        frame = render(splats, camera, background=torch.tensor([0.08, 0.08, 0.09], device="mps"))
        torch.mps.synchronize()
        img = (frame.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(img).save(args.out / f"{name}.png")
        panels.append(img)
        timings[name] = time.perf_counter() - angle_start
    # 3-up visual evidence image.
    Image.fromarray(np.concatenate(panels, axis=1)).save(args.out / "three_angles.png")
    # Fixed-camera expression and articulated-head states. Gaussian centers and
    # local scales are recomputed from the same bound GNM triangles each time.
    xr_index = {str(n): i for i, n in enumerate(xr.expression_names)}
    channel_sets = {
        "smile": {"lip_corner_puller_l": .9, "lip_corner_puller_r": .9},
        "jaw_open": {"jaw_drop": .85},
        "blink": {"eyes_closed_l": 1., "eyes_closed_r": 1.},
        "asymmetric": {"lip_corner_puller_l": .9, "lip_corner_puller_r": .15},
        "tongue_out": {"tongue_out": 1.},
    }
    state_channels = {}
    for state_name, channels in channel_sets.items():
        if all(channel in xr_index for channel in channels):
            row = np.zeros(xr.expression_dim, np.float32)
            for channel, value in channels.items():
                row[xr_index[channel]] = value
            state_channels[state_name] = row
    pca_values = converter.openxr_to_pca(np.stack(list(state_channels.values())))
    front_eye = torch.tensor(center + radius * np.array([0., 0., 1.]), dtype=torch.float32, device="mps")
    front_camera = Camera.look_at(front_eye, torch.tensor(center, dtype=torch.float32, device="mps"), torch.tensor([0., 1., 0.], device="mps"), fx, fy, width/2, height/2, width, height)
    expression_panels = []
    expression_seconds = {}
    def render_state(state_name: str, vertices_np: np.ndarray, out_path: Path, save: bool = True):
        start = time.perf_counter()
        vertices_t = torch.as_tensor(vertices_np, dtype=torch.float32, device="mps")
        means_parts, scale_parts = [], []
        for _, attachment in region_bindings:
            pos, _, local_scale = attachment.evaluate(vertices_t, faces_t)
            means_parts.append(pos)
            scale_parts.append(local_scale)
        state_model = GaussianModel(
            torch.cat(means_parts), scales=torch.cat(scale_parts),
            colors=torch.as_tensor(colors, device="mps"),
            opacities=torch.full((len(colors),), .95, device="mps"),
        ).to("mps")
        image = render(state_model, front_camera, background=torch.tensor([0.08, 0.08, 0.09], device="mps"))
        torch.mps.synchronize()
        image_np = (image.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        if save:
            Image.fromarray(image_np).save(out_path)
        expression_seconds[state_name] = time.perf_counter() - start
        expression_panels.append(image_np)
        return image_np
    for state_i, (state_name, pca_expr) in enumerate(zip(state_channels, pca_values, strict=True)):
        verts = np.asarray(model(ident, pca_expr, rotations, translation), np.float32)
        render_state(state_name, verts, args.out / f"{state_name}.png")
    head_joint = list(model.joint_names).index("head")
    for state_name, yaw in (("head_yaw_left", -.45), ("head_yaw_right", .45)):
        pose = rotations.copy()
        pose[head_joint, 1] = yaw
        verts = np.asarray(model(ident, expr, pose, translation), np.float32)
        render_state(state_name, verts, args.out / f"{state_name}.png")
    if expression_panels:
        cols = 4
        rows = int(np.ceil(len(expression_panels) / cols))
        canvas = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)
        for i, panel in enumerate(expression_panels):
            y, x = divmod(i, cols)
            canvas[y*height:(y+1)*height, x*width:(x+1)*width] = panel
        Image.fromarray(canvas).save(args.out / "expression_pose_grid.png")
    # Short parameter-driven mechanism clip: neutral, smile, jaw articulation,
    # blink, then a half-turn head yaw. GNM and attachment are evaluated on
    # every frame; this is deliberately labelled a colored diagnostic, not a
    # photoreal deliverable.
    import subprocess
    smile_pca = pca_values[list(state_channels).index("smile")]
    jaw_pca = pca_values[list(state_channels).index("jaw_open")]
    blink_pca = pca_values[list(state_channels).index("blink")]
    frames = []
    video_frames = 96
    for fi in range(video_frames):
        t = fi / 24.0
        if t < .8:
            smile_w = jaw_w = blink_w = 0.0
            yaw = 0.0
        elif t < 1.6:
            smile_w = min(1., (t - .8) / .3)
            jaw_w = blink_w = 0.0
            yaw = 0.0
        elif t < 3.2:
            smile_w = .55
            jaw_w = .12 + .65 * (0.5 + .5 * np.sin(2 * np.pi * 2.0 * (t - 1.6)))
            blink_w = 0.0
            yaw = 0.0
        elif t < 3.7:
            smile_w = .25
            jaw_w = 0.05
            blink_w = 1.0 if 3.35 <= t < 3.5 else 0.0
            yaw = 0.0
        else:
            smile_w = .2
            jaw_w = 0.0
            blink_w = 0.0
            yaw = .75 * (t - 3.7) / (4.0 - 3.7)
        pca_expr = smile_pca * smile_w + jaw_pca * jaw_w + blink_pca * blink_w
        pose = rotations.copy()
        pose[head_joint, 1] = yaw
        vertices_np = np.asarray(model(ident, pca_expr, pose, translation), np.float32)
        # Inline the render portion here to avoid retaining a second copy of
        # all contact-sheet frames in the renderer helper.
        vertices_t = torch.as_tensor(vertices_np, dtype=torch.float32, device="mps")
        centers_list, scales_list = [], []
        for _, attachment in region_bindings:
            pos, _, scl = attachment.evaluate(vertices_t, faces_t)
            centers_list.append(pos)
            scales_list.append(scl)
        state_model = GaussianModel(torch.cat(centers_list), scales=torch.cat(scales_list), colors=torch.as_tensor(colors, device="mps"), opacities=torch.full((len(colors),), .95, device="mps")).to("mps")
        frame = render(state_model, front_camera, background=torch.tensor([0.08, 0.08, 0.09], device="mps"))
        torch.mps.synchronize()
        frames.append((frame.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    demo_path = args.out / "gnm_motion_diagnostic.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", "24", "-i", "-", "-an", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", str(demo_path),
    ], input=b"".join(frame.tobytes() for frame in frames), check=True)
    # Exclude first-use Metal shader compilation from the steady-state render
    # rate, and fence every frame so timings represent completed GPU work.
    front_yaw = camera_specs["front"][0]
    eye = torch.tensor(center + radius * np.array([np.sin(front_yaw), 0., np.cos(front_yaw)]), dtype=torch.float32, device="mps")
    camera = Camera.look_at(eye, torch.tensor(center, dtype=torch.float32, device="mps"), torch.tensor([0., 1., 0.], device="mps"), fx, fy, width/2, height/2, width, height)
    binding_centers = torch.cat([b.evaluate(torch.as_tensor(neutral, device="mps"), faces_t)[0] for _, b in region_bindings])
    bench_model = GaussianModel(binding_centers, scales=torch.as_tensor(scales, device="mps"), colors=torch.as_tensor(colors, device="mps"), opacities=torch.full((len(binding_centers),), .95, device="mps")).to("mps")
    for _ in range(5):
        render(bench_model, camera)
    torch.mps.synchronize()
    bench_frames = 60
    bench_start = time.perf_counter()
    for _ in range(bench_frames):
        render(bench_model, camera)
    torch.mps.synchronize()
    bench_seconds = time.perf_counter() - bench_start
    report = {
        "status": "RENDERED_LOW_RESOLUTION_COLORED_GNM_HEAD",
        "renderer": "MetalSplat 0.2.0, PyTorch MPS / Apple M5",
        "upstream_commit": "84e8c3a433f71c107e9387d3f72a765436c11f6e",
        "resolution": [width, height],
        "gaussian_count": len(colors),
        "elapsed_seconds_by_angle_cumulative": timings,
        "steady_state_render_only": {"frames": bench_frames, "seconds": bench_seconds, "fps": bench_frames / bench_seconds, "gpu": "MPS; per-process utilization and device-memory peak not exposed by this API"},
        "rendered_angles": list(camera_specs),
        "rendered_expression_pose_states": list(expression_seconds),
        "expression_pose_seconds_by_state": expression_seconds,
        "diagnostic_video": {"path": str(demo_path), "frames": video_frames, "fps": 24, "duration_seconds": video_frames / 24, "audio": False, "parameters": "OpenXR curves converted to GNM PCA; GNM head yaw independently animated", "visual_quality": "colored geometry test only, not final photoreal output"},
        "material_mode": "flat region palette for deformation/visibility checks; no appearance training",
        "quality": "No realism score assigned. Inspect outputs before proceeding.",
    }
    (args.out / "render_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
