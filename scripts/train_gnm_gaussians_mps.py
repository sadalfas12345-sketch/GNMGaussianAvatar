#!/usr/bin/env python3
"""Low-resolution GNM-bound Gaussian appearance fit on Apple MPS.

Per-Gaussian color, opacity, and bounded center offsets are optimized here.
The center offsets are saved in each GNM triangle's local frame, so they remain
attached under facial deformation. One full profile is held out from the
photometric loss and evaluated independently.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import cv2
from PIL import Image
from metalsplat import Camera, GaussianModel, render
from metalsplat.losses import gaussian_splatting_loss, psnr, ssim
from gnm.shape import gnm_numpy
from gnm_gaussian_avatar import GaussianAttachment


def matrix_to_quaternion(m: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to normalized wxyz quaternions."""
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    qabs = torch.sqrt(torch.clamp(torch.stack((
        1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
        1 - m00 + m11 - m22, 1 - m00 - m11 + m22,
    ), dim=-1), min=0.0))
    candidates = torch.stack((
        torch.stack((qabs[:, 0] ** 2, m21 - m12, m02 - m20, m10 - m01), dim=-1),
        torch.stack((m21 - m12, qabs[:, 1] ** 2, m10 + m01, m02 + m20), dim=-1),
        torch.stack((m02 - m20, m10 + m01, qabs[:, 2] ** 2, m21 + m12), dim=-1),
        torch.stack((m10 - m01, m20 + m02, m21 + m12, qabs[:, 3] ** 2), dim=-1),
    ), dim=1)
    candidates = candidates / (2.0 * qabs.clamp_min(1e-8)[:, :, None])
    idx = torch.argmax(qabs, dim=-1)
    quat = candidates[torch.arange(len(m), device=m.device), idx]
    return torch.nn.functional.normalize(quat, dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--scale-factor", type=float, default=1.0)
    parser.add_argument("--scalp-scale-factor", type=float)
    parser.add_argument("--hair-scale-factor", type=float, default=0.4,
                        help="Independent multiplier for appended hair-shell Gaussian scales")
    parser.add_argument("--max-offset", type=float, default=0.03)
    parser.add_argument("--offset-mode", choices=["all", "dark_surface"], default="dark_surface")
    parser.add_argument("--offset-regularization", type=float, default=20.0)
    parser.add_argument("--scale-regularization", type=float, default=0.25)
    parser.add_argument("--scale-log-bound", type=float, default=0.7)
    parser.add_argument("--views-per-step", type=int, default=1)
    parser.add_argument("--holdout", type=str, default="view_06.png")
    parser.add_argument("--hair-binding", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/appearance_lowres"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gnm_gaussian_lowres.pt"))
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; refusing CPU fallback")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    fit = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = fit["identity"].reshape(-1, gnm.identity_dim)[0].astype(np.float32)
    neutral = np.asarray(gnm(identity, np.zeros(gnm.expression_dim, np.float32),
                             np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float32)
    base_binding = np.load("outputs/metal_head/gnm_attachment.npz")
    binding_ids = np.asarray(base_binding["triangle_ids"], np.int32)
    binding_bary = np.asarray(base_binding["barycentric"], np.float32)
    binding_scales = np.asarray(base_binding["scales"], np.float32)
    initial_local_offsets = np.zeros((len(binding_ids), 3), np.float32)
    base_count = len(binding_ids)
    # Identity is the local-frame neutral for mesh-bound skin splats: evaluate()
    # rotates it with the current GNM triangle frame. Hair splats below carry an
    # explicit bind-frame-relative orientation to produce an anisotropic shell.
    initial_local_rotations = np.broadcast_to(np.eye(3, dtype=np.float32),
                                               (base_count, 3, 3)).copy()
    hair_count = 0
    if args.hair_binding is not None:
        hair = np.load(args.hair_binding)
        hair_count = len(hair["triangle_ids"])
        binding_ids = np.concatenate((binding_ids, np.asarray(hair["triangle_ids"], np.int32)))
        binding_bary = np.concatenate((binding_bary, np.asarray(hair["barycentric"], np.float32)))
        binding_scales = np.concatenate((binding_scales, np.asarray(hair["scales"], np.float32)))
        initial_local_offsets = np.concatenate((initial_local_offsets, np.asarray(hair["local_offsets"], np.float32)))
        if "local_rotations" not in hair:
            raise ValueError("Hair binding has no surface-local orientation; rebuild the shell attachment")
        initial_local_rotations = np.concatenate((initial_local_rotations,
                                                  np.asarray(hair["local_rotations"], np.float32)))
    attachment = GaussianAttachment.bind(neutral, gnm.triangles, binding_ids,
                                         binding_bary, local_offsets=initial_local_offsets,
                                         local_rotations=initial_local_rotations,
                                         scales=binding_scales)
    faces = torch.as_tensor(gnm.triangles, dtype=torch.long, device="mps")
    neutral_t = torch.as_tensor(neutral, dtype=torch.float32, device="mps")
    means, rotations, scales = attachment.evaluate(neutral_t, faces)
    if args.scale_factor <= 0:
        raise ValueError("scale-factor must be positive")
    if args.scalp_scale_factor is not None and args.scalp_scale_factor <= 0:
        raise ValueError("scalp-scale-factor must be positive")
    if args.hair_scale_factor <= 0:
        raise ValueError("hair-scale-factor must be positive")
    base_scales = scales.detach().clone()
    quats = matrix_to_quaternion(rotations)

    report = json.loads(Path("outputs/references/camera_fit/camera_calibration_report.json").read_text())
    camera_records = {record["view"]: record for record in report["views"]}
    paths = sorted(Path("assets/references/expanded").glob("view_*.png"))
    width = int(args.width)
    data = {}
    for path in paths:
        image = Image.open(path).convert("RGB")
        src_w, src_h = image.size
        height = round(src_h * width / src_w)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        target_np = np.asarray(image).astype(np.float32) / 255.0
        target = torch.as_tensor(target_np, device="mps")
        record = camera_records[path.name]
        K = np.asarray(record["camera_matrix"], np.float32)
        scale_x, scale_y = width / src_w, height / src_h
        rvec = np.asarray(record["rotation_vector"], np.float32)
        tvec = np.asarray(record["translation_vector"], np.float32)
        import cv2
        R, _ = cv2.Rodrigues(rvec)
        cam = Camera(torch.as_tensor(R, dtype=torch.float32, device="mps"),
                     torch.as_tensor(tvec, dtype=torch.float32, device="mps"),
                     float(K[0, 0] * scale_x), float(K[1, 1] * scale_y),
                     float(K[0, 2] * scale_x), float(K[1, 2] * scale_y), width, height)
        target_u8 = (target_np * 255.0).round().clip(0, 255).astype(np.uint8)
        corner_pixels = np.concatenate([
            target_u8[:24, :24].reshape(-1, 3), target_u8[:24, -24:].reshape(-1, 3),
            target_u8[-24:, :24].reshape(-1, 3), target_u8[-24:, -24:].reshape(-1, 3),
        ])
        bg_rgb = np.median(corner_pixels, axis=0).astype(np.uint8)
        bg = torch.as_tensor(bg_rgb / 255.0, dtype=torch.float32, device="mps")
        lab = cv2.cvtColor(target_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg_lab = cv2.cvtColor(bg_rgb.reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
        foreground = (np.linalg.norm(lab - bg_lab[None, None, :], axis=-1) > 10.0).astype(np.uint8)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        foreground = np.zeros_like(foreground)
        if contours:
            cv2.drawContours(foreground, [max(contours, key=cv2.contourArea)], -1, 1, -1)
        data[path.name] = (cam, target, bg, foreground)

    # Initialize RGB by sampling GNM-bound points only from front-facing
    # triangles, then average valid surface observations across training views.
    centers_np = means.detach().cpu().numpy()
    tri = gnm.triangles[binding_ids]
    v = neutral[tri]
    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    color_sum = np.zeros((len(means), 3), np.float64)
    color_count = np.zeros(len(means), np.float64)
    visible_count_by_view: dict[str, int] = {}
    occluded_by_view: dict[str, int] = {}
    train_names = [p.name for p in paths if p.name != args.holdout]
    if args.holdout not in data or len(train_names) < 2:
        raise ValueError("Holdout view missing or too few training views")
    for name in train_names:
        cam, target, _, foreground = data[name]
        R = cam.R_wc.detach().cpu().numpy(); t = cam.t_wc.detach().cpu().numpy()
        camera_pos = -R.T @ t
        xyz_cam = centers_np @ R.T + t
        uv = np.stack([cam.fx * xyz_cam[:, 0] / np.maximum(xyz_cam[:, 2], 1e-6) + cam.cx,
                       cam.fy * xyz_cam[:, 1] / np.maximum(xyz_cam[:, 2], 1e-6) + cam.cy], axis=1)
        to_camera = camera_pos[None] - centers_np
        front_facing = ((xyz_cam[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < width-1) &
                        (uv[:, 1] >= 0) & (uv[:, 1] < data[name][1].shape[0]-1) &
                        ((normals * to_camera).sum(-1) > 0))
        # A camera-facing centroid may still lie behind a cheek, nose, ear, or
        # the opposite side of the head. Build a conservative depth buffer in
        # small pixel cells from all attached surface points before sampling.
        # This rejects rear-surface colors that otherwise leak through the
        # front surface into the baked appearance.
        cell_size = 3
        grid_h = (data[name][1].shape[0] + cell_size - 1) // cell_size
        grid_w = (width + cell_size - 1) // cell_size
        cell_x = np.clip((uv[:, 0] / cell_size).astype(np.int32), 0, grid_w - 1)
        cell_y = np.clip((uv[:, 1] / cell_size).astype(np.int32), 0, grid_h - 1)
        cell_id = cell_y * grid_w + cell_x
        zbuffer = np.full(grid_h * grid_w, np.inf, np.float32)
        depth_valid = (xyz_cam[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < data[name][1].shape[0])
        np.minimum.at(zbuffer, cell_id[depth_valid], xyz_cam[depth_valid, 2])
        depth_visible = xyz_cam[:, 2] <= zbuffer[cell_id] + 0.004
        geometric_visible = front_facing & depth_visible
        visible = geometric_visible.copy()
        ids_all = np.flatnonzero(visible)
        px_all = np.rint(uv[ids_all, 0]).astype(int)
        py_all = np.rint(uv[ids_all, 1]).astype(int)
        foreground_visible = foreground[py_all, px_all] > 0
        visible[ids_all] &= foreground_visible
        visible_count_by_view[name] = int(np.sum(visible))
        occluded_by_view[name] = int(np.sum(front_facing & ~depth_visible))
        target_np = target.cpu().numpy()
        ids = np.flatnonzero(visible)
        x, y = np.rint(uv[ids, 0]).astype(int), np.rint(uv[ids, 1]).astype(int)
        color_sum[ids] += target_np[y, x]
        color_count[ids] += 1
    fallback = np.asarray([0.58, 0.36, 0.28], np.float32)
    initial_colors = np.where(color_count[:, None] > 0, color_sum / np.maximum(color_count[:, None], 1), fallback)
    initial_colors = np.clip(initial_colors, 0.01, 0.99).astype(np.float32)
    skin_triangles = gnm.triangle_indices_for_group("skin")
    is_skin = np.isin(binding_ids, skin_triangles)
    luminance = initial_colors @ np.asarray([0.2126, 0.7152, 0.0722], np.float32)
    dark_skin_np = is_skin & (luminance < 0.34) & (color_count > 0)
    if args.offset_mode == "dark_surface":
        movable_np = dark_skin_np
    else:
        movable_np = np.ones(len(means), dtype=bool)
    scale_np = base_scales.cpu().numpy() * float(args.scale_factor)
    if hair_count:
        scale_np[base_count:] = base_scales.cpu().numpy()[base_count:] * float(args.hair_scale_factor)
    if args.scalp_scale_factor is not None:
        scalp_scale_mask = dark_skin_np.copy()
        scalp_scale_mask[base_count:] = False
        scale_np[scalp_scale_mask] = base_scales.cpu().numpy()[scalp_scale_mask] * float(args.scalp_scale_factor)
    scales = torch.as_tensor(scale_np, dtype=torch.float32, device="mps")
    initial_opacity = np.where(color_count > 0, 0.92, 0.08).astype(np.float32)
    opacities = torch.as_tensor(initial_opacity, dtype=torch.float32, device="mps")
    model = GaussianModel(means.detach(), scales=scales.detach(), quats=quats,
                          opacities=opacities, colors=torch.as_tensor(initial_colors, device="mps")).to("mps")
    # Small appearance refinements are allowed to move each splat away from its
    # bind point. The final delta is converted back to the triangle-local frame
    # and stays bounded so the mesh remains the source of motion.
    bind_means = means.detach().clone()
    model.means.requires_grad_(True)
    movable = torch.as_tensor(movable_np, dtype=torch.float32, device="mps")
    model.means.register_hook(lambda grad: grad * movable[:, None])
    bind_raw_scales = model.raw_scales.detach().clone()
    model.raw_scales.requires_grad_(True)
    model.raw_quats.requires_grad_(False)
    optimizer = torch.optim.Adam([
        {"params": [model.means], "lr": 0.0005},
        {"params": [model.raw_scales], "lr": 0.002},
        {"params": [model.raw_colors], "lr": 0.03},
        {"params": [model.raw_opacities], "lr": 0.006},
    ])
    background_by_view = {name: value[2] for name, value in data.items()}
    rng = np.random.default_rng(123)
    losses = []
    start = time.perf_counter()
    for step in range(args.iterations):
        batch_ids = rng.choice(len(train_names), size=min(args.views_per_step, len(train_names)), replace=False)
        optimizer.zero_grad(set_to_none=True)
        photometric = []
        for view_id in batch_ids:
            cam, target, bg, _ = data[train_names[int(view_id)]]
            pred = render(model, cam, background=bg)
            photometric.append(gaussian_splatting_loss(pred, target, lambda_dssim=0.2))
        delta = (model.means - bind_means) * movable[:, None]
        scale_delta = model.raw_scales - bind_raw_scales
        loss = torch.stack(photometric).mean()
        loss = loss + float(args.offset_regularization) * delta.square().sum(-1).mean()
        loss = loss + float(args.scale_regularization) * scale_delta.square().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta = (model.means - bind_means) * movable[:, None]
            lengths = torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp_min(1e-8)
            model.means.copy_(bind_means + delta * torch.clamp(float(args.max_offset) / lengths, max=1.0))
            model.raw_scales.copy_(bind_raw_scales + (model.raw_scales - bind_raw_scales).clamp(
                -float(args.scale_log_bound), float(args.scale_log_bound)))
        if step % 25 == 0 or step == args.iterations - 1:
            torch.mps.synchronize()
            losses.append({"step": step + 1, "loss": float(loss.detach().cpu())})
    torch.mps.synchronize()
    training_seconds = time.perf_counter() - start

    metrics = {}
    for name, (cam, target, bg, _) in data.items():
        with torch.no_grad():
            pred = render(model, cam, background=bg).clamp(0, 1)
            metrics[name] = {"psnr_db": float(psnr(pred, target).cpu()), "ssim": float(ssim(pred, target).cpu())}
            arr = (pred.cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(output / f"{Path(name).stem}_render.png")
            Image.fromarray((target.cpu().numpy() * 255).astype(np.uint8)).save(output / f"{Path(name).stem}_target.png")
    # Express learned center displacements in the attachment's neutral local
    # frame. The frame rotates with the bound GNM triangle at runtime.
    tri_t = neutral_t[faces[torch.as_tensor(binding_ids, device="mps")]]
    tangent = torch.nn.functional.normalize(tri_t[:, 1] - tri_t[:, 0], dim=-1)
    normal = torch.nn.functional.normalize(torch.linalg.cross(tri_t[:, 1] - tri_t[:, 0], tri_t[:, 2] - tri_t[:, 0]), dim=-1)
    bitangent = torch.nn.functional.normalize(torch.linalg.cross(normal, tangent), dim=-1)
    frame = torch.stack((tangent, bitangent, normal), dim=-1)
    learned_offsets = torch.einsum("nji,nj->ni", frame, model.means.detach() - bind_means).cpu().numpy()
    local_offsets = initial_local_offsets + learned_offsets
    torch.save({
        "identity": identity, "triangle_ids": binding_ids,
        "barycentric": binding_bary, "local_offsets": local_offsets,
        "local_rotations": initial_local_rotations,
        "model_state": model.state_dict(),
        "training_views": train_names, "holdout": args.holdout,
        "resolution": [width, round(431 * width / 405)],
    }, args.checkpoint)
    report_out = {
        "host": "Apple M5 16 GB", "backend": "MetalSplat / PyTorch MPS",
        "iterations": args.iterations, "resolution": [width, data[paths[0].name][1].shape[0]],
        "gaussian_count": int(len(means)), "hair_shell_gaussian_count": int(hair_count),
        "hair_binding": str(args.hair_binding) if args.hair_binding else None,
        "training_views": train_names, "held_out_view": args.holdout,
        "optimized_parameters": ["per-Gaussian RGB", "opacity", "bounded local-frame center offsets", "bounded Gaussian scales"],
        "initial_gaussian_scale_factor": args.scale_factor,
        "initial_scalp_scale_factor": args.scalp_scale_factor,
        "initial_hair_scale_factor": args.hair_scale_factor,
        "maximum_center_offset_m": float(args.max_offset),
        "offset_mode": args.offset_mode,
        "movable_center_count": int(movable_np.sum()),
        "movable_center_fraction": float(movable_np.mean()),
        "offset_regularization": float(args.offset_regularization),
        "scale_regularization": float(args.scale_regularization),
        "scale_log_bound": float(args.scale_log_bound),
        "views_per_step": int(min(args.views_per_step, len(train_names))),
        "mean_center_offset_m": float(torch.linalg.vector_norm(model.means.detach() - bind_means, dim=-1).mean().cpu()),
        "p95_center_offset_m": float(torch.quantile(torch.linalg.vector_norm(model.means.detach() - bind_means, dim=-1), 0.95).cpu()),
        "max_center_offset_m": float(torch.linalg.vector_norm(model.means.detach() - bind_means, dim=-1).max().cpu()),
        "fixed_parameters": ["GNM identity", "GNM topology", "triangle attachments", "quaternions"],
        "training_seconds": training_seconds, "loss_samples": losses,
        "view_metrics": metrics,
        "train_mean_psnr_db": float(np.mean([metrics[n]["psnr_db"] for n in train_names])),
        "holdout_psnr_db": metrics[args.holdout]["psnr_db"],
        "holdout_ssim": metrics[args.holdout]["ssim"],
        "gaussians_with_multiview_color_observation": int(np.sum(color_count > 0)),
        "mean_training_views_observing_gaussian": float(np.mean(color_count)),
        "visibility_method": "camera-facing check plus 3px cell depth buffer; 4mm depth tolerance",
        "foreground_method": "largest background-difference contour after Lab-distance threshold 10 and 5px close; unobserved splats start at opacity 0.08",
        "visible_color_samples_by_view": visible_count_by_view,
        "occluded_front_facing_samples_by_view": occluded_by_view,
        "peak_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "checkpoint": str(args.checkpoint),
        "limits": ["appearance fit requires independent visual acceptance", "visual-hull hair shell only approximates silhouette and visible color", "no high-frequency appearance score", "not a final realism result"],
    }
    (output / "training_report.json").write_text(json.dumps(report_out, indent=2) + "\n")
    print(json.dumps(report_out, indent=2))


if __name__ == "__main__":
    main()
