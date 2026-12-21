#!/usr/bin/env python3
"""Render a trained GNM-attached Gaussian checkpoint under native GNM states."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from metalsplat import Camera, GaussianModel, render
from gnm.shape import gnm_numpy, gnm_pytorch
from gnm.shape.conversion.openxr import openxr_conversion
from gnm_gaussian_avatar import GaussianAttachment
from gnm_gaussian_avatar.appearance import apply_expression_appearance_branches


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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--view", default="view_04.png")
    parser.add_argument("--scale-multiplier", type=float, default=1.0,
                        help="Render-only multiplier for all checkpoint Gaussian scales")
    parser.add_argument("--max-deformation-scale", type=float, default=4.0,
                        help="Cap expression-time triangle deformation scale relative to neutral")
    parser.add_argument("--diagnose-gate-orbital-skin", action="store_true",
                        help="Diagnostic only: hide GNM orbital-region splats during closure to localize blink artifacts")
    parser.add_argument("--expression-report", type=Path,
                        help="Add a fitted OpenXR expression from a saved expression-fit report")
    parser.add_argument("--output", type=Path, default=Path("outputs/checkpoint_validation"))
    args = parser.parse_args()
    if args.scale_multiplier <= 0:
        raise ValueError("scale-multiplier must be positive")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; refusing CPU fallback")
    torch.set_default_device("mps")

    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    xr = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    converter = openxr_conversion.OpenXRConversion.from_remote(
        gnm_numpy.GNMMajorVersion.V4, pca_gnm=gnm, openxr_gnm=xr
    )
    identity_npz = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = identity_npz["identity"].reshape(-1, gnm.identity_dim)[0].astype(np.float32)
    neutral_np = np.asarray(gnm(identity, np.zeros(gnm.expression_dim, np.float32),
                               np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float32)
    checkpoint = torch.load(args.checkpoint, map_location="mps", weights_only=False)
    triangle_ids = np.asarray(checkpoint["triangle_ids"], np.int32)
    barycentric = np.asarray(checkpoint["barycentric"], np.float32)
    local_offsets = np.asarray(checkpoint["local_offsets"], np.float32)
    raw_scales = checkpoint["model_state"]["raw_scales"].detach().cpu().numpy()
    local_scales = np.exp(raw_scales).astype(np.float32)
    local_scales_t = torch.as_tensor(local_scales, dtype=torch.float32, device="mps")
    local_rotations = np.asarray(checkpoint.get("local_rotations"), np.float32)
    if local_rotations.shape != (len(triangle_ids), 3, 3):
        bind_tri = neutral_np[gnm.triangles[triangle_ids]]
        tangent = bind_tri[:, 1] - bind_tri[:, 0]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-8)
        normal = np.cross(bind_tri[:, 1] - bind_tri[:, 0], bind_tri[:, 2] - bind_tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
        bitangent = np.cross(normal, tangent)
        frame = np.stack((tangent, bitangent, normal), axis=-1)
        local_rotations = np.transpose(frame, (0, 2, 1))

    faces = torch.as_tensor(gnm.triangles, dtype=torch.long, device="mps")
    identity_t = torch.as_tensor(identity[None], dtype=torch.float32, device="mps")
    gnm_torch = gnm_pytorch.GNM.from_gnm(gnm).to("mps")
    zero_pose = torch.zeros((1, gnm.num_joints, 3), dtype=torch.float32, device="mps")
    zero_translation = torch.zeros((1, 3), dtype=torch.float32, device="mps")
    attachment = GaussianAttachment.bind(
        neutral_np, gnm.triangles, triangle_ids, barycentric,
        local_offsets=local_offsets, local_rotations=local_rotations, scales=local_scales,
    )

    record = next(row for row in json.loads(Path("outputs/references/camera_fit/camera_calibration_report.json").read_text())["views"]
                  if row["view"] == args.view)
    src_w, src_h = Image.open(Path("assets/references/expanded") / args.view).size
    width, height = int(args.width), round(src_h * args.width / src_w)
    K = np.asarray(record["camera_matrix"], np.float32)
    R, _ = cv2.Rodrigues(np.asarray(record["rotation_vector"], np.float32))
    t = np.asarray(record["translation_vector"], np.float32)
    cam = Camera(torch.as_tensor(R, dtype=torch.float32, device="mps"),
                 torch.as_tensor(t, dtype=torch.float32, device="mps"),
                 float(K[0, 0] * width / src_w), float(K[1, 1] * height / src_h),
                 float(K[0, 2] * width / src_w), float(K[1, 2] * height / src_h), width, height)
    source = np.asarray(Image.open(Path("assets/references/expanded") / args.view).convert("RGB").resize((width, height)))
    corners = np.concatenate((source[:20, :20].reshape(-1, 3), source[:20, -20:].reshape(-1, 3),
                              source[-20:, :20].reshape(-1, 3), source[-20:, -20:].reshape(-1, 3)))
    background = torch.as_tensor(np.median(corners, axis=0) / 255.0, dtype=torch.float32, device="mps")
    bg_rgb = np.median(corners, axis=0).round().clip(0, 255).astype(np.uint8)
    lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_rgb.reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    foreground = (np.linalg.norm(lab - bg_lab[None, None, :], axis=-1) > 10.0).astype(np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    foreground = np.zeros_like(foreground)
    if contours:
        cv2.drawContours(foreground, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    foreground_mask = foreground.astype(bool)
    neutral_t = torch.as_tensor(neutral_np, dtype=torch.float32, device="mps")
    neutral_means, neutral_rots, neutral_scales = attachment.evaluate(neutral_t, faces)
    neutral_scales = neutral_scales * args.scale_multiplier
    sh_degree = int(checkpoint.get("sh_degree", 0))
    model = GaussianModel(neutral_means, scales=neutral_scales,
                          quats=matrix_to_quaternion(neutral_rots), sh_degree=sh_degree,
                          active_sh_degree=int(checkpoint.get("active_sh_degree", sh_degree))).to("mps")
    model.load_state_dict(checkpoint["model_state"])
    appearance_branches = checkpoint.get("expression_appearance_branches", {})
    branch_base_color = getattr(model, model.color_param_name).detach().clone()
    branch_base_opacity = model.raw_opacities.detach().clone()
    # Restore the attached neutral state after loading the trained appearance
    # parameters; checkpoint means contain the optimized neutral offsets in
    # world coordinates, while this renderer re-evaluates them through GNM.
    with torch.no_grad():
        model.means.copy_(neutral_means)
        model.raw_scales.copy_(neutral_scales.clamp_min(1e-8).log())
        model.raw_quats.copy_(matrix_to_quaternion(neutral_rots))

    presets = {
        "neutral": {},
        "smile": {"lip_corner_puller_l": .75, "lip_corner_puller_r": .75},
        "jaw_open": {"jaw_drop": .75},
        "blink": {"eyes_closed_l": .8, "eyes_closed_r": .8},
        "asymmetric": {"lip_corner_puller_l": .8, "lip_corner_puller_r": .2},
    }
    if args.expression_report is not None:
        fitted = json.loads(args.expression_report.read_text()).get("fitted_expression", {})
        if not fitted:
            raise ValueError(f"No fitted_expression in {args.expression_report}")
        presets["fitted_expression"] = {str(k): float(v) for k, v in fitted.items()}
    names = tuple(xr.expression_names)
    left_eye_triangles = gnm.triangle_indices_for_group("left_eye")
    right_eye_triangles = gnm.triangle_indices_for_group("right_eye")
    left_orbit_triangles = gnm.triangle_indices_for_group("left_orbital_region")
    right_orbit_triangles = gnm.triangle_indices_for_group("right_orbital_region")
    left_eye_gaussians = torch.as_tensor(np.isin(triangle_ids, left_eye_triangles), dtype=torch.bool, device="mps")
    right_eye_gaussians = torch.as_tensor(np.isin(triangle_ids, right_eye_triangles), dtype=torch.bool, device="mps")
    left_orbit_gaussians = torch.as_tensor(np.isin(triangle_ids, left_orbit_triangles), dtype=torch.bool, device="mps")
    right_orbit_gaussians = torch.as_tensor(np.isin(triangle_ids, right_orbit_triangles), dtype=torch.bool, device="mps")
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    start = time.perf_counter()
    for name, values in presets.items():
        openxr = np.zeros((1, len(names)), np.float32)
        for channel, value in values.items():
            openxr[0, names.index(channel)] = value
        pca = np.asarray(converter.openxr_to_pca(openxr), np.float32)
        expr = torch.as_tensor(pca, dtype=torch.float32, device="mps")
        eye_hidden = {}
        attachment_scale_report = {}
        branch_weights = {}
        with torch.no_grad():
            mesh = gnm_torch(identity_t, expr, zero_pose, zero_translation)[0]
            means_i, rot_i, scales_i = attachment.evaluate(mesh, faces)
            scale_ratio = (scales_i / local_scales_t.clamp_min(1e-8)).detach().cpu().numpy()
            for region_name, region_mask in (("all", np.ones(len(triangle_ids), dtype=bool)),
                    ("left_eye", left_eye_gaussians.detach().cpu().numpy()),
                    ("right_eye", right_eye_gaussians.detach().cpu().numpy())):
                if np.any(region_mask):
                    values_ratio = scale_ratio[region_mask]
                    attachment_scale_report[region_name] = {
                        "median_axis_scale_ratio": float(np.median(values_ratio)),
                        "p95_axis_scale_ratio": float(np.percentile(values_ratio, 95)),
                        "max_axis_scale_ratio": float(np.max(values_ratio))}
            clipped_gaussians = int(np.any(scale_ratio > args.max_deformation_scale, axis=-1).sum())
            scales_i = torch.minimum(scales_i, local_scales_t * float(args.max_deformation_scale))
            scales_i = scales_i * args.scale_multiplier
            model.means.copy_(means_i)
            model.raw_scales.copy_(scales_i.clamp_min(1e-8).log())
            model.raw_quats.copy_(matrix_to_quaternion(rot_i))
            if appearance_branches:
                branch_weights = apply_expression_appearance_branches(
                    model, appearance_branches, values, branch_base_color, branch_base_opacity)
            base_opacity = model.raw_opacities.detach().clone()
            for side, gaussian_mask, orbit_mask in (("left", left_eye_gaussians, left_orbit_gaussians),
                    ("right", right_eye_gaussians, right_orbit_gaussians)):
                blink_value = float(values.get(f"eyes_closed_{side[0]}", 0.0))
                if blink_value > 0:
                    # GNM's eye-interior attachment remains a separate surface;
                    # once the lids are mostly closed it must be occluded.
                    opacity_multiplier = max(1.0 - blink_value / 0.7, 0.0)
                    alpha = torch.sigmoid(base_opacity[gaussian_mask]) * max(opacity_multiplier, 1e-5)
                    model.raw_opacities[gaussian_mask] = torch.logit(alpha.clamp(1e-5, 1.0 - 1e-5))
                    if args.diagnose_gate_orbital_skin:
                        alpha_orbit = torch.sigmoid(base_opacity[orbit_mask]) * 1e-5
                        model.raw_opacities[orbit_mask] = torch.logit(alpha_orbit.clamp(1e-5, 1.0 - 1e-5))
                else:
                    opacity_multiplier = 1.0
                eye_hidden[side] = {"blink_value": blink_value,
                    "interior_gaussians_gated": int(gaussian_mask.sum().item()),
                    "diagnostic_orbital_gaussians_gated": int(orbit_mask.sum().item()) if args.diagnose_gate_orbital_skin else 0,
                    "opacity_multiplier": opacity_multiplier}
            render_aux = render(model, cam, background=background, return_aux=True)
            image = render_aux.image.clamp(0, 1)
            coverage = (1.0 - render_aux.final_T).clamp(0, 1)
            model.raw_opacities.copy_(base_opacity)
        torch.mps.synchronize()
        arr = (image.cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(arr).save(args.output / f"{name}.png")
        coverage_np = coverage.cpu().numpy()
        foreground_coverage = coverage_np[foreground_mask]
        background_coverage = coverage_np[~foreground_mask]
        if name == "neutral":
            heat = cv2.applyColorMap((coverage_np * 255).round().astype(np.uint8), cv2.COLORMAP_VIRIDIS)
            cv2.imwrite(str(args.output / "neutral_coverage.png"), heat)
        metrics[name] = {"rendered": str(args.output / f"{name}.png"),
                         "max_vertex_displacement_m": float(torch.linalg.vector_norm(mesh - neutral_t, dim=-1).max().cpu()),
                         "eye_interior_visibility": eye_hidden,
                         "expression_appearance_branch_weights": branch_weights,
                         "attachment_scale_ratio": attachment_scale_report,
                         "deformation_scale_cap": float(args.max_deformation_scale),
                         "gaussians_clipped_by_deformation_scale_cap": clipped_gaussians,
                         "foreground_pixel_fraction_coverage_gt_0_5": float(np.mean(foreground_coverage > 0.5)),
                         "foreground_pixel_mean_coverage": float(foreground_coverage.mean()),
                         "background_pixel_fraction_coverage_gt_0_1": float(np.mean(background_coverage > 0.1))}
    report = {
        "checkpoint": str(args.checkpoint), "width": width, "height": height,
        "gaussian_count": len(triangle_ids), "device": "PyTorch MPS / MetalSplat",
        "camera_view": args.view, "states": metrics,
        "render_seconds_for_states": time.perf_counter() - start,
        "state_count": len(metrics),
        "appearance_origin": "trained MetalSplat GNM-bound checkpoint",
        "render_only_scale_multiplier": args.scale_multiplier,
        "checkpoint_training_resolution": checkpoint.get("resolution"),
        "validation_scope": "native GNM control and attached Gaussian appearance smoke test; not an appearance pass",
    }
    (args.output / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
