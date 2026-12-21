#!/usr/bin/env python3
"""Measure regional GNM Gaussian attachment behavior on native MPS states.

This reports mechanical attachment and deformation diagnostics. It does not
claim that a correspondence is anatomically correct without an independent
landmark/surface ground truth.
"""
from __future__ import annotations

import json
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from gnm.shape import gnm_numpy, gnm_pytorch
from gnm.shape.conversion.openxr import openxr_conversion

from gnm_gaussian_avatar import GaussianAttachment


def summary(x: np.ndarray) -> dict[str, float | int | None]:
    x = np.asarray(x, np.float64).reshape(-1)
    if not len(x):
        return {"count": 0, "p50": None, "p95": None, "max": None}
    return {"count": int(len(x)), "p50": float(np.percentile(x, 50)),
            "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gnm_gaussian_sh_degree1_512.pt"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/gnm_region_attachment_diagnostics.json"))
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; refusing a CPU fallback")
    torch.set_default_device("mps")
    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4,
                                    variant=gnm_numpy.GNMVariant.HEAD)
    xr = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4,
                                   variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    converter = openxr_conversion.OpenXRConversion.from_remote(
        gnm_numpy.GNMMajorVersion.V4, pca_gnm=gnm, openxr_gnm=xr)
    gnm_torch = gnm_pytorch.GNM.from_gnm(gnm).to("mps")
    fit = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = fit["identity"].reshape(-1, gnm.identity_dim)[0].astype(np.float32)
    neutral_np = np.asarray(gnm(identity, np.zeros(gnm.expression_dim, np.float32),
                               np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float32)
    checkpoint_path = args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="mps", weights_only=False)
    triangle_ids = np.asarray(checkpoint["triangle_ids"], np.int64)
    bary = np.asarray(checkpoint["barycentric"], np.float32)
    offsets = np.asarray(checkpoint["local_offsets"], np.float32)
    local_rotations = np.asarray(checkpoint["local_rotations"], np.float32)
    scales = np.exp(checkpoint["model_state"]["raw_scales"].detach().cpu().numpy()).astype(np.float32)
    attachment = GaussianAttachment.bind(neutral_np, gnm.triangles, triangle_ids, bary,
                                         local_offsets=offsets, local_rotations=local_rotations,
                                         scales=scales)
    faces = torch.as_tensor(gnm.triangles, dtype=torch.long, device="mps")
    identity_t = torch.as_tensor(identity[None], dtype=torch.float32, device="mps")
    zero_pose = torch.zeros((1, gnm.num_joints, 3), dtype=torch.float32, device="mps")
    zero_trans = torch.zeros((1, 3), dtype=torch.float32, device="mps")
    channels = {name: i for i, name in enumerate(xr.expression_names)}
    states: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label, values in {
        "neutral": {},
        "smile": {"lip_corner_puller_l": .75, "lip_corner_puller_r": .75},
        "jaw_open": {"jaw_drop": .75},
        "blink": {"eyes_closed_l": .8, "eyes_closed_r": .8},
        "asymmetric": {"lip_corner_puller_l": .8, "lip_corner_puller_r": .2, "jaw_drop": .35},
    }.items():
        xr_expr = np.zeros((1, xr.expression_dim), np.float32)
        for name, value in values.items():
            xr_expr[0, channels[name]] = value
        states[label] = (np.asarray(converter.openxr_to_pca(xr_expr), np.float32), np.zeros((gnm.num_joints, 3), np.float32))
    yaw = np.zeros((gnm.num_joints, 3), np.float32); yaw[0, 1] = .2
    states["head_yaw_0p2rad"] = (np.zeros((1, gnm.expression_dim), np.float32), yaw)

    region_names = ["forehead_region", "left_orbital_region", "right_orbital_region",
                    "nose_region", "upper_lip_region", "lower_lip_region", "chin_region",
                    "upper_lip", "lower_lip", "mouth_sock", "left_eye", "right_eye",
                    "eye_sockets", "scleras", "irises", "pupils", "teeth", "gums", "tongue"]
    region_ids = {name: np.asarray(gnm.triangle_indices_for_group(name), np.int64) for name in region_names}
    region_masks = {name: np.isin(triangle_ids, ids) for name, ids in region_ids.items()}
    region_masks["hair_shell"] = np.arange(len(triangle_ids)) >= len(triangle_ids) - int(checkpoint.get("hair_shell_gaussian_count", 8046))
    bind_bary_valid = np.isfinite(bary).all(1) & (np.abs(bary.sum(1) - 1.0) <= 1e-5) & (bary.min(1) >= -1e-5)
    bind_offset_norm = np.linalg.norm(offsets, axis=1)
    bind_tri = neutral_np[gnm.triangles[triangle_ids]]
    # GaussianAttachment local coordinate z is the bind-triangle normal
    # component. Its sign is reported without calling it penetration because
    # GNM group winding is not independently verified here.
    signed_normal_offset = offsets[:, 2]
    neutral_t = torch.as_tensor(neutral_np, dtype=torch.float32, device="mps")
    neutral_means, _, _ = attachment.evaluate(neutral_t, faces)
    neutral_means_np = neutral_means.detach().cpu().numpy()
    report_states = {}
    start = time.perf_counter()
    for name, (expr_np, pose_np) in states.items():
        expr_t = torch.as_tensor(expr_np, dtype=torch.float32, device="mps")
        pose_t = torch.as_tensor(pose_np[None], dtype=torch.float32, device="mps")
        with torch.no_grad():
            mesh = gnm_torch(identity_t, expr_t, pose_t, zero_trans)[0]
            means, rotations, current_scales = attachment.evaluate(mesh, faces)
        torch.mps.synchronize()
        means_np = means.detach().cpu().numpy()
        rot_np = rotations.detach().cpu().numpy()
        scale_np = current_scales.detach().cpu().numpy()
        tri = mesh.detach().cpu().numpy()[gnm.triangles[triangle_ids]]
        area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
        bind_area = .5 * np.linalg.norm(np.cross(bind_tri[:, 1] - bind_tri[:, 0], bind_tri[:, 2] - bind_tri[:, 0]), axis=-1)
        area_ratio = area / np.maximum(bind_area, 1e-12)
        ortho = np.linalg.norm(np.swapaxes(rot_np, 1, 2) @ rot_np - np.eye(3), axis=(1, 2))
        per_region = {}
        displacement = np.linalg.norm(means_np - neutral_means_np, axis=1)
        for region, mask in region_masks.items():
            per_region[region] = {
                "gaussian_count": int(mask.sum()),
                "center_displacement_m": summary(displacement[mask]),
                "surface_offset_m": summary(bind_offset_norm[mask]),
                "signed_bind_normal_offset_m": summary(signed_normal_offset[mask]),
                "triangle_area_ratio": summary(area_ratio[mask]),
                "rotation_orthogonality_error": summary(ortho[mask]),
                "scale_xyz_min_m": [float(x) for x in scale_np[mask].min(axis=0)] if mask.any() else None,
                "scale_xyz_max_m": [float(x) for x in scale_np[mask].max(axis=0)] if mask.any() else None,
                "all_finite": bool(np.isfinite(means_np[mask]).all() and np.isfinite(rot_np[mask]).all() and np.isfinite(scale_np[mask]).all()),
            }
        report_states[name] = {
            "gnm_mesh_finite": bool(np.isfinite(mesh.detach().cpu().numpy()).all()),
            "degenerate_bound_triangles": int(np.count_nonzero(area <= 1e-12)),
            "area_ratio_below_0p25": int(np.count_nonzero(area_ratio < .25)),
            "area_ratio_above_4": int(np.count_nonzero(area_ratio > 4.0)),
            "barycentric_valid_all": bool(bind_bary_valid.all()),
            "regions": per_region,
        }
    elapsed = time.perf_counter() - start
    report = {
        "host": "Apple M5 16 GB", "device": "GNM PyTorch MPS / Apple Metal",
        "checkpoint": str(checkpoint_path), "gaussian_count": int(len(triangle_ids)),
        "hair_shell_count": int(checkpoint.get("hair_shell_gaussian_count", 8046)),
        "gnm_identity_dim": int(gnm.identity_dim), "gnm_expression_dim": int(gnm.expression_dim),
        "state_count": len(report_states), "diagnostic_seconds": elapsed,
        "barycentric_valid_count": int(bind_bary_valid.sum()),
        "barycentric_invalid_count": int((~bind_bary_valid).sum()),
        "interpretation_limit": "These metrics verify numeric stability and fixed triangle attachment. Group membership and local offsets are not independent proof of correct anatomical correspondence or absence of opposing-surface penetration.",
        "states": report_states,
    }
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
