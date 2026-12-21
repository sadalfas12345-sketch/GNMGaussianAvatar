#!/usr/bin/env python3
"""Seed native GNM tooth and tongue splats from an open-mouth photo.

The neutral multiview set cannot observe inner-mouth materials. This utility
projects the GNM geometry in a specified OpenXR expression into a matched
expression reference, then samples only visible tooth/tongue pixels. It never
changes GNM topology, attachments, identity, or expression channels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from gnm.shape import gnm_landmarks, gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("assets/references/expressions/view_03_open_vowel.png"))
    parser.add_argument("--camera-view", default="view_03.png")
    parser.add_argument("--expression-report", type=Path, default=Path("outputs/references/expressions/open_vowel_fit.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; refusing CPU fallback")

    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    xr = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    converter = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4, pca_gnm=gnm, openxr_gnm=xr)
    fit = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = fit["identity"].reshape(-1, gnm.identity_dim)[0].astype(np.float32)
    expression_report = json.loads(args.expression_report.read_text())
    channels = {name: i for i, name in enumerate(xr.expression_names)}
    xr_expr = np.zeros((1, len(channels)), np.float32)
    for name, value in expression_report["fitted_expression"].items():
        xr_expr[0, channels[name]] = value
    pca_expr = np.asarray(converter.openxr_to_pca(xr_expr), np.float32)[0]
    expr_vertices = np.asarray(gnm(identity, pca_expr,
                                   np.zeros((gnm.num_joints, 3), np.float32),
                                   np.zeros(3, np.float32)), np.float32)

    image = np.asarray(Image.open(args.reference).convert("RGB"))
    h, w = image.shape[:2]
    K = np.asarray(expression_report["camera_matrix"], np.float32)
    R, _ = cv2.Rodrigues(np.asarray(expression_report["rotation_vector"], np.float32))
    t = np.asarray(expression_report["translation_vector"], np.float32)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    triangle_ids = np.asarray(checkpoint["triangle_ids"], np.int64)
    bary = np.asarray(checkpoint["barycentric"], np.float32)
    local_offsets = np.asarray(checkpoint["local_offsets"], np.float32)
    triangles = np.asarray(gnm.triangles)[triangle_ids]
    tri_v = expr_vertices[triangles]
    e1, e2 = tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0]
    tangent = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-8)
    normal = np.cross(e1, e2); normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    bitangent = np.cross(normal, tangent)
    frame = np.stack((tangent, bitangent, normal), axis=-1)
    xyz = np.sum(tri_v * bary[..., None], axis=1) + np.einsum("nij,nj->ni", frame, local_offsets)
    xyz_cam = xyz @ R.T + t
    uv = np.stack((K[0, 0] * xyz_cam[:, 0] / np.maximum(xyz_cam[:, 2], 1e-6) + K[0, 2],
                   K[1, 1] * xyz_cam[:, 1] / np.maximum(xyz_cam[:, 2], 1e-6) + K[1, 2]), axis=-1)
    px = np.rint(uv[:, 0]).astype(np.int32); py = np.rint(uv[:, 1]).astype(np.int32)
    valid = (xyz_cam[:, 2] > 0.05) & (px >= 0) & (px < w) & (py >= 0) & (py < h)

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    # Derive the aperture from official GNM sparse mouth landmarks. Segment
    # tooth and mucosa pixels from the actual expression photograph instead
    # of annotating fixed image-coordinate polygons.
    sparse = gnm_landmarks.load_landmarks(gnm_numpy.GNMLandmarksType.HEAD_SPARSE_68)
    sparse_xyz = np.sum(expr_vertices[sparse.indices] * sparse.weights[..., None], axis=1)
    mouth_xyz = sparse_xyz[48:68] @ R.T + t
    mouth_uv = np.stack((K[0, 0] * mouth_xyz[:, 0] / np.maximum(mouth_xyz[:, 2], 1e-6) + K[0, 2],
                         K[1, 1] * mouth_xyz[:, 1] / np.maximum(mouth_xyz[:, 2], 1e-6) + K[1, 2]), axis=-1)
    aperture = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(aperture, np.rint(mouth_uv).astype(np.int32), 1)
    aperture = cv2.dilate(aperture, np.ones((3, 3), np.uint8))
    inner_aperture = cv2.erode(aperture, np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    tooth_mask = (inner_aperture & (hsv[..., 1] < 65) & (hsv[..., 2] > 165) &
                  (image.min(axis=-1) > 125) & ((image.max(axis=-1) - image.min(axis=-1)) < 70))
    pink_mask = inner_aperture & (((hsv[..., 0] < 16) | (hsv[..., 0] > 172)) &
                                  (hsv[..., 1] > 45) & (hsv[..., 2] > 70))
    groups = {
        "teeth": set(gnm.triangle_indices_for_group("teeth").tolist()),
        "gums": set(gnm.triangle_indices_for_group("gums").tolist()),
        "tongue": set(gnm.triangle_indices_for_group("tongue").tolist()),
    }
    tri_id_set = triangle_ids
    selected = {name: np.isin(tri_id_set, np.fromiter(ids, dtype=np.int32)) for name, ids in groups.items()}
    state = checkpoint["model_state"]
    sh_degree = int(checkpoint.get("sh_degree", 0))
    if sh_degree == 0:
        colors = torch.sigmoid(state["raw_colors"].detach().cpu()).numpy()
    else:
        from metalsplat.sh_color import SH_C0
        colors = (state["raw_sh"][:, 0, :].detach().cpu().numpy() * SH_C0 + 0.5).clip(0, 1)
    opacities = torch.sigmoid(checkpoint["model_state"]["raw_opacities"].detach().cpu()).numpy()
    updated: dict[str, dict[str, object]] = {}
    overlay = image.copy()
    segmentation = np.zeros_like(image)
    segmentation[pink_mask] = (230, 70, 110)
    segmentation[tooth_mask] = (245, 245, 240)
    segmentation_path = args.output.with_suffix(".segmentation.png")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(segmentation).save(segmentation_path)

    for name, mask in (("teeth", tooth_mask), ("gums", pink_mask), ("tongue", pink_mask)):
        coords_yx = np.argwhere(mask)
        tree = cKDTree(coords_yx[:, ::-1].astype(np.float32)) if len(coords_yx) else None
        ids = np.flatnonzero(selected[name] & valid)
        if tree is None or len(ids) == 0:
            updated[name] = {"candidate_gaussians": int(selected[name].sum()), "sampled_gaussians": 0,
                             "segmented_pixels": int(len(coords_yx))}
            continue
        d, nearest = tree.query(np.stack((px[ids], py[ids]), axis=-1), k=1)
        max_sample_distance = 2.0 if name == "teeth" else 3.0
        keep = d <= max_sample_distance
        good_ids = ids[keep]
        sampled_pixels = coords_yx[nearest[keep]][:, ::-1]
        if len(good_ids):
            samples = image[sampled_pixels[:, 1], sampled_pixels[:, 0]].astype(np.float32) / 255.0
            colors[good_ids] = samples
            opacities[good_ids] = 0.97
            color_mean = samples.mean(axis=0).tolist()
            for x, y in zip(px[good_ids], py[good_ids]):
                cv2.circle(overlay, (int(x), int(y)), 2, (255, 60, 20) if name == "teeth" else (20, 70, 255), -1)
        else:
            color_mean = None
        updated[name] = {
            "candidate_gaussians": int(selected[name].sum()),
            "sampled_gaussians": int(len(good_ids)),
            "segmented_pixels": int(len(coords_yx)),
            "maximum_sampling_distance_px": max_sample_distance,
            "mean_sample_rgb": color_mean,
        }

    if sh_degree == 0:
        state["raw_colors"] = torch.logit(torch.as_tensor(np.clip(colors, 1e-4, 1 - 1e-4), dtype=torch.float32))
    else:
        from metalsplat.sh_color import SH_C0
        raw_sh = state["raw_sh"].detach().cpu().clone()
        # The seed is observed from a single calibrated camera. Store its
        # sampled tooth/mucosa color as a view-independent DC value for only
        # the matched interior points; leave all other SH coefficients intact.
        for name in ("teeth", "gums", "tongue"):
            coords_yx = np.argwhere(tooth_mask if name == "teeth" else pink_mask)
            ids = np.flatnonzero(selected[name] & valid)
            if len(coords_yx) and len(ids):
                tree = cKDTree(coords_yx[:, ::-1].astype(np.float32))
                d, nearest = tree.query(np.stack((px[ids], py[ids]), axis=-1), k=1)
                keep = d <= (2.0 if name == "teeth" else 3.0)
                ids = ids[keep]
                raw_sh[ids, 0, :] = (torch.as_tensor(colors[ids], dtype=torch.float32) - 0.5) / SH_C0
                raw_sh[ids, 1:, :] = 0.0
        state["raw_sh"] = raw_sh
    state["raw_opacities"] = torch.logit(torch.as_tensor(np.clip(opacities, 1e-4, 1 - 1e-4), dtype=torch.float32))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    overlay_path = args.output.with_suffix(".projection.png")
    Image.fromarray(overlay).save(overlay_path)
    report = {
        "checkpoint_input": str(args.checkpoint), "checkpoint_output": str(args.output),
        "expression_openxr": expression_report["fitted_expression"],
        "expression_alignment_report": str(args.expression_report),
        "reference": str(args.reference), "camera_reference": args.camera_view,
        "groups": updated, "projection_overlay": str(overlay_path),
        "segmentation_image": str(segmentation_path),
        "color_model": "per-Gaussian RGB" if sh_degree == 0 else f"SH degree {sh_degree}, sampled interior points written to view-independent DC",
        "limits": ["single generated open-vowel view seeds only detected visible inner-mouth samples",
                   "this is not temporal lip-sync validation", "camera and jaw expression require visual review"],
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
