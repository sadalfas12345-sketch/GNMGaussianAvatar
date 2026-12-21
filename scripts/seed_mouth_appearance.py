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
from gnm.shape import gnm_numpy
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
    # Material ROIs are annotated against this single expression photograph;
    # the color values themselves are sampled from the pixels, not painted.
    def polygon_mask(points: list[tuple[int, int]]) -> np.ndarray:
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.asarray(points, np.int32)], 1)
        return mask.astype(bool)

    tooth_mask = polygon_mask([(187, 290), (228, 290), (233, 295), (229, 300),
                               (187, 300), (183, 295)])
    tooth_mask |= polygon_mask([(181, 309), (235, 309), (233, 318), (226, 321),
                                (187, 321), (181, 317)])
    tooth_mask &= (hsv[..., 1] < 80) & (hsv[..., 2] > 130)
    gum_mask = polygon_mask([(184, 297), (232, 297), (233, 303), (184, 303)])
    gum_mask &= (hsv[..., 0] < 18) & (hsv[..., 1] > 35) & (hsv[..., 2] > 75)
    tongue_mask = polygon_mask([(176, 299), (240, 299), (238, 309), (230, 313),
                                (183, 313), (176, 309)])
    tongue_mask &= (hsv[..., 0] < 18) & (hsv[..., 1] > 35) & (hsv[..., 2] > 75)
    groups = {
        "teeth": set(gnm.triangle_indices_for_group("teeth").tolist()),
        "gums": set(gnm.triangle_indices_for_group("gums").tolist()),
        "tongue": set(gnm.triangle_indices_for_group("tongue").tolist()),
    }
    tri_id_set = triangle_ids
    selected = {name: np.isin(tri_id_set, np.fromiter(ids, dtype=np.int32)) for name, ids in groups.items()}
    colors = torch.sigmoid(checkpoint["model_state"]["raw_colors"].detach().cpu()).numpy()
    opacities = torch.sigmoid(checkpoint["model_state"]["raw_opacities"].detach().cpu()).numpy()
    updated: dict[str, dict[str, object]] = {}
    overlay = image.copy()
    fallback_mucosa = image[tongue_mask].astype(np.float32).mean(axis=0) / 255.0

    for name, mask in (("teeth", tooth_mask), ("gums", gum_mask), ("tongue", tongue_mask)):
        coords_yx = np.argwhere(mask)
        tree = cKDTree(coords_yx[:, ::-1].astype(np.float32)) if len(coords_yx) else None
        source_mean = (image[coords_yx[:, 0], coords_yx[:, 1]].astype(np.float32).mean(axis=0) / 255.0
                       if len(coords_yx) else fallback_mucosa)
        if name == "gums":
            source_mean = fallback_mucosa
        colors[selected[name]] = source_mean
        opacities[selected[name]] = 0.97
        ids = np.flatnonzero(selected[name] & valid)
        if tree is None or len(ids) == 0:
            updated[name] = {"candidate_gaussians": int(selected[name].sum()), "sampled_gaussians": 0,
                             "fallback_sample_rgb": source_mean.tolist()}
            continue
        d, nearest = tree.query(np.stack((px[ids], py[ids]), axis=-1), k=1)
        keep = d <= 8.0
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
            "fallback_sample_rgb": source_mean.tolist(),
            "mean_sample_rgb": color_mean,
        }

    state = checkpoint["model_state"]
    state["raw_colors"] = torch.logit(torch.as_tensor(np.clip(colors, 1e-4, 1 - 1e-4), dtype=torch.float32))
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
        "limits": ["single generated open-vowel view seeds only visible inner-mouth samples",
                   "this is not temporal lip-sync validation", "camera and jaw expression require visual review"],
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
