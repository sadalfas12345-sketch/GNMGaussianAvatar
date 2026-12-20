#!/usr/bin/env python3
"""Calibrate candidate image cameras against the shared fitted GNM identity."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from gnm.shape import gnm_numpy
from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks


def main() -> None:
    cv2.setRNGSeed(0)
    gnm = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD
    )
    fit = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = fit["identity"].reshape(-1, gnm.identity_dim)[0]
    neutral = np.asarray(
        gnm(identity, np.zeros(gnm.expression_dim, np.float32),
            np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)),
        dtype=np.float64,
    )
    glr = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset.VIT_LARGE,
    )
    correspondence_ids = np.asarray(glr.decoder.metadata.landmark_indices, np.int32)
    object_points = neutral[correspondence_ids]
    source_dir = Path("assets/references/expanded")
    landmarks_dir = Path("outputs/references/expanded")
    output_dir = Path("outputs/references/camera_fit")
    output_dir.mkdir(parents=True, exist_ok=True)
    views = []
    for image_path in sorted(source_dir.glob("view_*.png")):
        uv_path = landmarks_dir / f"{image_path.stem}_landmarks.npy"
        if not uv_path.exists():
            raise FileNotFoundError(uv_path)
        uv = np.load(uv_path).astype(np.float64)
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        cx, cy = width / 2.0, height / 2.0
        views.append((image_path, image, uv, width, height, cx, cy))

    # Pick one shared focal length scale for the generated fixed-camera sheet.
    # Per-view extrinsics remain independent because each panel has a different yaw.
    candidates = np.linspace(0.70, 2.50, 19)
    candidate_scores = []
    for ratio in candidates:
        errors_all = []
        for _, _, uv, width, height, cx, cy in views:
            focal = width * ratio
            K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], np.float64)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points, uv, K, None, iterationsCount=1200,
                reprojectionError=8.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None or len(inliers) < 6:
                continue
            idx = inliers[:, 0]
            cv2.solvePnPRefineLM(object_points[idx], uv[idx], K, None, rvec, tvec)
            projected = cv2.projectPoints(object_points, rvec, tvec, K, None)[0].reshape(-1, 2)
            errors_all.extend(np.linalg.norm(projected - uv, axis=1).tolist())
        candidate_scores.append({
            "focal_ratio": float(ratio),
            "all_point_median_error_px": float(np.median(errors_all)) if errors_all else None,
            "all_point_p95_error_px": float(np.percentile(errors_all, 95)) if errors_all else None,
            "inlier_points": len(errors_all),
        })
    best = min((x for x in candidate_scores if x["all_point_median_error_px"] is not None), key=lambda x: x["all_point_median_error_px"])
    focal_ratio = best["focal_ratio"]

    group_names = list(gnm.vertex_group_names)
    groups = np.asarray(gnm.vertex_groups)
    requested_regions = ["upper_lip_region", "lower_lip_region", "left_orbital_region", "right_orbital_region", "nose_region", "chin_region"]
    region_masks = {
        name: groups[group_names.index(name), correspondence_ids] > 0.25
        for name in requested_regions if name in group_names
    }
    reports = []
    for image_path, image, uv, width, height, cx, cy in views:
        focal = width * focal_ratio
        K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], np.float64)
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points, uv, K, None, iterationsCount=2000,
            reprojectionError=8.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None:
            raise RuntimeError(f"PnP failed for {image_path}")
        inlier_ids = inliers[:, 0]
        cv2.solvePnPRefineLM(object_points[inlier_ids], uv[inlier_ids], K, None, rvec, tvec)
        projected = cv2.projectPoints(object_points, rvec, tvec, K, None)[0].reshape(-1, 2)
        errors = np.linalg.norm(projected - uv, axis=1)
        regional = {}
        for name, mask in region_masks.items():
            ids = np.flatnonzero(mask & np.isin(np.arange(len(mask)), inlier_ids))
            if len(ids):
                regional[name] = {"inlier_count": int(len(ids)), "median_px": float(np.median(errors[ids])), "p95_px": float(np.percentile(errors[ids], 95))}
            else:
                regional[name] = {"inlier_count": 0, "median_px": None, "p95_px": None}
        img = image.copy()
        draw = ImageDraw.Draw(img)
        for index in inlier_ids[::3]:
            x, y = projected[index]
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 40, 40))
        overlay_path = output_dir / f"{image_path.stem}_gnm_projection.png"
        img.save(overlay_path)
        reports.append({
            "view": image_path.name,
            "camera_matrix": K.tolist(),
            "rotation_vector": rvec.reshape(-1).tolist(),
            "translation_vector": tvec.reshape(-1).tolist(),
            "inliers": int(len(inlier_ids)),
            "inlier_fraction": float(len(inlier_ids) / len(uv)),
            "inlier_median_reprojection_error_px": float(np.median(errors[inlier_ids])),
            "inlier_rmse_px": float(np.sqrt(np.mean(errors[inlier_ids] ** 2))),
            "inlier_p95_reprojection_error_px": float(np.percentile(errors[inlier_ids], 95)),
            "all_points_median_reprojection_error_px": float(np.median(errors)),
            "regions": regional,
            "overlay": str(overlay_path),
        })
    report = {
        "method": "Official GLR 729-point-to-GNM vertex correspondence; shared neutral identity; OpenCV PnP-RANSAC camera extrinsics",
        "host": "Apple M5",
        "shared_identity_source": "assets/gnm_fit/fitted_parameters.npz",
        "shared_focal_ratio_to_image_width": focal_ratio,
        "candidate_focal_grid": candidate_scores,
        "reprojection_inlier_threshold_px": 8.0,
        "predeclared_gate": {"inlier_fraction_min": 0.60, "median_inlier_px_max": 4.0, "p95_inlier_px_max": 8.0},
        "pass_count": sum(v["inlier_fraction"] >= 0.60 and v["inlier_median_reprojection_error_px"] <= 4.0 and v["inlier_p95_reprojection_error_px"] <= 8.0 for v in reports),
        "view_count": len(reports),
        "views": reports,
    }
    (output_dir / "camera_calibration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
