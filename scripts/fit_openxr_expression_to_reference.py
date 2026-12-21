#!/usr/bin/env python3
"""Fit OpenXR channels to a fixed-camera expression reference using GLR points."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion


def project(points: np.ndarray, K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    xyz = points @ cv2.Rodrigues(rvec)[0].T + tvec.reshape(1, 3)
    return np.stack((K[0, 0] * xyz[:, 0] / xyz[:, 2] + K[0, 2],
                     K[1, 1] * xyz[:, 1] / xyz[:, 2] + K[1, 2]), axis=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, default=Path("assets/references/expressions/view_03_open_vowel.png"))
    ap.add_argument("--camera-view", default="view_03.png")
    ap.add_argument("--output", type=Path, default=Path("outputs/references/expressions/open_vowel_fit.json"))
    ap.add_argument("--channels", nargs="+", default=["jaw_drop", "lower_lip_depressor_l", "lower_lip_depressor_r",
        "upper_lip_raiser_l", "upper_lip_raiser_r", "lip_stretcher_l", "lip_stretcher_r"])
    ap.add_argument("--regions", nargs="+", default=["upper_lip_region", "lower_lip_region", "chin_region"])
    ap.add_argument("--initial-values", nargs="+", type=float,
        help="Initial value for each channel; defaults to 0.5 for jaw_drop and 0.0 otherwise")
    args = ap.parse_args()
    t0 = time.perf_counter()
    image = np.asarray(Image.open(args.reference).convert("RGB"), np.uint8)
    height, width = image.shape[:2]
    glr = landmarks.LandmarkModel.from_remote(version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD, preset=catalog.LandmarkModelPreset.VIT_LARGE)
    from gnm.prediction.predictors.detectors import iterative_detector
    detector = iterative_detector.IterativeDetector(model=glr)
    boxes = detector.predict_from_image(image)
    if not boxes:
        raise RuntimeError("GLR did not detect the expression reference")
    prediction = glr.predict_from_image(image, roi=glr.roi_from_box(boxes[0]))
    target = np.asarray(prediction.image_coordinates[0], np.float64)
    correspondence = np.asarray(glr.decoder.metadata.landmark_indices, np.int32)

    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    xr = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    converter = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4, pca_gnm=gnm, openxr_gnm=xr)
    identity_data = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = identity_data["identity"].reshape(-1, gnm.identity_dim)[0].astype(np.float32)
    neutral = np.asarray(gnm(identity, np.zeros(gnm.expression_dim, np.float32),
        np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float64)

    groups = np.asarray(gnm.vertex_groups)
    group_names = list(gnm.vertex_group_names)
    region_names = args.regions
    missing_regions = [name for name in region_names if name not in group_names]
    if missing_regions:
        raise ValueError(f"GNM model is missing requested vertex groups: {missing_regions}")
    region_masks = {name: groups[group_names.index(name), correspondence] > .25 for name in region_names}
    mouth_mask = np.logical_or.reduce(list(region_masks.values()))
    stable_mask = ~mouth_mask
    object_points = neutral[correspondence]

    scale_x = width / Image.open(Path("assets/references/expanded") / args.camera_view).width
    scale_y = height / Image.open(Path("assets/references/expanded") / args.camera_view).height
    camera_report = json.loads(Path("outputs/references/camera_fit/camera_calibration_report.json").read_text())
    base_camera = next(row for row in camera_report["views"] if row["view"] == args.camera_view)
    K = np.asarray(base_camera["camera_matrix"], np.float64).copy()
    K[0, :] *= scale_x; K[1, :] *= scale_y
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(object_points[stable_mask], target[stable_mask], K, None,
        iterationsCount=1500, reprojectionError=6.0, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers) < 20:
        raise RuntimeError("Could not recover fixed camera from stable GLR landmarks")
    cv2.solvePnPRefineLM(object_points[stable_mask][inliers[:, 0]], target[stable_mask][inliers[:, 0]], K, None, rvec, tvec)

    fit_channels = args.channels
    channel_index = {name: i for i, name in enumerate(xr.expression_names)}
    missing_channels = [name for name in fit_channels if name not in channel_index]
    if missing_channels:
        raise ValueError(f"OpenXR model is missing requested channels: {missing_channels}")
    if args.initial_values is not None and len(args.initial_values) != len(fit_channels):
        raise ValueError("--initial-values must have one value per --channels item")
    # A positive probe value is required because scipy's relative diff_step
    # otherwise collapses to ~1e-10 for channels initialized exactly at zero.
    initial = (np.asarray(args.initial_values, np.float64) if args.initial_values is not None else
               np.asarray([.5 if name == "jaw_drop" else .05 for name in fit_channels], np.float64))
    def predicted(values: np.ndarray) -> np.ndarray:
        channels = np.zeros((1, len(channel_index)), np.float32)
        for name, value in zip(fit_channels, values):
            channels[0, channel_index[name]] = value
        pca = np.asarray(converter.openxr_to_pca(channels), np.float32)[0]
        vertices = np.asarray(gnm(identity, pca, np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float64)
        return project(vertices[correspondence], K, rvec, tvec)
    target_mouth = target[mouth_mask]
    def residual(values: np.ndarray) -> np.ndarray:
        return ((predicted(values)[mouth_mask] - target_mouth) / 3.0).reshape(-1)
    before = predicted(initial)
    fit_result = least_squares(residual, initial, bounds=(np.zeros_like(initial), np.ones_like(initial)),
        max_nfev=120, diff_step=1e-3, xtol=1e-4, ftol=1e-4, gtol=1e-4)
    after = predicted(fit_result.x)
    def stats(a: np.ndarray) -> dict[str, float]:
        e = np.linalg.norm(a[mouth_mask] - target_mouth, axis=-1)
        return {"median_px": float(np.median(e)), "p95_px": float(np.percentile(e, 95)), "rmse_px": float(np.sqrt(np.mean(e**2)))}

    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for xy in target[mouth_mask]:
        draw.ellipse((xy[0]-2, xy[1]-2, xy[0]+2, xy[1]+2), fill=(30, 90, 255))
    for xy in after[mouth_mask]:
        draw.ellipse((xy[0]-1.5, xy[1]-1.5, xy[0]+1.5, xy[1]+1.5), fill=(255, 40, 40))
    overlay = args.output.with_suffix(".png")
    overlay.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(overlay)
    report = {
        "reference": str(args.reference), "camera_reference": args.camera_view,
        "landmark_detector": "official GNM GLR V4 / VIT_LARGE / 729 landmarks",
        "stable_camera_landmarks": int(stable_mask.sum()), "stable_camera_inliers": int(len(inliers)),
        "fit_landmarks": int(mouth_mask.sum()), "camera_matrix": K.tolist(),
        "rotation_vector": rvec.reshape(-1).tolist(), "translation_vector": tvec.reshape(-1).tolist(),
        "initial_expression": dict(zip(fit_channels, initial.tolist())),
        "fitted_expression": dict(zip(fit_channels, fit_result.x.tolist())),
        "fit_regions": region_names,
        "fit_region_landmarks_xy": target[mouth_mask].tolist(),
        "reference_image_size": [int(width), int(height)],
        "region_alignment_before": stats(before), "region_alignment_after": stats(after),
        "optimizer_success": bool(fit_result.success), "optimizer_evaluations": int(fit_result.nfev),
        "overlay": str(overlay), "runtime_seconds": time.perf_counter() - t0,
        "limits": ["expression fitting uses one generated expression reference",
                   "alignment is limited to GLR points selected by fit_regions"]
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
