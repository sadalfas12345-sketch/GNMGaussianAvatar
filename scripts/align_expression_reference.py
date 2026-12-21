#!/usr/bin/env python3
"""Align generated expression photos to the GNM neutral camera with GLR points."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy


def detect(image: np.ndarray, model: object, detector: object) -> np.ndarray:
    boxes = detector.predict_from_image(image)
    if not boxes:
        raise RuntimeError("GLR did not detect a face")
    prediction = model.predict_from_image(image, roi=model.roi_from_box(boxes[0]))
    return np.asarray(prediction.image_coordinates[0], np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=Path("assets/references/expanded/view_03.png"))
    parser.add_argument("--exclude-groups", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    model = landmarks.LandmarkModel.from_remote(version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD, preset=catalog.LandmarkModelPreset.VIT_LARGE)
    detector = iterative_detector.IterativeDetector(model=model)
    expr = np.asarray(Image.open(args.reference).convert("RGB"))
    template = np.asarray(Image.open(args.template).convert("RGB"))
    src_xy = detect(expr, model, detector)
    dst_xy = detect(template, model, detector)
    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    correspondence = np.asarray(model.decoder.metadata.landmark_indices, np.int32)
    groups, group_names = np.asarray(gnm.vertex_groups), list(gnm.vertex_group_names)
    excluded = []
    for name in args.exclude_groups:
        if name not in group_names:
            raise ValueError(f"Unknown GNM region: {name}")
        excluded.append(groups[group_names.index(name), correspondence] > .25)
    stable = ~np.logical_or.reduce(excluded)
    affine, inliers = cv2.estimateAffinePartial2D(src_xy[stable], dst_xy[stable], method=cv2.RANSAC,
        ransacReprojThreshold=5.0, maxIters=4000, confidence=.999, refineIters=25)
    if affine is None or inliers is None or int(inliers.sum()) < 50:
        raise RuntimeError("Could not register expression photo to the neutral camera")
    transformed = cv2.transform(src_xy.reshape(1, -1, 2), affine).reshape(-1, 2)
    err = np.linalg.norm(transformed[stable] - dst_xy[stable], axis=-1)
    border = tuple(np.median(np.concatenate((template[:24, :24].reshape(-1, 3),
        template[:24, -24:].reshape(-1, 3), template[-24:, :24].reshape(-1, 3),
        template[-24:, -24:].reshape(-1, 3))), axis=0).round().astype(int).tolist())
    warped = cv2.warpAffine(expr, affine, (template.shape[1], template.shape[0]),
        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(warped).save(args.output)
    report = {"input": str(args.reference), "template": str(args.template), "output": str(args.output),
        "landmark_model": "official GNM GLR V4 / VIT_LARGE / 729 landmarks",
        "stable_landmark_count": int(stable.sum()), "ransac_inlier_count": int(inliers.sum()),
        "stable_alignment_median_px": float(np.median(err)), "stable_alignment_p95_px": float(np.percentile(err, 95)),
        "affine_source_to_template": affine.tolist(), "excluded_gnm_regions": args.exclude_groups,
        "limitations": ["2D similarity normalization does not guarantee identity or expression correspondence"]}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
