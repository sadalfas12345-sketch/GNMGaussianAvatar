#!/usr/bin/env python3
"""Run official GNM GLR V4 landmarks on the generated reference candidates."""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from gnm.prediction.fitter.visualization import landmarks as landmarks_visualization
from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def main() -> None:
    source_dir = Path("assets/references/expanded")
    output_dir = Path("outputs/references/expanded")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(source_dir.glob("view_*.png"))
    if len(image_paths) != 9:
        raise ValueError(f"Expected nine candidate references, found {len(image_paths)}")

    start = time.perf_counter()
    model = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset.VIT_LARGE,
    )
    detector = iterative_detector.IterativeDetector(model=model)
    model_load_seconds = time.perf_counter() - start
    links = model.decoder.metadata.connectivity
    connectivity = (
        np.asarray([[link.first, link.second] for link in links], dtype=np.int32)
        if links else None
    )

    view_reports = []
    for path in image_paths:
        image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        t0 = time.perf_counter()
        boxes = detector.predict_from_image(image)
        if not boxes:
            view_reports.append({"file": str(path), "detected": False})
            continue
        roi = model.roi_from_box(boxes[0])
        prediction = model.predict_from_image(image, roi=roi)
        elapsed = time.perf_counter() - t0
        coords = np.asarray(prediction.image_coordinates[0], dtype=np.float32)
        if coords.shape != (729, 2):
            raise ValueError(f"GLR returned {coords.shape} for {path}, expected 729x2")
        overlay = landmarks_visualization.image_with_landmarks(
            image=image, coordinates=coords, connectivity=connectivity
        )
        out = output_dir / f"{path.stem}_landmarks.png"
        Image.fromarray(overlay).save(out)
        np.save(output_dir / f"{path.stem}_landmarks.npy", coords)
        bounds = {
            "x_min": float(coords[:, 0].min()), "x_max": float(coords[:, 0].max()),
            "y_min": float(coords[:, 1].min()), "y_max": float(coords[:, 1].max()),
        }
        view_reports.append({
            "file": str(path), "detected": True, "landmark_count": int(coords.shape[0]),
            "detection_and_inference_seconds": elapsed,
            "landmark_bounds_pixels": bounds,
            "overlay": str(out), "coordinates": str(output_dir / f"{path.stem}_landmarks.npy"),
        })

    report = {
        "model": "official GNM GLR V4 LandmarkModelPreset.VIT_LARGE",
        "host": "Apple M5",
        "runtime_device": "LiteRT GPU Metal accelerator registered in runtime logs",
        "model_load_and_detector_init_seconds": model_load_seconds,
        "view_count": len(view_reports),
        "detected_view_count": sum(bool(x.get("detected")) for x in view_reports),
        "peak_process_rss_bytes": peak_rss_bytes(),
        "camera_calibration": "not performed by GLR; 2D landmarks are saved as input to shared-identity camera fitting",
        "views": view_reports,
    }
    (output_dir / "landmark_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
