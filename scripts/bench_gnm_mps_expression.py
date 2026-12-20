#!/usr/bin/env python3
"""Compare native full GNM deformation on NumPy and PyTorch MPS."""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gnm.shape import gnm_numpy, gnm_pytorch
from gnm.shape.conversion.openxr import openxr_conversion


def rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; refusing a CPU fallback")
    np_gnm = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD
    )
    torch_gnm = gnm_pytorch.GNM.from_gnm(np_gnm).to("mps")
    # GNM's shared LBS helper creates index/constants with torch.asarray(...)
    # and no device argument. Set the default only in this isolated benchmark
    # process so those values follow the MPS input tensors.
    torch.set_default_device("mps")
    xr = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.OPENXR_HEAD,
    )
    converter = openxr_conversion.OpenXRConversion.from_remote(
        gnm_numpy.GNMMajorVersion.V4, pca_gnm=np_gnm, openxr_gnm=xr
    )
    fit = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = fit["identity"].reshape(-1, np_gnm.identity_dim)[0].astype(np.float32)
    case_ids = {"neutral": [], "smile": ["lip_corner_puller_l", "lip_corner_puller_r"],
                "jaw_open": ["jaw_drop"], "blink": ["eyes_closed_l", "eyes_closed_r"],
                "asymmetric": ["lip_corner_puller_l", "jaw_drop"]}
    channel_index = {name: i for i, name in enumerate(xr.expression_names)}
    expressions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for case, names in case_ids.items():
        controls = np.zeros((1, xr.expression_dim), np.float32)
        for name in names:
            controls[0, channel_index[name]] = 0.7 if name != "jaw_drop" else 0.55
        expressions[case] = (converter.openxr_to_pca(controls)[0].astype(np.float32),
                             np.zeros((np_gnm.num_joints, 3), np.float32))
    yaw = np.zeros((np_gnm.num_joints, 3), np.float32)
    yaw[0, 1] = 0.2
    expressions["head_yaw"] = (np.zeros(np_gnm.expression_dim, np.float32), yaw)

    identity_mps = torch.as_tensor(identity[None], dtype=torch.float32, device="mps")
    state_reports = {}
    all_cpu_ms, all_mps_ms = [], []
    for case, (expression, pose) in expressions.items():
        expression_mps = torch.as_tensor(expression[None], dtype=torch.float32, device="mps")
        pose_mps = torch.as_tensor(pose[None], dtype=torch.float32, device="mps")
        translation_mps = torch.zeros((1, 3), dtype=torch.float32, device="mps")
        with torch.no_grad():
            mps_mesh = torch_gnm(identity_mps, expression_mps, pose_mps, translation_mps)
            torch.mps.synchronize()
        cpu_mesh = np.asarray(
            np_gnm(identity, expression, pose, np.zeros(3, np.float32)),
            dtype=np.float32,
        )
        error = np.abs(mps_mesh[0].cpu().numpy() - cpu_mesh)
        for _ in range(30):
            with torch.no_grad():
                torch_gnm(identity_mps, expression_mps, pose_mps, translation_mps)
            torch.mps.synchronize()
            np_gnm(identity, expression, pose, np.zeros(3, np.float32))
        cpu_times, mps_times = [], []
        for _ in range(100):
            start = time.perf_counter()
            np_gnm(identity, expression, pose, np.zeros(3, np.float32))
            cpu_times.append((time.perf_counter() - start) * 1000)
            start = time.perf_counter()
            with torch.no_grad():
                torch_gnm(identity_mps, expression_mps, pose_mps, translation_mps)
            torch.mps.synchronize()
            mps_times.append((time.perf_counter() - start) * 1000)
        all_cpu_ms.extend(cpu_times)
        all_mps_ms.extend(mps_times)
        state_reports[case] = {
            "max_vertex_error_m": float(error.max()),
            "mean_vertex_error_m": float(error.mean()),
            "numpy_cpu_p50_ms": float(np.median(cpu_times)),
            "numpy_cpu_p95_ms": float(np.percentile(cpu_times, 95)),
            "torch_mps_p50_ms": float(np.median(mps_times)),
            "torch_mps_p95_ms": float(np.percentile(mps_times, 95)),
        }
    report = {
        "host": "Apple M5 16 GB",
        "model": "GNM Head V4",
        "execution": "official GNM PyTorch full identity/expression/pose path on MPS; default tensor device set to MPS for GNM helper constants",
        "identity_dim": np_gnm.identity_dim,
        "expression_dim": np_gnm.expression_dim,
        "states": state_reports,
        "aggregate_p50_ms": {"numpy_cpu": float(np.median(all_cpu_ms)), "torch_mps": float(np.median(all_mps_ms))},
        "peak_process_rss_bytes": rss_bytes(),
        "limitation": "This is a microbenchmark with preloaded parameter tensors; controller, camera projection and rendering are excluded.",
    }
    path = Path("benchmarks/gnm_expression_mps.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
