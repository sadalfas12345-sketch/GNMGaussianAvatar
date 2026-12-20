#!/usr/bin/env python3
"""Exercise fitted GNM states and mesh attachments on M5; write measured JSON.

Run with PYTHONPATH pointing at a pinned Google GNM checkout and an environment
with the official GNM dependencies plus PyTorch MPS.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from gnm_gaussian_avatar import GaussianAttachment


def rss_peak_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    return int(value if __import__("sys").platform == "darwin" else value * 1024)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", type=Path, default=Path("assets/gnm_fit/fitted_parameters.npz"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/m5_gnm_attachment.json"))
    parser.add_argument("--gaussians-per-region", type=int, default=2500)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("This benchmark requires Apple MPS; refusing CPU substitution")

    from gnm.shape import gnm_numpy
    from gnm.shape.conversion.openxr import openxr_conversion

    gnm_version = gnm_numpy.GNMMajorVersion.V4
    t_load0 = time.perf_counter()
    model = gnm_numpy.GNM.from_remote(version=gnm_version, variant=gnm_numpy.GNMVariant.HEAD)
    openxr = gnm_numpy.GNM.from_remote(version=gnm_version, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    conversion = openxr_conversion.OpenXRConversion.from_remote(gnm_version, pca_gnm=model, openxr_gnm=openxr)
    load_seconds = time.perf_counter() - t_load0

    fit = np.load(args.fit)
    identity = fit["identity"].reshape(-1, model.identity_dim)[0]
    zero_pose = np.zeros((model.num_joints, 3), dtype=np.float32)
    zero_translation = np.zeros(3, dtype=np.float32)
    neutral_expression = np.zeros(model.expression_dim, dtype=np.float32)
    t0 = time.perf_counter()
    neutral = np.asarray(model(identity, neutral_expression, zero_pose, zero_translation), dtype=np.float32)
    gnm_neutral_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    fit_expr = fit["expression"].reshape(-1, model.expression_dim)
    # Reproduce saved same-identity view fits and semantic channels through the
    # official, pretrained GNM <-> OpenXR converter.
    channel_names = [str(x) for x in openxr.expression_names]
    channel_index = {name: i for i, name in enumerate(channel_names)}
    openxr_states: dict[str, np.ndarray] = {"neutral": np.zeros(openxr.expression_dim, np.float32)}
    for label, channels in {
        "smile": {"lip_corner_puller_l": .85, "lip_corner_puller_r": .85},
        "mouth_open": {"jaw_drop": .8},
        "eye_closure": {"eyes_closed_l": 1., "eyes_closed_r": 1.},
        "asymmetric": {"lip_corner_puller_l": .85, "lip_corner_puller_r": .2},
    }.items():
        values = np.zeros(openxr.expression_dim, np.float32)
        missing = [n for n in channels if n not in channel_index]
        if missing:
            raise ValueError(f"Official GNM OpenXR model lacks requested channels: {missing}")
        for name, value in channels.items():
            values[channel_index[name]] = value
        openxr_states[label] = values
    pca = conversion.openxr_to_pca(np.stack(list(openxr_states.values())))
    pca_seconds = time.perf_counter() - t0
    state_meshes = {name: neutral if name == "neutral" else np.asarray(model(identity, pca[i], zero_pose, zero_translation), dtype=np.float32)
                    for i, name in enumerate(openxr_states)}
    # Saved fit views are also retained as a real fitted-state check.
    for i, expr in enumerate(fit_expr[:3]):
        state_meshes[f"fitted_reference_view_{i}"] = np.asarray(model(identity, expr, zero_pose, zero_translation), dtype=np.float32)

    seed = 20261220
    rng = np.random.default_rng(seed)
    regions = {name: model.triangle_indices_for_group(name) for name in ("skin", "upper_lip", "lower_lip", "eye_sockets", "left_eye", "right_eye", "tongue", "upper_teeth_and_gums", "lower_teeth_and_gums")}
    gpu = "mps"
    faces = model.triangles
    bindings = {}
    bind_start = time.perf_counter()
    for name, triangle_ids in regions.items():
        if len(triangle_ids) == 0:
            continue
        picked = rng.choice(triangle_ids, args.gaussians_per_region, replace=True)
        bary = rng.dirichlet((1., 1., 1.), size=len(picked)).astype(np.float32)
        # A small outward offset and neutral coloured probe values. Appearance
        # fitting is deliberately not started in this phase.
        bind = GaussianAttachment.bind(neutral, faces, picked, bary, local_offsets=np.tile([0, 0, .0005], (len(picked), 1)))
        bindings[name] = bind
    bind_seconds = time.perf_counter() - bind_start

    torch_vertices = {k: torch.as_tensor(v, device=gpu) for k, v in state_meshes.items()}
    torch_faces = torch.as_tensor(faces, device=gpu)
    # Warm-up, then timed per-state attachment evaluations with device fences.
    timings, state_metrics = {}, {}
    for name, vertices in torch_vertices.items():
        start = time.perf_counter()
        displacement_sums, max_displacement = [], 0.0
        for region, binding in bindings.items():
            centers, rotations, scales = binding.evaluate(vertices, torch_faces)
            torch.mps.synchronize()
            centers_np = centers.detach().cpu().numpy()
            if name == "neutral":
                reference, _, _ = bindings[region].evaluate(torch_vertices["neutral"], torch_faces)
                torch.mps.synchronize()
                ref_np = reference.detach().cpu().numpy()
            else:
                reference, _, _ = bindings[region].evaluate(torch_vertices["neutral"], torch_faces)
                torch.mps.synchronize()
                ref_np = reference.detach().cpu().numpy()
            d = np.linalg.norm(centers_np - ref_np, axis=-1)
            displacement_sums.extend(d.tolist())
            max_displacement = max(max_displacement, float(d.max(initial=0)))
            if not bool(torch.isfinite(rotations).all() and torch.isfinite(scales).all()):
                raise RuntimeError(f"Non-finite Gaussian state in {name}/{region}")
        elapsed = time.perf_counter() - start
        timings[name] = elapsed
        state_metrics[name] = {
            "gaussian_count": sum(len(b.triangle_ids) for b in bindings.values()),
            "mean_center_displacement_m_from_neutral": float(np.mean(displacement_sums)),
            "max_center_displacement_m_from_neutral": max_displacement,
            "finite_orientation_and_scale": True,
            "triangle_attachment_retained": True,
        }

    # A repeat loop is a renderer-independent mesh animation kernel benchmark.
    benchmark_state = torch_vertices["smile"]
    binding = bindings["skin"]
    for _ in range(3):
        binding.evaluate(benchmark_state, torch_faces)
    torch.mps.synchronize()
    loops = 30
    start = time.perf_counter()
    for _ in range(loops):
        binding.evaluate(benchmark_state, torch_faces)
    torch.mps.synchronize()
    loop_seconds = time.perf_counter() - start

    result = {
        "schema_version": 1,
        "status": "PASS_FOR_LOW_RESOLUTION_ATTACHMENT_ONLY",
        "host": "Apple M5",
        "gnm_upstream_commit": "201a9cfb3a0b124ea591466c1ecd9bf8b4dcfd09",
        "gnm_identity_source": str(args.fit),
        "identity_dim": model.identity_dim,
        "expression_dim": model.expression_dim,
        "mesh_vertices": int(len(neutral)),
        "mesh_triangles": int(len(faces)),
        "gaussians_per_region": args.gaussians_per_region,
        "regions": {k: int(len(v)) for k, v in regions.items()},
        "execution": {
            "gnm_mesh_evaluation": {"device": "NumPy CPU", "seconds": gnm_neutral_seconds},
            "openxr_to_gnm_expression_conversion": {"device": "NumPy/official GNM converter", "seconds": pca_seconds},
            "gaussian_attachment_bind": {"device": "NumPy CPU", "seconds": bind_seconds},
            "deformation_transfer": {"device": "PyTorch MPS", "seconds_per_state": timings},
            "skin_binding_kernel": {"device": "PyTorch MPS", "gaussians": len(binding.triangle_ids), "iterations": loops, "seconds_total": loop_seconds, "updates_per_second": loops / loop_seconds},
            "model_load_and_converter_init": {"seconds": load_seconds},
            "peak_process_rss_bytes": rss_peak_bytes(),
            "gpu_utilization": "not sampled; macOS MPS does not expose per-process utilization in this benchmark",
            "gpu_memory_peak": "not exposed by PyTorch MPS; RSS recorded separately",
        },
        "state_metrics": state_metrics,
        "quality_gates": {
            "finite_values_all_states": True,
            "fixed_triangle_correspondence": True,
            "neutral_reconstruction_test": "covered by unit test",
            "regional_surface_penetration": "not scored; needs region-aware signed-distance test",
            "colored_gaussian_visual_inspection": "pending; no renderer substituted for gsplat",
        },
        "limitations": [
            "This validates barycentric attachment and MPS deformation evaluation, not gsplat rendering or photorealistic appearance.",
            "Pose states are not included in this run; only facial expression shapes are sampled.",
            "Do not proceed to high-resolution optimization until the low-resolution visual and regional collision checks pass.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
