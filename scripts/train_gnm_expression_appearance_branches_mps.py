#!/usr/bin/env python3
"""Train local, expression-conditioned appearance deltas on MPS.

Each branch changes color/opacity only for Gaussians attached to the GNM region
that deforms in its reference. The neutral checkpoint remains the base layer;
runtime blends these deltas using their fitted OpenXR channels.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from metalsplat import Camera, GaussianModel, render
from metalsplat.losses import gaussian_splatting_loss, psnr, ssim
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion
from gnm_gaussian_avatar import GaussianAttachment


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--expression-manifest", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=180)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--learning-rate", type=float, default=0.01)
    ap.add_argument("--focus-weight", type=float, default=4.0)
    ap.add_argument("--output", type=Path, default=Path("outputs/appearance/expression_branches"))
    ap.add_argument("--save-checkpoint", type=Path, default=Path("checkpoints/gnm_expression_branches.pt"))
    args = ap.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; refusing CPU fallback")
    torch.set_default_device("mps")
    args.output.mkdir(parents=True, exist_ok=True)
    args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    total_start = time.perf_counter()

    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    xr = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    converter = openxr_conversion.OpenXRConversion.from_remote(
        gnm_numpy.GNMMajorVersion.V4, pca_gnm=gnm, openxr_gnm=xr)
    fit = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = fit["identity"].reshape(-1, gnm.identity_dim)[0].astype(np.float32)
    neutral = np.asarray(gnm(identity, np.zeros(gnm.expression_dim, np.float32),
        np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float32)
    checkpoint = torch.load(args.checkpoint, map_location="mps", weights_only=False)
    ids = np.asarray(checkpoint["triangle_ids"], np.int32)
    bary = np.asarray(checkpoint["barycentric"], np.float32)
    offsets = np.asarray(checkpoint["local_offsets"], np.float32)
    local_rotations = np.asarray(checkpoint["local_rotations"], np.float32)
    base_scales = np.exp(checkpoint["model_state"]["raw_scales"].detach().cpu().numpy()).astype(np.float32)
    attachment = GaussianAttachment.bind(neutral, gnm.triangles, ids, bary,
        local_offsets=offsets, local_rotations=local_rotations, scales=base_scales)
    faces = torch.as_tensor(gnm.triangles, dtype=torch.long, device="mps")
    identity_t = torch.as_tensor(identity[None], dtype=torch.float32, device="mps")
    zero_pose = torch.zeros((1, gnm.num_joints, 3), dtype=torch.float32, device="mps")
    zero_translation = torch.zeros((1, 3), dtype=torch.float32, device="mps")
    sh_degree = int(checkpoint.get("sh_degree", 0))
    def build_model() -> GaussianModel:
        result = GaussianModel(torch.as_tensor(neutral[gnm.triangles[ids]].mean(1), dtype=torch.float32, device="mps"),
            sh_degree=sh_degree, active_sh_degree=int(checkpoint.get("active_sh_degree", sh_degree))).to("mps")
        result.load_state_dict(checkpoint["model_state"])
        result.means.requires_grad_(False)
        return result

    model = build_model()
    original_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    color_name = model.color_param_name
    groups, group_names = np.asarray(gnm.vertex_groups), list(gnm.vertex_group_names)
    manifest = json.loads(args.expression_manifest.read_text())
    branch_data = {}
    branch_metrics = {}
    for spec in manifest:
        name = str(spec["name"])
        report = json.loads(Path(spec["fit_report"]).read_text())
        region_names = spec.get("appearance_regions", report["fit_regions"])
        tri_groups = []
        for region in region_names:
            if region not in group_names:
                raise ValueError(f"Unknown GNM region {region!r} for branch {name}")
            tri_groups.append(gnm.triangle_indices_for_group(region))
        region_triangles = np.unique(np.concatenate(tri_groups))
        train_mask_np = np.isin(ids, region_triangles)
        if not np.any(train_mask_np):
            raise RuntimeError(f"No Gaussian attachments found in {region_names} for branch {name}")
        train_mask = torch.as_tensor(train_mask_np, dtype=torch.float32, device="mps")
        openxr = np.zeros((1, len(xr.expression_names)), np.float32)
        for channel, value in report["fitted_expression"].items():
            openxr[0, xr.expression_names.index(channel)] = float(value)
        pca = np.asarray(converter.openxr_to_pca(openxr), np.float32)
        mesh = np.asarray(gnm(identity, pca[0], np.zeros((gnm.num_joints, 3), np.float32),
            np.zeros(3, np.float32)), np.float32)
        ref = np.asarray(Image.open(Path(spec["reference"])).convert("RGB"))
        src_h, src_w = ref.shape[:2]
        h = round(src_h * args.width / src_w)
        target_np = cv2.resize(ref, (args.width, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        K = np.asarray(report["camera_matrix"], np.float32).copy()
        K[0, :] *= args.width / src_w; K[1, :] *= h / src_h
        R, _ = cv2.Rodrigues(np.asarray(report["rotation_vector"], np.float32))
        t = np.asarray(report["translation_vector"], np.float32)
        camera = Camera(torch.as_tensor(R, dtype=torch.float32, device="mps"),
            torch.as_tensor(t, dtype=torch.float32, device="mps"), float(K[0, 0]), float(K[1, 1]),
            float(K[0, 2]), float(K[1, 2]), args.width, h)
        corners = np.concatenate((ref[:20, :20].reshape(-1, 3), ref[:20, -20:].reshape(-1, 3),
            ref[-20:, :20].reshape(-1, 3), ref[-20:, -20:].reshape(-1, 3)))
        bg = torch.as_tensor(np.median(corners, axis=0) / 255.0, dtype=torch.float32, device="mps")
        target = torch.as_tensor(target_np, dtype=torch.float32, device="mps")
        means_np, _, _ = attachment.evaluate(mesh, gnm.triangles)
        means = torch.as_tensor(means_np, dtype=torch.float32, device="mps")
        focus = np.zeros((src_h, src_w), np.uint8)
        pts = np.asarray(report.get("fit_region_landmarks_xy", []), np.float32).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillConvexPoly(focus, cv2.convexHull(np.rint(pts).astype(np.int32)), 1)
        focus = cv2.dilate(focus, np.ones((13, 13), np.uint8))
        focus = torch.as_tensor(cv2.resize(focus, (args.width, h), interpolation=cv2.INTER_NEAREST).astype(bool),
                                dtype=torch.bool, device="mps")

        model = build_model()
        model.load_state_dict(original_state)
        model.means.copy_(means)
        color_param = getattr(model, color_name)
        color_param.register_hook(lambda grad, mask=train_mask: grad * mask.reshape((-1,) + (1,) * (grad.ndim - 1)))
        model.raw_opacities.register_hook(lambda grad, mask=train_mask: grad * mask)
        optimizer = torch.optim.Adam([{"params": [color_param], "lr": args.learning_rate},
                                      {"params": [model.raw_opacities], "lr": 0.003}])
        with torch.no_grad():
            before = render(model, camera, background=bg).clamp(0, 1)
            before_stats = {"psnr_db": float(psnr(before, target).cpu()), "ssim": float(ssim(before, target).cpu())}
            Image.fromarray((before.cpu().numpy() * 255).astype(np.uint8)).save(args.output / f"{name}_before.png")
        start = time.perf_counter()
        losses = []
        for step in range(args.iterations):
            optimizer.zero_grad(set_to_none=True)
            prediction = render(model, camera, background=bg)
            loss = gaussian_splatting_loss(prediction, target, lambda_dssim=0.2)
            if bool(focus.any()):
                loss = loss + args.focus_weight * (prediction[focus] - target[focus]).square().mean()
            loss.backward()
            optimizer.step()
            if step % 30 == 0 or step == args.iterations - 1:
                torch.mps.synchronize()
                losses.append({"step": step + 1, "loss": float(loss.detach().cpu())})
        torch.mps.synchronize()
        branch_seconds = time.perf_counter() - start
        with torch.no_grad():
            after = render(model, camera, background=bg).clamp(0, 1)
            after_stats = {"psnr_db": float(psnr(after, target).cpu()), "ssim": float(ssim(after, target).cpu())}
            Image.fromarray((after.cpu().numpy() * 255).astype(np.uint8)).save(args.output / f"{name}_after.png")
            Image.fromarray((target.cpu().numpy() * 255).astype(np.uint8)).save(args.output / f"{name}_target.png")
        delta = {k: (model.state_dict()[k].detach() - original_state[k]).cpu().clone()
                 for k in (color_name, "raw_opacities")}
        delta[color_name][~train_mask_np] = 0
        delta["raw_opacities"][~train_mask_np] = 0
        branch_data[name] = {"channels": report["fitted_expression"],
            "activation_channels": spec.get("activation_channels", list(report["fitted_expression"])),
            "regions": region_names,
            "gaussian_mask": train_mask_np, "deltas": delta}
        branch_metrics[name] = {"regions": region_names, "gaussian_count": int(train_mask_np.sum()),
            "before": before_stats, "after": after_stats, "training_seconds": branch_seconds, "loss_samples": losses}

    output_checkpoint = dict(checkpoint)
    output_checkpoint["model_state"] = {k: v.detach().cpu().clone() for k, v in original_state.items()}
    output_checkpoint["expression_appearance_branches"] = {
        name: {"channels": d["channels"], "activation_channels": d["activation_channels"],
               "regions": d["regions"], "gaussian_mask": d["gaussian_mask"],
               "deltas": d["deltas"]} for name, d in branch_data.items()}
    torch.save(output_checkpoint, args.save_checkpoint)
    torch.mps.synchronize()
    report_out = {"experiment": "local expression-conditioned appearance branches",
        "backend": "PyTorch MPS / MetalSplat", "device": "Apple M5 16 GB",
        "input_checkpoint": str(args.checkpoint), "output_checkpoint": str(args.save_checkpoint),
        "iterations_per_branch": args.iterations, "width": args.width, "focus_weight": args.focus_weight,
        "total_seconds": time.perf_counter() - total_start,
        "peak_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "fixed": ["GNM identity", "topology", "expression channels", "barycentric attachments", "local offsets", "scales"],
        "optimized_per_branch": [color_name, "raw_opacities"], "branches": branch_metrics,
        "visual_evidence": {n: str(args.output / f"{n}_after.png") for n in branch_data},
        "limitations": ["three fitted synthetic expression references", "appearance branch interpolation requires runtime validation"]}
    (args.output / "report.json").write_text(json.dumps(report_out, indent=2) + "\n")
    print(json.dumps(report_out, indent=2))


if __name__ == "__main__":
    main()
