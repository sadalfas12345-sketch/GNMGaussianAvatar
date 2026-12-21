#!/usr/bin/env python3
"""Low-resolution appearance supervision across neutral and GNM expressions.

Unlike neutral-only appearance fitting, this experiment renders the same
attached Gaussian set on the deformed GNM mesh for each expression target.
It updates appearance (color/SH and opacity) only; GNM identity, topology,
attachments, offsets, scales and expression channels remain fixed.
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
from gnm.shape import gnm_numpy, gnm_pytorch
from gnm.shape.conversion.openxr import openxr_conversion
from gnm_gaussian_avatar import GaussianAttachment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--appearance-lr", type=float, default=0.01)
    parser.add_argument("--expression-focus-weight", type=float, default=4.0,
        help="Extra photometric weight inside fitted expression landmarks")
    parser.add_argument("--expression-manifest", type=Path,
        help="JSON list of named expression targets with reference and fit_report paths")
    parser.add_argument("--output", type=Path, default=Path("outputs/appearance/expression_supervision"))
    parser.add_argument("--save-checkpoint", type=Path, default=Path("checkpoints/gnm_expression_supervised.pt"))
    args = parser.parse_args()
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
    neutral_np = np.asarray(gnm(identity, np.zeros(gnm.expression_dim, np.float32),
        np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float32)
    checkpoint = torch.load(args.checkpoint, map_location="mps", weights_only=False)
    ids = np.asarray(checkpoint["triangle_ids"], np.int32)
    bary = np.asarray(checkpoint["barycentric"], np.float32)
    offsets = np.asarray(checkpoint["local_offsets"], np.float32)
    local_rot = np.asarray(checkpoint["local_rotations"], np.float32)
    scale = np.exp(checkpoint["model_state"]["raw_scales"].detach().cpu().numpy()).astype(np.float32)
    attachment = GaussianAttachment.bind(neutral_np, gnm.triangles, ids, bary,
        local_offsets=offsets, local_rotations=local_rot, scales=scale)
    faces = torch.as_tensor(gnm.triangles, dtype=torch.long, device="mps")
    identity_t = torch.as_tensor(identity[None], dtype=torch.float32, device="mps")
    neutral_t = torch.as_tensor(neutral_np, dtype=torch.float32, device="mps")
    gnm_torch = gnm_pytorch.GNM.from_gnm(gnm).to("mps")
    zero_pose = torch.zeros((1, gnm.num_joints, 3), dtype=torch.float32, device="mps")
    zero_translation = torch.zeros((1, 3), dtype=torch.float32, device="mps")

    camera_report = json.loads(Path("outputs/references/camera_fit/camera_calibration_report.json").read_text())
    records = {r["view"]: r for r in camera_report["views"]}
    image_paths = sorted(Path("assets/references/expanded").glob("view_*.png"))
    holdout = checkpoint.get("holdout", "view_06.png")
    train_names = [p.name for p in image_paths if p.name != holdout]
    # Keep a compact neutral anchor set each step, plus the fitted open-vowel
    # expression. This is a small-scale model diagnostic, not final training.
    neutral_names = [n for n in ("view_00.png", "view_02.png", "view_04.png") if n in train_names]
    if not neutral_names:
        raise RuntimeError("No neutral anchor views found")
    samples: dict[str, tuple[Camera, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def add_sample(name: str, image: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray,
                   vertices_np: np.ndarray, focus_points: np.ndarray | None = None) -> None:
        src_h, src_w = image.shape[:2]
        h = round(src_h * args.width / src_w)
        resized = cv2.resize(image, (args.width, h), interpolation=cv2.INTER_AREA)
        target_np = resized.astype(np.float32) / 255.0
        K2 = K.copy(); K2[0, :] *= args.width / src_w; K2[1, :] *= h / src_h
        cam = Camera(torch.as_tensor(R, dtype=torch.float32, device="mps"),
            torch.as_tensor(t, dtype=torch.float32, device="mps"),
            float(K2[0, 0]), float(K2[1, 1]), float(K2[0, 2]), float(K2[1, 2]), args.width, h)
        corners = np.concatenate((resized[:20, :20].reshape(-1, 3), resized[:20, -20:].reshape(-1, 3),
            resized[-20:, :20].reshape(-1, 3), resized[-20:, -20:].reshape(-1, 3)))
        bg_rgb = np.median(corners, axis=0).round().clip(0, 255).astype(np.uint8)
        lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg_lab = cv2.cvtColor(bg_rgb.reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
        mask = (np.linalg.norm(lab - bg_lab, axis=-1) > 10).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        ctrs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fg = np.zeros_like(mask)
        if ctrs: cv2.drawContours(fg, [max(ctrs, key=cv2.contourArea)], -1, 1, -1)
        focus = np.zeros((src_h, src_w), np.uint8)
        if focus_points is not None and len(focus_points) >= 3:
            hull = cv2.convexHull(np.rint(np.asarray(focus_points, np.float32)).astype(np.int32))
            cv2.fillConvexPoly(focus, hull, 1)
            radius = max(2, round(0.012 * max(src_w, src_h)))
            focus = cv2.dilate(focus, np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8))
        focus = cv2.resize(focus, (args.width, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        means_np, rots_np, _ = attachment.evaluate(vertices_np, gnm.triangles)
        means = torch.as_tensor(means_np, dtype=torch.float32, device="mps")
        rots = torch.as_tensor(rots_np, dtype=torch.float32, device="mps")
        samples[name] = (cam, torch.as_tensor(target_np, dtype=torch.float32, device="mps"),
            torch.as_tensor(bg_rgb / 255.0, dtype=torch.float32, device="mps"),
            torch.as_tensor(fg, dtype=torch.bool, device="mps"), means,
            torch.as_tensor(focus, dtype=torch.bool, device="mps"))

    for name in neutral_names:
        image = np.asarray(Image.open(Path("assets/references/expanded") / name).convert("RGB"))
        record = records[name]
        R, _ = cv2.Rodrigues(np.asarray(record["rotation_vector"], np.float32))
        add_sample(name, image, np.asarray(record["camera_matrix"], np.float32), R,
            np.asarray(record["translation_vector"], np.float32), neutral_np)

    if args.expression_manifest:
        expression_specs = json.loads(args.expression_manifest.read_text())
    else:
        expression_specs = [{"name": "open_vowel",
            "reference": "assets/references/expressions/view_03_open_vowel.png",
            "fit_report": "outputs/references/expressions/open_vowel_fit.json"}]
    if not expression_specs:
        raise ValueError("Expression manifest is empty")
    expression_names, expression_pcas, expression_parameters = [], [], {}
    for spec in expression_specs:
        name = str(spec["name"])
        expr_report = json.loads(Path(spec["fit_report"]).read_text())
        openxr = np.zeros((1, len(xr.expression_names)), np.float32)
        for channel, value in expr_report["fitted_expression"].items():
            openxr[0, xr.expression_names.index(channel)] = float(value)
        expression_pca = np.asarray(converter.openxr_to_pca(openxr), np.float32)
        expression_mesh_np = np.asarray(gnm(identity, expression_pca[0],
            np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float32)
        expression_image = np.asarray(Image.open(Path(spec["reference"])).convert("RGB"))
        R, _ = cv2.Rodrigues(np.asarray(expr_report["rotation_vector"], np.float32))
        add_sample(name, expression_image, np.asarray(expr_report["camera_matrix"], np.float32), R,
            np.asarray(expr_report["translation_vector"], np.float32), expression_mesh_np,
            np.asarray(expr_report.get("fit_region_landmarks_xy", []), np.float32).reshape(-1, 2))
        expression_names.append(name)
        expression_pcas.append(expression_pca)
        expression_parameters[name] = expr_report["fitted_expression"]

    # Exercise official PyTorch GNM expression generation on MPS for every
    # supervised expression. Fitting stays cached outside the appearance loop.
    with torch.no_grad():
        for expression_pca in expression_pcas:
            expression_mesh = gnm_torch(identity_t,
                torch.as_tensor(expression_pca, dtype=torch.float32, device="mps"), zero_pose, zero_translation)[0]
        torch.mps.synchronize()
        del expression_mesh

    sh_degree = int(checkpoint.get("sh_degree", 0))
    model = GaussianModel(torch.as_tensor(neutral_np[gnm.triangles[ids]].mean(1), dtype=torch.float32, device="mps"),
        sh_degree=sh_degree, active_sh_degree=int(checkpoint.get("active_sh_degree", sh_degree))).to("mps")
    model.load_state_dict(checkpoint["model_state"])
    model.means.requires_grad_(False)
    optim_params = [getattr(model, model.color_param_name), model.raw_opacities]
    optimizer = torch.optim.Adam([{"params": [optim_params[0]], "lr": args.appearance_lr},
                                  {"params": [optim_params[1]], "lr": 0.003}])
    # Snapshot inference output before fitting for direct target comparison.
    baseline_metrics = {}
    with torch.no_grad():
        for name, (cam, target, bg, _, means, _) in samples.items():
            model.means.copy_(means)
            pred = render(model, cam, background=bg).clamp(0, 1)
            baseline_metrics[name] = {"psnr_db": float(psnr(pred, target).cpu()),
                                      "ssim": float(ssim(pred, target).cpu())}
            Image.fromarray((pred.cpu().numpy() * 255).astype(np.uint8)).save(args.output / f"{name}_before.png")
    torch.mps.synchronize()

    rng = np.random.default_rng(41)
    loss_log = []
    train_start = time.perf_counter()
    for step in range(args.iterations):
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        # Train each expression every step and one rotating neutral anchor.
        chosen = neutral_names[step % len(neutral_names)]
        for name in (chosen, *expression_names):
            cam, target, bg, _, means, focus = samples[name]
            model.means.copy_(means)
            pred = render(model, cam, background=bg)
            term = gaussian_splatting_loss(pred, target, lambda_dssim=0.2)
            if name in expression_names and bool(focus.any()):
                term = term + float(args.expression_focus_weight) * (pred[focus] - target[focus]).square().mean()
            term = term / (len(expression_names) + 1)
            term.backward()
            loss_value += float(term.detach().cpu())
        optimizer.step()
        if step % 20 == 0 or step == args.iterations - 1:
            torch.mps.synchronize()
            loss_log.append({"step": step + 1, "loss": loss_value})
    torch.mps.synchronize()
    training_seconds = time.perf_counter() - train_start

    metrics = {}
    with torch.no_grad():
        for name, (cam, target, bg, _, means, _) in samples.items():
            model.means.copy_(means)
            pred = render(model, cam, background=bg).clamp(0, 1)
            metrics[name] = {"psnr_db": float(psnr(pred, target).cpu()), "ssim": float(ssim(pred, target).cpu())}
            Image.fromarray((pred.cpu().numpy() * 255).astype(np.uint8)).save(args.output / f"{name}_after.png")
            Image.fromarray((target.cpu().numpy() * 255).astype(np.uint8)).save(args.output / f"{name}_target.png")
    torch.mps.synchronize()
    # Restore canonical means in the serialized state; the checkpoint renderer
    # recomputes them from GNM on load.
    model.means.copy_(torch.as_tensor(samples[neutral_names[0]][4].cpu().numpy(), device="mps"))
    saved = dict(checkpoint)
    saved["model_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    saved["appearance_training"] = {"type": "neutral_plus_fitted_expression_manifest",
        "expressions": expression_parameters, "iterations": args.iterations}
    torch.save(saved, args.save_checkpoint)
    report = {
        "experiment": "neutral anchors plus multiple fitted GNM expressions",
        "backend": "PyTorch MPS / MetalSplat",
        "device": "Apple M5 16 GB",
        "checkpoint_input": str(args.checkpoint), "checkpoint_output": str(args.save_checkpoint),
        "iterations": args.iterations, "width": args.width,
        "expression_focus_weight": args.expression_focus_weight,
        "training_seconds": training_seconds, "total_seconds": time.perf_counter() - total_start,
        "peak_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "fixed": ["GNM identity", "topology", "triangle ids", "barycentric attachments", "local offsets", "scales", "OpenXR expression values"],
        "optimized": ["RGB" if sh_degree == 0 else f"degree-{sh_degree} spherical harmonics", "opacity"],
        "views_before": baseline_metrics, "views_after": metrics,
        "loss_samples": loss_log,
        "visual_evidence": {name: str(args.output / f"{name}_after.png") for name in samples},
        "expression_parameters": expression_parameters,
        "limitations": ["synthetic expression references", "low resolution", "not final appearance validation"],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
