#!/usr/bin/env python3
"""Drive the personalized GNM head from Wav2ARKit-derived native curves."""
from __future__ import annotations

import json
import resource
import subprocess
import time
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from metalsplat import Camera, GaussianModel, render
from gnm.shape import gnm_landmarks, gnm_numpy, gnm_pytorch
from gnm.shape.conversion.openxr import openxr_conversion
from gnm_gaussian_avatar import GaussianAttachment
from gnm_gaussian_avatar.appearance import apply_expression_appearance_branches
from gnm_gaussian_avatar.audio import OPENXR_68


def matrix_to_quaternion(m: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to normalized wxyz quaternions."""
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    qabs = torch.sqrt(torch.clamp(torch.stack((
        1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
        1 - m00 + m11 - m22, 1 - m00 - m11 + m22,
    ), dim=-1), min=0.0))
    candidates = torch.stack((
        torch.stack((qabs[:, 0] ** 2, m21 - m12, m02 - m20, m10 - m01), dim=-1),
        torch.stack((m21 - m12, qabs[:, 1] ** 2, m10 + m01, m02 + m20), dim=-1),
        torch.stack((m02 - m20, m10 + m01, qabs[:, 2] ** 2, m21 + m12), dim=-1),
        torch.stack((m10 - m01, m20 + m02, m21 + m12, qabs[:, 3] ** 2), dim=-1),
    ), dim=1)
    candidates = candidates / (2.0 * qabs.clamp_min(1e-8)[:, :, None])
    idx = torch.argmax(qabs, dim=-1)
    quat = candidates[torch.arange(len(m), device=m.device), idx]
    return torch.nn.functional.normalize(quat, dim=-1)


def rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, default=Path("outputs/audio_demo/speech_16k.wav"))
    parser.add_argument("--curves", type=Path, default=Path("outputs/audio_demo/audio_curves.npz"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/audio_demo/audio_driven_speech.mp4"))
    parser.add_argument("--yaw-amplitude", type=float, default=0.12)
    parser.add_argument("--camera-view", default="view_03.png")
    parser.add_argument("--jaw-gain", type=float, default=1.0)
    parser.add_argument("--lip-gain", type=float, default=1.0)
    parser.add_argument("--occlusion-resolution", type=int, default=256,
                        help="Resolution of the auxiliary outer-surface depth pass; final output remains 512x512")
    parser.add_argument("--mouth-visibility", choices=("depth", "aperture"), default="depth",
                        help="Use the lip aperture alone for an ablation, or also test outer-surface depth")
    parser.add_argument("--interior-opacity-floor", type=float, default=0.0,
                        help="Optional minimum opacity for GNM teeth, gums and tongue while inside the lip aperture")
    parser.add_argument("--benchmark-seconds", type=float, default=0.0,
                        help="Repeat the cached motion curve to this duration for sustained render-loop measurement")
    args = parser.parse_args()
    if args.occlusion_resolution < 64 or args.occlusion_resolution > 512:
        raise ValueError("occlusion-resolution must be between 64 and 512")
    if not 0.0 <= args.interior_opacity_floor <= 1.0:
        raise ValueError("interior-opacity-floor must be between 0 and 1")
    if args.benchmark_seconds < 0:
        raise ValueError("benchmark-seconds must be nonnegative")
    audio_path, curve_path, output_path = args.audio, args.curves, args.output
    temp_path = output_path.with_name("audio_driven_speech_no_audio.mp4")
    curves = np.load(curve_path)
    openxr_curves = curves["openxr"].astype(np.float32)
    if args.jaw_gain <= 0 or args.lip_gain <= 0:
        raise ValueError("jaw-gain and lip-gain must be positive")
    openxr_names = tuple(OPENXR_68)
    jaw_channels = ("jaw_drop",)
    lip_channels = (
        "lower_lip_depressor_l", "lower_lip_depressor_r",
        "upper_lip_raiser_l", "upper_lip_raiser_r",
        "lip_stretcher_l", "lip_stretcher_r", "lip_funneler_lb",
        "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt",
        "lip_pucker_l", "lip_pucker_r", "lip_suck_lb", "lip_suck_lt",
        "lip_suck_rb", "lip_suck_rt",
    )
    for channel in jaw_channels:
        openxr_curves[:, openxr_names.index(channel)] = np.clip(
            openxr_curves[:, openxr_names.index(channel)] * args.jaw_gain, 0.0, 1.0)
    for channel in lip_channels:
        openxr_curves[:, openxr_names.index(channel)] = np.clip(
            openxr_curves[:, openxr_names.index(channel)] * args.lip_gain, 0.0, 1.0)
    gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    xr = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    if tuple(xr.expression_names) != OPENXR_68:
        raise RuntimeError("Audio mapper OpenXR order does not match the pinned GNM model")
    converter = openxr_conversion.OpenXRConversion.from_remote(
        gnm_numpy.GNMMajorVersion.V4, pca_gnm=gnm, openxr_gnm=xr
    )
    convert_start = time.perf_counter()
    pca_curves = np.asarray(converter.openxr_to_pca(openxr_curves), dtype=np.float32)
    conversion_seconds = time.perf_counter() - convert_start
    source_curve_frames = len(pca_curves)
    if args.benchmark_seconds > 0:
        target_frames = int(np.ceil(args.benchmark_seconds * 30.0))
        repeat_indices = np.arange(target_frames) % source_curve_frames
        pca_curves = pca_curves[repeat_indices]
        openxr_curves = openxr_curves[repeat_indices]

    identity_data = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = identity_data["identity"].reshape(-1, gnm.identity_dim)[0].astype(np.float32)
    gnm_torch = gnm_pytorch.GNM.from_gnm(gnm).to("mps")
    torch.set_default_device("mps")
    identity_t = torch.as_tensor(identity[None], dtype=torch.float32, device="mps")
    zero_pose = torch.zeros((1, gnm.num_joints, 3), dtype=torch.float32, device="mps")
    translation = torch.zeros((1, 3), dtype=torch.float32, device="mps")
    faces = torch.as_tensor(gnm.triangles, dtype=torch.long, device="mps")
    binding = np.load("outputs/metal_head/gnm_attachment.npz")
    zero_expr = np.zeros(gnm.expression_dim, np.float32)
    neutral = np.asarray(gnm(identity, zero_expr, np.zeros((gnm.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float32)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="mps", weights_only=False)
        triangle_ids = np.asarray(checkpoint["triangle_ids"], np.int32)
        barycentric = np.asarray(checkpoint["barycentric"], np.float32)
        local_offsets = np.asarray(checkpoint["local_offsets"], np.float32)
        learned_scales = np.exp(checkpoint["model_state"]["raw_scales"].detach().cpu().numpy()).astype(np.float32)
        local_rotations = np.asarray(checkpoint.get("local_rotations"), np.float32)
        if local_rotations.shape != (len(triangle_ids), 3, 3):
            bind_tri = neutral[gnm.triangles[triangle_ids]]
            tangent = bind_tri[:, 1] - bind_tri[:, 0]
            tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-8)
            normal = np.cross(bind_tri[:, 1] - bind_tri[:, 0], bind_tri[:, 2] - bind_tri[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
            bitangent = np.cross(normal, tangent)
            local_rotations = np.transpose(np.stack((tangent, bitangent, normal), axis=-1), (0, 2, 1))
        attachment = GaussianAttachment.bind(
            neutral, gnm.triangles, triangle_ids, barycentric,
            local_offsets=local_offsets, local_rotations=local_rotations, scales=learned_scales,
        )
    else:
        checkpoint = None
        attachment = GaussianAttachment.bind(
            neutral, gnm.triangles, binding["triangle_ids"], binding["barycentric"], scales=binding["scales"]
        )
    neutral_t = torch.as_tensor(neutral, dtype=torch.float32, device="mps")
    means, _, scales = attachment.evaluate(neutral_t, faces)
    if checkpoint is None:
        colors = torch.as_tensor(binding["colors"], dtype=torch.float32, device="mps")
    else:
        # A trained appearance checkpoint may add shell Gaussians beyond the
        # base mesh attachment. Use a correctly sized initializer, then load
        # the checkpoint's complete learned color/opacity state below.
        colors = torch.full((len(means), 3), 0.5, dtype=torch.float32, device="mps")
    opacities = torch.full((len(means),), 0.95, dtype=torch.float32, device="mps")
    quats = torch.zeros((len(means), 4), dtype=torch.float32, device="mps")
    quats[:, 0] = 1.0
    sh_degree = int(checkpoint.get("sh_degree", 0)) if checkpoint is not None else 0
    active_sh_degree = int(checkpoint.get("active_sh_degree", sh_degree)) if checkpoint is not None else 0
    model = GaussianModel(means, scales=scales, quats=quats, opacities=opacities, colors=colors,
                          sh_degree=sh_degree, active_sh_degree=active_sh_degree).to("mps")
    interior_gaussians = np.zeros(len(means), dtype=bool)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        appearance_branches = checkpoint.get("expression_appearance_branches", {})
        branch_base_color = getattr(model, model.color_param_name).detach().clone()
        branch_base_opacity = model.raw_opacities.detach().clone()
        interior_triangles = np.unique(np.concatenate([
            gnm.triangle_indices_for_group(name)
            for name in ("teeth", "gums", "tongue")
        ]))
        interior_gaussians = np.isin(triangle_ids, interior_triangles)
        with torch.no_grad():
            model.means.copy_(means)
            model.raw_scales.copy_(scales.clamp_min(1e-8).log())
            model.raw_quats.copy_(matrix_to_quaternion(torch.as_tensor(
                np.broadcast_to(np.eye(3, dtype=np.float32), (len(means), 3, 3)).copy(), device="mps")))
    if checkpoint is not None:
        calibration = json.loads(Path("outputs/references/camera_fit/camera_calibration_report.json").read_text())
        record = next(r for r in calibration["views"] if r["view"] == args.camera_view)
        ref = Image.open(Path("assets/references/expanded") / args.camera_view).convert("RGB")
        src_w, src_h = ref.size
        uniform_scale = min(512.0 / src_w, 512.0 / src_h)
        pad_x, pad_y = (512.0 - src_w * uniform_scale) * .5, (512.0 - src_h * uniform_scale) * .5
        K = np.asarray(record["camera_matrix"], np.float32)
        R, _ = cv2.Rodrigues(np.asarray(record["rotation_vector"], np.float32))
        t = np.asarray(record["translation_vector"], np.float32)
        camera = Camera(torch.as_tensor(R, dtype=torch.float32, device="mps"),
                        torch.as_tensor(t, dtype=torch.float32, device="mps"),
                        float(K[0, 0] * uniform_scale), float(K[1, 1] * uniform_scale),
                        float(K[0, 2] * uniform_scale + pad_x), float(K[1, 2] * uniform_scale + pad_y), 512, 512)
        src = np.asarray(ref)
        corners = np.concatenate((src[:20, :20].reshape(-1, 3), src[:20, -20:].reshape(-1, 3),
                                  src[-20:, :20].reshape(-1, 3), src[-20:, -20:].reshape(-1, 3)))
        background = torch.as_tensor(np.median(corners, axis=0) / 255.0, dtype=torch.float32, device="mps")
    else:
        center = (neutral.min(0) + neutral.max(0)) * 0.5
        distance = float(np.max(neutral.max(0) - neutral.min(0)) * 1.8)
        eye = torch.as_tensor(center + distance * np.array([0., 0., 1.]), dtype=torch.float32, device="mps")
        target = torch.as_tensor(center, dtype=torch.float32, device="mps")
        camera = Camera.look_at(eye, target, torch.tensor([0., 1., 0.], dtype=torch.float32, device="mps"),
                                512 * 1.85, 512 * 1.85, 256., 256., 512, 512)
        background = torch.tensor([0.08, 0.08, 0.09], dtype=torch.float32, device="mps")

    occ_scale = args.occlusion_resolution / 512.0
    occlusion_camera = Camera(camera.R_wc, camera.t_wc, camera.fx * occ_scale,
                              camera.fy * occ_scale, camera.cx * occ_scale,
                              camera.cy * occ_scale, args.occlusion_resolution,
                              args.occlusion_resolution)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (512, 512))
    if not writer.isOpened():
        raise RuntimeError("Could not open diagnostic video writer")
    frame_ms = []
    outer_depth_ms = []
    deformation_ms = []
    aperture_cpu_ms = []
    final_render_ms = []
    frame_copy_write_ms = []
    interior_visible_fraction = []
    interior_after_filter_fraction = []
    appearance_branch_weights = []
    sparse_landmarks = gnm_landmarks.load_landmarks(gnm_numpy.GNMLandmarksType.HEAD_SPARSE_68)
    camera_R_np = camera.R_wc.detach().cpu().numpy()
    camera_t_np = camera.t_wc.detach().cpu().numpy()
    camera_params = (float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy))
    max_expression_frame = 0
    frame_start = time.perf_counter()
    for i, expression in enumerate(pca_curves):
        t0 = time.perf_counter()
        expr_t = torch.as_tensor(expression[None], dtype=torch.float32, device="mps")
        pose_t = zero_pose.clone()
        yaw = float(args.yaw_amplitude * np.sin(2 * np.pi * i / max(1, len(pca_curves))) * 1.5)
        pose_t[0, 0, 1] = yaw
        with torch.no_grad():
            if checkpoint is not None and appearance_branches:
                frame_values = dict(zip(OPENXR_68, openxr_curves[i].tolist(), strict=True))
                appearance_branch_weights.append(apply_expression_appearance_branches(
                    model, appearance_branches, frame_values, branch_base_color, branch_base_opacity))
            elif checkpoint is not None:
                model.raw_opacities.copy_(branch_base_opacity)
                getattr(model, model.color_param_name).copy_(branch_base_color)
            base_opacities = torch.sigmoid(model.raw_opacities.detach()).cpu().numpy()
            mesh = gnm_torch(identity_t, expr_t, pose_t, translation)[0]
            means_i, rotations_i, scales_i = attachment.evaluate(mesh, faces)
            model.means.copy_(means_i)
            model.raw_scales.copy_(scales_i.clamp_min(1e-8).log())
            model.raw_quats.copy_(matrix_to_quaternion(rotations_i))
            deformation_start = time.perf_counter()
            torch.mps.synchronize()
            deformation_ms.append((time.perf_counter() - t0) * 1000.0)
            if checkpoint is not None and bool(interior_gaussians.any()):
                # GNM contains separate teeth, gums and tongue surfaces. They
                # need to disappear when they project beyond the current lip
                # aperture; otherwise sparse front-surface Gaussians expose
                # those inner surfaces as colored cheek speckles.
                mesh_np = mesh.detach().cpu().numpy()
                sparse_xyz = np.sum(mesh_np[sparse_landmarks.indices] * sparse_landmarks.weights[..., None], axis=1)
                # HEAD_SPARSE_68 follows the standard 68-point layout:
                # 48:60 is the outer lip contour and 60:68 is the inner
                # aperture. Interior teeth/gums/tongue must stay inside the
                # latter or they paint over the lip boundary and cheeks.
                mouth_xyz = sparse_xyz[60:68] @ camera_R_np.T + camera_t_np
                valid_mouth = mouth_xyz[:, 2] > 0.05
                mouth_uv = np.stack((camera_params[0] * mouth_xyz[:, 0] / np.maximum(mouth_xyz[:, 2], 1e-6) + camera_params[2],
                                     camera_params[1] * mouth_xyz[:, 1] / np.maximum(mouth_xyz[:, 2], 1e-6) + camera_params[3]), axis=-1)
                hull = cv2.convexHull(np.rint(mouth_uv[valid_mouth]).astype(np.int32))
                aperture = np.zeros((512, 512), dtype=np.uint8)
                cv2.fillConvexPoly(aperture, hull, 1)
                aperture = cv2.dilate(aperture, np.ones((7, 7), np.uint8))
                means_np = means_i.detach().cpu().numpy()
                camera_xyz = means_np @ camera_R_np.T + camera_t_np
                projected_x = np.rint(camera_params[0] * camera_xyz[:, 0] / np.maximum(camera_xyz[:, 2], 1e-6) + camera_params[2]).astype(np.int32)
                projected_y = np.rint(camera_params[1] * camera_xyz[:, 1] / np.maximum(camera_xyz[:, 2], 1e-6) + camera_params[3]).astype(np.int32)
                inside = ((camera_xyz[:, 2] > 0.05) & (projected_x >= 0) & (projected_x < 512) &
                          (projected_y >= 0) & (projected_y < 512))
                aperture_visible = np.zeros(len(means_i), dtype=bool)
                valid_ids = np.flatnonzero(inside)
                aperture_visible[valid_ids] = aperture[projected_y[valid_ids], projected_x[valid_ids]] > 0
                aperture_cpu_ms.append((time.perf_counter() - deformation_start) * 1000.0)
                if args.mouth_visibility == "depth":
                    # Depth-test inner anatomy against a per-frame MetalSplat
                    # render of only the outer GNM-bound splats.
                    outer_start = time.perf_counter()
                    outer_opacity = base_opacities.copy()
                    outer_opacity[interior_gaussians] = 0.0
                    model.raw_opacities.copy_(torch.as_tensor(
                        np.log(np.clip(outer_opacity, 1e-5, 1-1e-5) /
                               np.clip(1-outer_opacity, 1e-5, 1)), dtype=torch.float32, device="mps"))
                    outer_aux = render(model, occlusion_camera, background=background, return_aux=True)
                    outer_depth = outer_aux.depth.detach().cpu().numpy()
                    outer_coverage = (1.0 - outer_aux.final_T).detach().cpu().numpy()
                    outer_depth_ms.append((time.perf_counter() - outer_start) * 1000.0)
                    outer_depth_at_point = np.zeros(len(means_i), dtype=np.float32)
                    outer_coverage_at_point = np.zeros(len(means_i), dtype=np.float32)
                    ox = np.rint(projected_x[valid_ids] * occ_scale).astype(np.int32)
                    oy = np.rint(projected_y[valid_ids] * occ_scale).astype(np.int32)
                    ox = np.clip(ox, 1, args.occlusion_resolution - 2)
                    oy = np.clip(oy, 1, args.occlusion_resolution - 2)
                    # MetalSplat depth is opacity-weighted, so normalize it by
                    # coverage before comparing against camera-space z.
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            cov = outer_coverage[oy + dy, ox + dx]
                            dep = outer_depth[oy + dy, ox + dx]
                            take = (cov > outer_coverage_at_point[valid_ids]) & (cov > 0.1)
                            outer_coverage_at_point[valid_ids[take]] = cov[take]
                            outer_depth_at_point[valid_ids[take]] = dep[take] / np.maximum(cov[take], 1e-6)
                    surface_present = outer_coverage_at_point > 0.1
                    depth_visible = (~surface_present) | (camera_xyz[:, 2] <= outer_depth_at_point + 0.003)
                    visible = aperture_visible & depth_visible & inside
                else:
                    visible = aperture_visible & inside
                interior_visible_fraction.append(float(np.mean(aperture_visible[interior_gaussians])))
                interior_after_filter_fraction.append(float(np.mean(visible[interior_gaussians])))
                dynamic_opacity = base_opacities.copy()
                if args.interior_opacity_floor > 0:
                    dynamic_opacity[interior_gaussians] = np.maximum(
                        dynamic_opacity[interior_gaussians], args.interior_opacity_floor)
                dynamic_opacity[interior_gaussians & ~visible] = 0.0
                model.raw_opacities.copy_(torch.as_tensor(
                    np.log(np.clip(dynamic_opacity, 1e-5, 1-1e-5) /
                           np.clip(1-dynamic_opacity, 1e-5, 1)), dtype=torch.float32, device="mps"))
            final_start = time.perf_counter()
            image = render(model, camera, background=background)
        torch.mps.synchronize()
        final_render_ms.append((time.perf_counter() - final_start) * 1000.0)
        frame = (image.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        frame_copy_write_ms.append((time.perf_counter() - final_start) * 1000.0 - final_render_ms[-1])
        frame_ms.append((time.perf_counter() - t0) * 1000)
        max_expression_frame = i
    writer.release()
    render_wall_seconds = time.perf_counter() - frame_start
    audio_loop_args = ["-stream_loop", "-1"] if args.benchmark_seconds > 0 else []
    ffmpeg = subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", str(temp_path), *audio_loop_args, "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "18", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
        str(output_path),
    ], capture_output=True, text=True)
    if ffmpeg.returncode:
        raise RuntimeError(ffmpeg.stderr[-3000:])
    temp_path.unlink(missing_ok=True)
    report = {
        "audio": str(audio_path), "curve_file": str(curve_path), "video": str(output_path),
        "frame_count": len(pca_curves), "video_frame_rate": 30.0,
        "source_curve_frame_count": source_curve_frames,
        "benchmark_seconds_requested": args.benchmark_seconds,
        "openxr_to_gnm_conversion_seconds": conversion_seconds,
        "gnm_torch_device": "PyTorch MPS / Apple Metal",
        "gaussian_render_device": "PyTorch MPS / MetalSplat",
        "frame_latency_p50_ms": float(np.percentile(frame_ms, 50)),
        "frame_latency_p95_ms": float(np.percentile(frame_ms, 95)),
        "outer_depth_render_ms_p50": float(np.median(outer_depth_ms)) if outer_depth_ms else None,
        "outer_depth_render_ms_p95": float(np.percentile(outer_depth_ms, 95)) if outer_depth_ms else None,
        "occlusion_resolution": args.occlusion_resolution,
        "stage_latency_ms": {
            "gnm_deformation_and_attachment_p50": float(np.median(deformation_ms)),
            "aperture_cpu_and_projection_p50": float(np.median(aperture_cpu_ms)) if aperture_cpu_ms else None,
            "outer_occlusion_pass_p50": float(np.median(outer_depth_ms)) if outer_depth_ms else None,
            "final_512_render_p50": float(np.median(final_render_ms)),
            "frame_copy_and_video_write_p50": float(np.median(frame_copy_write_ms)),
        },
        "interior_gaussian_visibility": {
            "method": ("GNM sparse 68-point inner-mouth landmarks 60–67 convex hull with 3px dilation, then " +
                       ("depth-tested against per-frame MetalSplat outer-surface opacity-normalized expected depth sampled at the most-covered pixel in a 3x3 neighborhood (3 mm tolerance)" if args.mouth_visibility == "depth" else "aperture mask only; no depth test")),
            "mouth_visibility_mode": args.mouth_visibility,
            "mean_fraction_inside_lip_aperture": float(np.mean(interior_visible_fraction)) if interior_visible_fraction else None,
            "mean_fraction_after_visibility_filter": float(np.mean(interior_after_filter_fraction)) if interior_after_filter_fraction else None,
            "frames": len(interior_visible_fraction),
        },
        "render_loop_seconds": render_wall_seconds,
        "render_loop_fps": len(frame_ms) / render_wall_seconds,
        "peak_process_rss_bytes": rss_bytes(),
        "identity_fixed": True,
        "pose_source": f"separate sinusoidal GNM root yaw; amplitude {args.yaw_amplitude} rad",
        "audio_motion_gains": {"jaw_drop": args.jaw_gain, "speech_lip_channels": args.lip_gain},
        "interior_opacity_floor": args.interior_opacity_floor,
        "camera_reference": args.camera_view if checkpoint is not None else "canonical synthetic camera",
        "motion_source": "learned Wav2ARKit audio curves mapped to OpenXR and converted by official GNM converter",
        "appearance_checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "expression_appearance_branch_weights": {
            name: {"mean": float(np.mean([w.get(name, 0.0) for w in appearance_branch_weights])),
                   "max": float(np.max([w.get(name, 0.0) for w in appearance_branch_weights]))}
            for name in (appearance_branch_weights[0].keys() if appearance_branch_weights else [])
        },
        "visual_status": "trained GNM-bound appearance diagnostic; must be visually reviewed before acceptance",
        "limitations": ["offline utterance inference, not streaming", "no ground-truth phoneme alignment available", "head pose is a separate demo curve, not audio-estimated", "mouth articulation quality still requires visual review"],
    }
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
