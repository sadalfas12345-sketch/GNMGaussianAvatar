#!/usr/bin/env python3
"""Build a reference-derived hair-shell proxy and bind it to GNM scalp triangles.

The shell is a visual hull carved from the calibrated reference silhouettes.
Each shell sample is stored as a local offset on a GNM skin triangle, so it
inherits head pose and facial deformation without replacing GNM topology.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from gnm.shape import gnm_numpy


def foreground_mask(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    corners = np.concatenate((rgb[:20, :20].reshape(-1, 3), rgb[:20, -20:].reshape(-1, 3),
                              rgb[-20:, :20].reshape(-1, 3), rgb[-20:, -20:].reshape(-1, 3)))
    bg_rgb = np.median(corners, axis=0).round().clip(0, 255).astype(np.uint8)
    bg_lab = cv2.cvtColor(bg_rgb.reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    mask = (np.linalg.norm(lab - bg_lab[None, None], axis=-1) > 10.0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = np.zeros_like(mask)
    if contours:
        cv2.drawContours(output, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    return output.astype(bool)


def point_triangle_attachment(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bind shell points to the closest candidate triangle, not its centroid.

    The original nearest-centroid shortcut can select a nearby but unrelated
    scalp triangle. Testing a small neighborhood and minimizing true point to
    triangle distance avoids long, visibly spiky offsets around ears and bun.
    """
    tri_centers = vertices[faces].mean(axis=1)
    tree = cKDTree(tri_centers)
    _, ids = tree.query(points, k=min(24, len(faces)))
    if ids.ndim == 1:
        ids = ids[:, None]
    triangles = vertices[faces[ids]]
    p = points[:, None, :]
    a, b, c = triangles[:, :, 0], triangles[:, :, 1], triangles[:, :, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.sum(v0 * v0, axis=-1); d01 = np.sum(v0 * v1, axis=-1); d11 = np.sum(v1 * v1, axis=-1)
    d20 = np.sum(v2 * v0, axis=-1); d21 = np.sum(v2 * v1, axis=-1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-12)
    wb = (d11 * d20 - d01 * d21) / denom
    wc = (d00 * d21 - d01 * d20) / denom
    bary_all = np.stack((1.0 - wb - wc, wb, wc), axis=-1)
    # Projection to the simplex gives a stable closest edge/vertex candidate
    # for triangles whose plane projection lies outside the triangle.
    bary_all = np.maximum(bary_all, 0.0)
    bary_all /= np.maximum(bary_all.sum(axis=-1, keepdims=True), 1e-12)
    anchors = np.sum(triangles * bary_all[..., None], axis=2)
    best = np.argmin(np.sum((anchors - p) ** 2, axis=-1), axis=1)
    rows = np.arange(len(points))
    ids = ids[rows, best]
    triangles = triangles[rows, best]
    bary = bary_all[rows, best]
    anchor = anchors[rows, best]
    e1, e2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    tangent = e1 / np.maximum(np.linalg.norm(e1, axis=-1, keepdims=True), 1e-10)
    normal = np.cross(e1, e2)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-10)
    bitangent = np.cross(normal, tangent)
    frame = np.stack((tangent, bitangent, normal), axis=-1)
    local_offsets = np.einsum("nji,nj->ni", frame, points - anchor)
    return ids.astype(np.int32), bary.astype(np.float32), local_offsets.astype(np.float32)


def multiview_balanced_sample(
    points: np.ndarray,
    paths: list[Path],
    records: dict,
    count: int,
    seed: int,
    cell_size: int = 8,
    visibility_cell_size: int = 3,
    depth_tolerance_m: float = 0.004,
    density_exponent: float = 0.5,
    uniform_mixture: float = 0.5,
    aggregation: str = "mean",
) -> tuple[np.ndarray, dict[str, float]]:
    """Select a fixed-size shell set, favoring sparse projected regions.

    This redistributes the existing shell budget across training-camera image
    coverage. It does not add Gaussians. Per-view image cells are scored by
    inverse square-root candidate density, so an area represented by few
    surface samples receives more sampling weight. A small-cell depth buffer
    removes candidates hidden behind nearer shell samples in each view.
    """
    weights = np.zeros(len(points), np.float64)
    observations = np.zeros(len(points), np.int16)
    for path in paths:
        record = records[path.name]
        image = np.asarray(Image.open(path).convert("RGB"))
        height, width = image.shape[:2]
        K = np.asarray(record["camera_matrix"], np.float32)
        R, _ = cv2.Rodrigues(np.asarray(record["rotation_vector"], np.float32))
        t = np.asarray(record["translation_vector"], np.float32)
        xyz = points @ R.T + t
        z = xyz[:, 2]
        u = K[0, 0] * xyz[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * xyz[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        valid = (z > 0.05) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        idx = np.flatnonzero(valid)
        if not len(idx):
            continue
        vis_cols = (width + visibility_cell_size - 1) // visibility_cell_size
        vis_cell = (np.floor(v[idx] / visibility_cell_size).astype(np.int32) * vis_cols +
                    np.floor(u[idx] / visibility_cell_size).astype(np.int32))
        nearest_depth = np.full(vis_cols * ((height + visibility_cell_size - 1) // visibility_cell_size),
                                np.inf, np.float32)
        np.minimum.at(nearest_depth, vis_cell, z[idx])
        front = z[idx] <= nearest_depth[vis_cell] + depth_tolerance_m
        idx = idx[front]
        if not len(idx):
            continue
        cols = (width + cell_size - 1) // cell_size
        cell = (np.floor(v[idx] / cell_size).astype(np.int32) * cols +
                np.floor(u[idx] / cell_size).astype(np.int32))
        density = np.bincount(cell)
        cell_weight = 1.0 / np.maximum(density[cell], 1) ** density_exponent
        if aggregation == "maximum":
            weights[idx] = np.maximum(weights[idx], cell_weight)
        else:
            weights[idx] += cell_weight
        observations[idx] += 1
    if aggregation == "mean":
        weights /= np.maximum(observations, 1)
    # Retain a uniform component so balancing cannot starve a region that is
    # only weakly represented in one camera or depends on the cell grid.
    weights = np.where(observations > 0, uniform_mixture + weights, 0.0)
    if np.count_nonzero(weights) < count:
        raise ValueError(f"Only {np.count_nonzero(weights)} shell candidates are visible in training cameras; need {count}")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(points), size=count, replace=False, p=weights / weights.sum())
    return np.sort(selected), {
        "cell_size_px": int(cell_size),
        "visibility_depth_cell_px": int(visibility_cell_size),
        "visibility_depth_tolerance_m": float(depth_tolerance_m),
        "density_exponent": float(density_exponent),
        "uniform_mixture": float(uniform_mixture),
        "weight_aggregation": aggregation,
        "candidate_depth_buffer_pass_view_count_mean": float(observations.mean()),
        "candidate_weight_p50": float(np.median(weights[weights > 0])),
        "candidate_weight_p95": float(np.quantile(weights[weights > 0], 0.95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--holdout", default="view_04.png")
    parser.add_argument("--max-points", type=int, default=10000)
    parser.add_argument("--min-dark-ratio", type=float, default=0.65)
    parser.add_argument("--sampling-seed", type=int, default=12345)
    parser.add_argument("--sampling-mode", choices=("uniform", "multiview_balanced"), default="uniform")
    parser.add_argument("--sampling-density-exponent", type=float, default=0.5,
                        help="Inverse projected cell-density power for multiview_balanced sampling")
    parser.add_argument("--sampling-uniform-mixture", type=float, default=0.5,
                        help="Uniform weight added to each observed candidate in multiview_balanced sampling")
    parser.add_argument("--sampling-weight-aggregation", choices=("mean", "maximum"), default="mean",
                        help="Combine projected density weights by view mean or maximum")
    parser.add_argument("--output", type=Path, default=Path("outputs/references/hair_shell"))
    args = parser.parse_args()
    start = time.perf_counter()
    model = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    fit = np.load("assets/gnm_fit/fitted_parameters.npz")
    identity = fit["identity"].reshape(-1, model.identity_dim)[0].astype(np.float32)
    neutral = np.asarray(model(identity, np.zeros(model.expression_dim, np.float32),
                               np.zeros((model.num_joints, 3), np.float32), np.zeros(3, np.float32)), np.float32)
    camera_report = json.loads(Path("outputs/references/camera_fit/camera_calibration_report.json").read_text())
    records = {row["view"]: row for row in camera_report["views"]}
    paths = sorted(Path("assets/references/expanded").glob("view_*.png"))
    train_paths = [p for p in paths if p.name != args.holdout]

    bounds = np.asarray([[-0.15, 0.24, -0.16], [0.15, 0.43, 0.18]], np.float32)
    axes = [np.linspace(bounds[0, d], bounds[1, d], args.resolution, dtype=np.float32) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    occupied = np.ones(len(grid), dtype=bool)
    for path in train_paths:
        record = records[path.name]
        image = np.asarray(Image.open(path).convert("RGB"))
        mask = foreground_mask(image)
        K = np.asarray(record["camera_matrix"], np.float32)
        rvec = np.asarray(record["rotation_vector"], np.float32)
        tvec = np.asarray(record["translation_vector"], np.float32)
        R, _ = cv2.Rodrigues(rvec)
        for begin in range(0, len(grid), 250000):
            end = min(begin + 250000, len(grid))
            camera_xyz = grid[begin:end] @ R.T + tvec
            z = camera_xyz[:, 2]
            u = K[0, 0] * camera_xyz[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
            v = K[1, 1] * camera_xyz[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
            xpix, ypix = np.rint(u).astype(np.int32), np.rint(v).astype(np.int32)
            good = ((z > 0.05) & (xpix >= 0) & (xpix < mask.shape[1]) &
                    (ypix >= 0) & (ypix < mask.shape[0]))
            keep = np.zeros(end - begin, dtype=bool)
            keep[good] = mask[ypix[good], xpix[good]]
            occupied[begin:end] &= keep

    volume = occupied.reshape((args.resolution,) * 3)
    surface = volume & ~binary_erosion(volume, structure=np.ones((3, 3, 3), bool), border_value=0)
    surface_indices = np.argwhere(surface)
    surface_points = grid[surface.reshape(-1)]
    surface_normals = np.empty_like(surface_points)
    for axis in range(3):
        before = surface_indices.copy(); after = surface_indices.copy()
        before[:, axis] = np.maximum(before[:, axis] - 1, 0)
        after[:, axis] = np.minimum(after[:, axis] + 1, args.resolution - 1)
        # Occupancy falls from inside to outside; this difference points out.
        surface_normals[:, axis] = (
            volume[tuple(before.T)].astype(np.float32) -
            volume[tuple(after.T)].astype(np.float32)
        )
    surface_normals /= np.maximum(np.linalg.norm(surface_normals, axis=1, keepdims=True), 1e-8)
    skin_ids = model.triangle_indices_for_group("skin")
    skin_tri = model.triangles[skin_ids]
    skin_centers_y = neutral[skin_tri].mean(axis=1)[:, 1]
    skin_ids = skin_ids[skin_centers_y >= 0.145]
    skin_vertices = neutral[model.triangles[skin_ids]]
    skin_vertex_tree = cKDTree(skin_vertices.reshape(-1, 3))
    distance, _ = skin_vertex_tree.query(surface_points, k=1)
    # Retain only reference-derived volume outside the GNM scalp, crown, and
    # posterior bun region. Face and neck volume stays native GNM.
    hair_region = ((surface_points[:, 1] > 0.365) |
                   ((surface_points[:, 1] > 0.270) & (surface_points[:, 2] < -0.005)))
    candidate_mask = hair_region & (distance > 0.003)
    candidates = surface_points[candidate_mask]
    candidate_normals = surface_normals[candidate_mask]
    # The conservative visual hull also contains facial skin wherever the
    # GNM surface and reference silhouette differ. Keep only shell samples
    # whose calibrated multiview observations consistently look like the
    # dark hairstyle; this avoids building a second shell over the face.
    dark_votes = np.zeros(len(candidates), np.int32)
    color_observations = np.zeros(len(candidates), np.int32)
    for path in train_paths:
        record = records[path.name]
        image = np.asarray(Image.open(path).convert("RGB"))
        mask = foreground_mask(image)
        K = np.asarray(record["camera_matrix"], np.float32)
        R, _ = cv2.Rodrigues(np.asarray(record["rotation_vector"], np.float32))
        t = np.asarray(record["translation_vector"], np.float32)
        xyz = candidates @ R.T + t
        u = K[0, 0] * xyz[:, 0] / np.maximum(xyz[:, 2], 1e-6) + K[0, 2]
        v = K[1, 1] * xyz[:, 1] / np.maximum(xyz[:, 2], 1e-6) + K[1, 2]
        px, py = np.rint(u).astype(np.int32), np.rint(v).astype(np.int32)
        valid = ((xyz[:, 2] > 0.05) & (px >= 0) & (px < image.shape[1]) &
                 (py >= 0) & (py < image.shape[0]))
        ids = np.flatnonzero(valid)
        fg = mask[py[ids], px[ids]]
        ids = ids[fg]
        rgb = image[py[ids], px[ids]].astype(np.float32) / 255.0
        luma = rgb @ np.asarray([0.2126, 0.7152, 0.0722], np.float32)
        color_observations[ids] += 1
        dark_votes[ids] += (luma < 0.34)
    dark_ratio = dark_votes / np.maximum(color_observations, 1)
    if not 0.0 <= args.min_dark_ratio <= 1.0:
        raise ValueError("min-dark-ratio must be between zero and one")
    hair_color_mask = (color_observations >= 1) & (dark_ratio >= args.min_dark_ratio)
    candidates = candidates[hair_color_mask]
    candidate_normals = candidate_normals[hair_color_mask]
    sampling_details = {"cell_size_px": None}
    if len(candidates) > args.max_points:
        if args.sampling_mode == "multiview_balanced":
            selection, sampling_details = multiview_balanced_sample(
                candidates, train_paths, records, args.max_points, args.sampling_seed,
                density_exponent=args.sampling_density_exponent,
                uniform_mixture=args.sampling_uniform_mixture,
                aggregation=args.sampling_weight_aggregation,
            )
        else:
            selection = np.random.default_rng(args.sampling_seed).choice(
                len(candidates), size=args.max_points, replace=False
            )
            selection.sort()
        candidates = candidates[selection]
        candidate_normals = candidate_normals[selection]
    nearest_local, bary, local_offsets = point_triangle_attachment(candidates, neutral, model.triangles[skin_ids])
    triangle_ids = skin_ids[nearest_local]
    bind_triangles = neutral[model.triangles[triangle_ids]]
    edge = bind_triangles[:, 1] - bind_triangles[:, 0]
    bind_tangent = edge / np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-8)
    bind_normal = np.cross(edge, bind_triangles[:, 2] - bind_triangles[:, 0])
    bind_normal /= np.maximum(np.linalg.norm(bind_normal, axis=1, keepdims=True), 1e-8)
    bind_bitangent = np.cross(bind_normal, bind_tangent)
    bind_frame = np.stack((bind_tangent, bind_bitangent, bind_normal), axis=-1)
    hair_normals = candidate_normals.copy()
    normal_lengths = np.linalg.norm(hair_normals, axis=1)
    degenerate_normal = normal_lengths < 1e-5
    hair_normals /= np.maximum(normal_lengths[:, None], 1e-8)
    # Binary visual-hull gradients vanish at some voxel corners. In those
    # cases use the shell point's outward displacement from its closest GNM
    # skin anchor; never store a zero normal in the local frame.
    anchors = np.sum(bind_triangles * bary[..., None], axis=1)
    outward = candidates - anchors
    outward_length = np.linalg.norm(outward, axis=1, keepdims=True)
    fallback = outward / np.maximum(outward_length, 1e-8)
    fallback_bad = np.linalg.norm(fallback, axis=1) < 1e-5
    fallback[fallback_bad] = bind_normal[fallback_bad]
    hair_normals[degenerate_normal] = fallback[degenerate_normal]
    # Align the occupancy gradient with the shell's outward offset from GNM.
    flip = np.sum(hair_normals * outward, axis=1) < 0.0
    hair_normals[flip] *= -1.0
    flow = np.broadcast_to(np.asarray([0.0, 0.0, -1.0], np.float32), hair_normals.shape).copy()
    hair_tangent = flow - np.sum(flow * hair_normals, axis=1, keepdims=True) * hair_normals
    weak = np.linalg.norm(hair_tangent, axis=1) < 0.2
    axes = np.eye(3, dtype=np.float32)[np.argmin(np.abs(hair_normals), axis=1)]
    hair_tangent[weak] = axes[weak] - np.sum(axes[weak] * hair_normals[weak], axis=1, keepdims=True) * hair_normals[weak]
    hair_tangent /= np.maximum(np.linalg.norm(hair_tangent, axis=1, keepdims=True), 1e-8)
    hair_bitangent = np.cross(hair_normals, hair_tangent)
    hair_bitangent /= np.maximum(np.linalg.norm(hair_bitangent, axis=1, keepdims=True), 1e-8)
    hair_frame = np.stack((hair_tangent, hair_bitangent, hair_normals), axis=-1)
    local_rotations = np.matmul(np.transpose(bind_frame, (0, 2, 1)), hair_frame).astype(np.float32)
    rotation_error = np.linalg.norm(np.swapaxes(local_rotations, 1, 2) @ local_rotations - np.eye(3), axis=(1, 2))
    if not np.isfinite(local_rotations).all() or float(rotation_error.max(initial=0.0)) > 1e-4:
        raise ValueError("Hair shell produced non-orthonormal local rotation frames")
    # Surface-aligned ellipsoids overlap along a strand direction while staying
    # thin across the visual-hull surface. This reduces round-dot scalp coverage.
    scales = np.broadcast_to(np.asarray([0.004, 0.0025, 0.0008], np.float32),
                             (len(candidates), 3)).copy()
    args.output.mkdir(parents=True, exist_ok=True)
    binding_path = args.output / "hair_attachment.npz"
    np.savez_compressed(binding_path, triangle_ids=triangle_ids, barycentric=bary,
                        local_offsets=local_offsets, local_rotations=local_rotations, scales=scales)
    overlay_dir = args.output / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    for path in paths:
        record = records[path.name]
        image = cv2.cvtColor(np.asarray(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
        K = np.asarray(record["camera_matrix"], np.float32)
        R, _ = cv2.Rodrigues(np.asarray(record["rotation_vector"], np.float32))
        t = np.asarray(record["translation_vector"], np.float32)
        xyz = candidates @ R.T + t
        u = K[0, 0] * xyz[:, 0] / np.maximum(xyz[:, 2], 1e-6) + K[0, 2]
        v = K[1, 1] * xyz[:, 1] / np.maximum(xyz[:, 2], 1e-6) + K[1, 2]
        for px, py, z in zip(np.rint(u).astype(int), np.rint(v).astype(int), xyz[:, 2]):
            if z > 0.05 and 0 <= px < image.shape[1] and 0 <= py < image.shape[0]:
                cv2.circle(image, (px, py), 1, (40, 40, 245), -1, lineType=cv2.LINE_AA)
        cv2.imwrite(str(overlay_dir / f"{path.stem}_hair_shell.png"), image)
    report = {
        "source_views": [p.name for p in train_paths], "held_out_view": args.holdout,
        "voxel_resolution": args.resolution, "grid_bounds_m": bounds.tolist(),
        "grid_voxel_count": int(len(grid)), "visual_hull_occupied_voxels": int(volume.sum()),
        "visual_hull_surface_points": int(len(surface_points)),
        "candidate_hair_points_before_cap": int(np.sum(hair_region & (distance > 0.003))),
        "hair_gaussian_count": int(len(candidates)), "maximum_count": args.max_points,
        "multiview_dark_hair_samples_retained": int(np.sum(hair_color_mask)),
        "multiview_dark_ratio_threshold": args.min_dark_ratio,
        "candidate_sampling": args.sampling_mode,
        "sampling_seed": args.sampling_seed,
        "sampling_details": sampling_details,
        "mean_shell_offset_m": float(np.linalg.norm(local_offsets, axis=1).mean()) if len(local_offsets) else None,
        "p95_shell_offset_m": float(np.quantile(np.linalg.norm(local_offsets, axis=1), 0.95)) if len(local_offsets) else None,
        "hair_local_scales_m": [0.004, 0.0025, 0.0008],
        "degenerate_visual_hull_normal_count": int(degenerate_normal.sum()),
        "normal_fallback_count": int(degenerate_normal.sum()),
        "local_rotation_orthogonality_error_p95": float(np.quantile(rotation_error, 0.95)),
        "local_rotation_orthogonality_error_max": float(rotation_error.max(initial=0.0)),
        "local_rotation_determinant_min": float(np.linalg.det(local_rotations).min()),
        "local_rotation_determinant_max": float(np.linalg.det(local_rotations).max()),
        "hair_orientation": "visual-hull surface frame, with tangent projected from the posterior flow axis",
        "runtime_seconds": time.perf_counter() - start,
        "attachment_file": str(binding_path),
        "projection_overlays": str(overlay_dir),
        "limits": ["visual hull is silhouette-derived and cannot recover hidden concavities", "hair shell remains an appearance proxy until rendered and inspected"],
    }
    (args.output / "hair_shell_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
