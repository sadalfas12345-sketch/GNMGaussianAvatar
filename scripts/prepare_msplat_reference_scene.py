#!/usr/bin/env python3
"""Create a small Nerfstudio-format M5 benchmark from the three saved views."""
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from gnm.shape import gnm_numpy

OUT = Path("assets/msplat_reference_scene")
OUT.mkdir(parents=True, exist_ok=True)
seed_cloud = Path("outputs/metal_head/gnm_initial_cloud.ply")
if seed_cloud.exists():
    shutil.copy2(seed_cloud, OUT / "points3D.ply")
fit = np.load("assets/gnm_fit/fitted_parameters.npz")
gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
identity = fit["identity"].reshape(-1, gnm.identity_dim)[0]
expressions = fit["expression"].reshape(-1, gnm.expression_dim)
rotations = fit["rotations"].reshape(-1, gnm.num_joints, 3)
translations = fit["translation"].reshape(-1, 3)
zero_expr = np.zeros(gnm.expression_dim, np.float32)
zero_pose = np.zeros((gnm.num_joints, 3), np.float32)
neutral = np.asarray(gnm(identity, zero_expr, zero_pose, np.zeros(3, np.float32)), np.float64)
frames = []
for i, source in enumerate((
    "assets/references/00_front.png",
    "assets/references/01_three_quarter.png",
    "assets/references/02_profile.png",
)):
    image = Image.open(source).convert("RGB")
    dst = OUT / f"view_{i:02d}.png"
    image.save(dst)
    posed = np.asarray(gnm(identity, expressions[i], rotations[i], translations[i]), np.float64)
    # Kabsch rigid component of the fitted GNM deformation. The inverse rigid
    # transform becomes the camera pose, allowing one neutral Gaussian identity
    # to explain the three fitted views.
    xc, yc = neutral.mean(0), posed.mean(0)
    u, _, vt = np.linalg.svd((neutral-xc).T @ (posed-yc))
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1] *= -1
        rot = vt.T @ u.T
    trans = yc - rot @ xc
    camera_rot = rot.T
    camera_pos = -camera_rot @ trans
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = camera_rot.astype(np.float32)
    transform[:3, 3] = camera_pos.astype(np.float32)
    h, w = image.height, image.width
    focal = fit["camera_focal_length"].reshape(-1, 2)[i]
    principal = fit["camera_principal_point"].reshape(-1, 2)[i]
    frames.append({"file_path": dst.name, "transform_matrix": transform.tolist(), "w": w, "h": h, "fl_x": float(focal[0]), "fl_y": float(focal[1]), "cx": float(principal[0]), "cy": float(principal[1])})
(OUT / "transforms.json").write_text(json.dumps({"camera_model": "OPENCV", "w": 601, "h": 819, "frames": frames}, indent=2) + "\n")
print(OUT)
