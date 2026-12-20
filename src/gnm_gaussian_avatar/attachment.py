"""Mesh-bound Gaussian attachment with barycentric placement and local frames.

This module is an independent implementation. A Gaussian is represented in a
triangle-local orthonormal frame. Re-evaluating the frame on a deformed mesh
updates its center, orientation, and surface-aligned scale without fitting a
new correspondence for each expression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _unit(v: Any, eps: float = 1e-10) -> Any:
    if _is_torch(v):
        import torch
        return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(eps)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def _is_torch(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch")


def _frame(vertices: Any, faces: Any, ids: Any) -> tuple[Any, Any, Any, Any, Any]:
    tri = vertices[faces[ids]]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    tangent = _unit(e1)
    normal = _unit(_cross(e1, e2))
    bitangent = _unit(_cross(normal, tangent))
    if _is_torch(vertices):
        import torch
        matrix = torch.stack((tangent, bitangent, normal), dim=-1)
    else:
        matrix = np.stack((tangent, bitangent, normal), axis=-1)
    return tri, tangent, bitangent, normal, matrix


def _cross(a: Any, b: Any) -> Any:
    if _is_torch(a):
        import torch
        return torch.linalg.cross(a, b, dim=-1)
    return np.cross(a, b)


@dataclass(frozen=True)
class GaussianAttachment:
    """Per-Gaussian GNM surface correspondence and local appearance state.

    Args:
      triangle_ids: Triangle index for each Gaussian.
      barycentric: Three nonnegative weights summing to one per Gaussian.
      local_offsets: XYZ offsets in the bound triangle frame.
      local_rotations: Optional 3x3 orientation in that frame.
      scales: Optional positive XYZ Gaussian scales in the local frame.
    """

    triangle_ids: Any
    barycentric: Any
    local_offsets: Any
    local_rotations: Any
    scales: Any
    bind_tangent_lengths: Any
    bind_bitangent_lengths: Any

    @classmethod
    def bind(
        cls,
        vertices: Any,
        faces: Any,
        triangle_ids: Any,
        barycentric: Any,
        local_offsets: Any | None = None,
        local_rotations: Any | None = None,
        scales: Any | None = None,
    ) -> "GaussianAttachment":
        torch_mode = _is_torch(vertices)
        if torch_mode:
            import torch
            device, dtype = vertices.device, vertices.dtype
            ids = torch.as_tensor(triangle_ids, dtype=torch.long, device=device)
            faces_t = torch.as_tensor(faces, dtype=torch.long, device=device)
            bary = torch.as_tensor(barycentric, dtype=dtype, device=device)
            n = ids.shape[0]
            offsets = torch.zeros((n, 3), dtype=dtype, device=device) if local_offsets is None else torch.as_tensor(local_offsets, dtype=dtype, device=device)
            rotations = torch.eye(3, dtype=dtype, device=device).expand(n, 3, 3).clone() if local_rotations is None else torch.as_tensor(local_rotations, dtype=dtype, device=device)
            scale = torch.full((n, 3), 0.005, dtype=dtype, device=device) if scales is None else torch.as_tensor(scales, dtype=dtype, device=device)
            tri, tangent, bitangent, _, _ = _frame(vertices, faces_t, ids)
            del tangent
            e2 = tri[:, 2] - tri[:, 0]
            len_t = torch.linalg.vector_norm(tri[:, 1] - tri[:, 0], dim=-1).clamp_min(1e-10)
            len_b = torch.abs(torch.sum(e2 * bitangent, dim=-1)).clamp_min(1e-10)
        else:
            v = np.asarray(vertices)
            faces_t = np.asarray(faces, dtype=np.int64)
            ids = np.asarray(triangle_ids, dtype=np.int64)
            bary = np.asarray(barycentric, dtype=v.dtype)
            n = len(ids)
            offsets = np.zeros((n, 3), dtype=v.dtype) if local_offsets is None else np.asarray(local_offsets, dtype=v.dtype)
            rotations = np.broadcast_to(np.eye(3, dtype=v.dtype), (n, 3, 3)).copy() if local_rotations is None else np.asarray(local_rotations, dtype=v.dtype)
            scale = np.full((n, 3), 0.005, dtype=v.dtype) if scales is None else np.asarray(scales, dtype=v.dtype)
            tri, tangent, bitangent, _, _ = _frame(v, faces_t, ids)
            del tangent
            e2 = tri[:, 2] - tri[:, 0]
            len_t = np.maximum(np.linalg.norm(tri[:, 1] - tri[:, 0], axis=-1), 1e-10)
            len_b = np.maximum(np.abs(np.sum(e2 * bitangent, axis=-1)), 1e-10)
        if bary.shape != (n, 3) or offsets.shape != (n, 3) or rotations.shape != (n, 3, 3) or scale.shape != (n, 3):
            raise ValueError("Attachment arrays have incompatible shapes")
        if torch_mode:
            import torch
            if not bool(torch.isfinite(bary).all()) or not bool(torch.allclose(bary.sum(-1), torch.ones(n, device=bary.device, dtype=bary.dtype), atol=1e-5)):
                raise ValueError("Barycentric coordinates must be finite and sum to one")
            if bool(torch.any(scale <= 0)):
                raise ValueError("Gaussian scales must be positive")
        else:
            if not np.isfinite(bary).all() or not np.allclose(bary.sum(-1), 1.0, atol=1e-5):
                raise ValueError("Barycentric coordinates must be finite and sum to one")
            if np.any(scale <= 0):
                raise ValueError("Gaussian scales must be positive")
        return cls(ids, bary, offsets, rotations, scale, len_t, len_b)

    def evaluate(self, vertices: Any, faces: Any) -> tuple[Any, Any, Any]:
        """Return deformed Gaussian centers, 3x3 orientations, and scales."""
        if _is_torch(vertices):
            import torch
            face_idx = torch.as_tensor(faces, dtype=torch.long, device=vertices.device)
            ids = torch.as_tensor(self.triangle_ids, dtype=torch.long, device=vertices.device)
            tri, _, bitangent, _, frame = _frame(vertices, face_idx, ids)
            bary = torch.as_tensor(self.barycentric, dtype=vertices.dtype, device=vertices.device)
            offsets = torch.as_tensor(self.local_offsets, dtype=vertices.dtype, device=vertices.device)
            local_r = torch.as_tensor(self.local_rotations, dtype=vertices.dtype, device=vertices.device)
            old_t = torch.as_tensor(self.bind_tangent_lengths, dtype=vertices.dtype, device=vertices.device)
            old_b = torch.as_tensor(self.bind_bitangent_lengths, dtype=vertices.dtype, device=vertices.device)
            local_scale = torch.as_tensor(self.scales, dtype=vertices.dtype, device=vertices.device)
            e2 = tri[:, 2] - tri[:, 0]
            rt = torch.linalg.vector_norm(tri[:, 1] - tri[:, 0], dim=-1) / old_t
            rb = torch.abs(torch.sum(e2 * bitangent, dim=-1)) / old_b
            scale_factor = torch.stack((rt, rb, torch.sqrt(rt * rb)), dim=-1)
            centers = torch.sum(tri * bary[..., None], dim=1) + torch.einsum("nij,nj->ni", frame, offsets)
            rotations = torch.matmul(frame, local_r)
            return centers, rotations, local_scale * scale_factor
        v = np.asarray(vertices)
        f = np.asarray(faces, dtype=np.int64)
        tri, _, bitangent, _, frame = _frame(v, f, np.asarray(self.triangle_ids, dtype=np.int64))
        e2 = tri[:, 2] - tri[:, 0]
        rt = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=-1) / np.asarray(self.bind_tangent_lengths)
        rb = np.abs(np.sum(e2 * bitangent, axis=-1)) / np.asarray(self.bind_bitangent_lengths)
        factor = np.stack((rt, rb, np.sqrt(rt * rb)), axis=-1)
        centers = np.sum(tri * np.asarray(self.barycentric)[..., None], axis=1) + np.einsum("nij,nj->ni", frame, np.asarray(self.local_offsets))
        return centers, np.matmul(frame, np.asarray(self.local_rotations)), np.asarray(self.scales) * factor

