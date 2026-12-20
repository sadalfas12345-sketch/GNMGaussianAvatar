import unittest

import numpy as np
import torch

from gnm_gaussian_avatar.attachment import GaussianAttachment


class AttachmentTest(unittest.TestCase):
    def mesh(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        return vertices, faces

    def test_neutral_reconstruction_and_surface_frame(self):
        vertices, faces = self.mesh()
        attachment = GaussianAttachment.bind(
            vertices, faces, [0], [[0.2, 0.3, 0.5]],
            local_offsets=[[0, 0, 0.1]], scales=[[0.1, 0.2, 0.3]],
        )
        centers, rotations, scales = attachment.evaluate(vertices, faces)
        np.testing.assert_allclose(centers, [[0.3, 0.5, 0.1]], atol=1e-6)
        np.testing.assert_allclose(rotations[0].T @ rotations[0], np.eye(3), atol=1e-6)
        np.testing.assert_allclose(scales, [[0.1, 0.2, 0.3]], atol=1e-6)

    def test_deformation_updates_center_orientation_and_scale(self):
        vertices, faces = self.mesh()
        attachment = GaussianAttachment.bind(vertices, faces, [0], [[0.25, 0.25, 0.5]], scales=[[0.1, 0.2, 0.3]])
        transform = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
        deformed = vertices @ transform.T
        deformed[:, 0] *= 2
        centers, rotations, scales = attachment.evaluate(deformed, faces)
        bary_expected = np.array([[0.25, 0.25, 0.5]], dtype=np.float32) @ deformed[faces[0]]
        np.testing.assert_allclose(centers, bary_expected, atol=1e-6)
        np.testing.assert_allclose(rotations[0].T @ rotations[0], np.eye(3), atol=1e-6)
        self.assertGreater(scales[0, 0], 0.19)
        self.assertTrue(np.isfinite(centers).all() and np.isfinite(rotations).all())

    def test_invalid_barycentric_weights_rejected(self):
        vertices, faces = self.mesh()
        with self.assertRaisesRegex(ValueError, "sum to one"):
            GaussianAttachment.bind(vertices, faces, [0], [[0.5, 0.5, 0.5]])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_torch_mps_path(self):
        vertices_np, faces_np = self.mesh()
        vertices = torch.tensor(vertices_np, device="mps")
        faces = torch.tensor(faces_np, device="mps")
        attachment = GaussianAttachment.bind(vertices, faces, [0], [[1/3, 1/3, 1/3]])
        moved = vertices + torch.tensor([0.1, 0.2, 0.3], device="mps")
        centers, rotations, scales = attachment.evaluate(moved, faces)
        torch.mps.synchronize()
        np.testing.assert_allclose(centers.cpu().numpy(), [[1/3 + .1, 1/3 + .2, .3]], atol=2e-5)
        self.assertTrue(str(rotations.device).startswith("mps"))
        self.assertTrue(bool(torch.isfinite(scales).all()))


if __name__ == "__main__":
    unittest.main()
