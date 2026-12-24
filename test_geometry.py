"""Offline checks for the independent prototype, without training or ESM downloads."""

import json
import unittest
from pathlib import Path

import torch

from geometry import apply_motion, initial_poses, rmsd, rotation
from inputs import fixed_graph, load_case, pooled_features
from network import SiGSPPrototype, sigma_at


ROOT = Path(__file__).resolve().parent


class TestGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.cfg = json.loads((ROOT / "config.json").read_text())
        cls.d, cls.ref, cls.sym = load_case(
            ROOT / "example/3ptb.npz", dtype=torch.float64, use_esm=False
        )

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(42)

    def test_case_and_mappings(self):
        self.assertNotIn("ref_xyz", self.d)
        self.assertNotIn("symmetry", self.d)
        self.assertEqual(self.d["seq"].shape, (len(self.d["res_xyz"]), 20))
        self.assertEqual(self.ref.shape, self.d["lig_xyz"].shape)
        z = self.d["lig_z"]
        torch.testing.assert_close(z[self.sym], z.expand_as(self.sym))

    def test_rmsd_reorders_without_rigid_fit(self):
        # The second map exchanges equivalent ring atoms in the example ligand.
        swapped = self.ref[self.sym[1]]
        self.assertGreater(rmsd(swapped[None], self.ref, self.sym[:1]).item(), 0.0)
        shift = self.ref.new_tensor([3.0, -4.0, 0.0])
        poses = torch.stack([swapped, self.ref + shift, swapped + shift])
        torch.testing.assert_close(
            rmsd(poses, self.ref, self.sym), self.ref.new_tensor([0.0, 5.0, 5.0])
        )
        centered = self.ref - self.ref.mean(0)
        turned = centered @ rotation(self.ref.new_tensor([[0.0, 0.0, 1.0]]))[0].T
        self.assertGreater(rmsd((turned + self.ref.mean(0))[None], self.ref, self.sym).item(), 0.1)

    def test_motion_and_initialization_preserve_bonds(self):
        d = self.d
        a, b = d["bonds"].T
        x = d["lig_xyz"]
        length = (x[a] - x[b]).norm(dim=-1)
        poses = initial_poses(d, 3, scale=0.0)
        torch.testing.assert_close(poses.mean(1), d["center"].expand(3, 3))
        shift = torch.randn(3, 3, dtype=x.dtype)
        turn = rotation(shift)
        torch.testing.assert_close(turn.det(), x.new_ones(3))
        angles = x.new_full((3, len(d["torsions"])), 0.8)
        moved = apply_motion(poses, shift, -shift, angles, d["torsions"], d["rotate_mask"])
        torch.testing.assert_close(moved.mean(1), poses.mean(1) + shift)
        for batch in (poses, moved):
            torch.testing.assert_close((batch[:, a] - batch[:, b]).norm(dim=-1), length.expand(3, -1))
        # Cross-bond nonbonded distances must change; a rigid-only motion would fail.
        self.assertGreater(
            (torch.cdist(poses, poses) - torch.cdist(moved, moved)).abs().max().item(), 1e-3
        )

    def test_three_stream_pooling(self):
        xyz = self.ref.new_tensor
        d = dict(
            res_xyz=xyz([[0, 0, 0], [2, 0, 0], [10, 0, 0]]),
            res_type=torch.tensor([0, 1, 2]),  # A, C, D
            res_frame=torch.eye(3, dtype=self.ref.dtype).expand(3, 3, 3),
            seq=xyz([[1, 0], [0, 1], [0, 0]]),
            points=xyz([[0, 0, 0], [2, 0, 0], [2, 0, 0], [float("nan"), 0, 0]]),
        )
        cfg = dict(self.cfg, pool_radius=2.5, pool_center="centroid")
        features = pooled_features(d, cfg)
        self.assertEqual(features.shape, (3, 13))
        # Recentring the same points by their own mean forces the position stream to zero.
        torch.testing.assert_close(features[:, :3], xyz([[0, 0, 0]] * 3))
        torch.testing.assert_close(features[:2, 3:5], xyz([[0.5, 0.5]] * 2))
        torch.testing.assert_close(features[:2, 5:], xyz([[0.5, 0, 0, 0, 0, 0, 0, 0.5]] * 2))
        self.assertEqual(features[-1].count_nonzero().item(), 0)
        local = pooled_features(d, dict(cfg, pool_center="residue"))
        torch.testing.assert_close(local[:, :3], xyz([[1, 0, 0], [-1, 0, 0], [0, 0, 0]]))
        torch.testing.assert_close(local[:, 3:], features[:, 3:])
        for p in (d["points"][:0], d["points"][-1:]):
            empty = pooled_features(dict(d, points=p), cfg)
            torch.testing.assert_close(empty, torch.zeros_like(features))

    @torch.no_grad()
    def test_se3_equivariance(self):
        d = self.d
        xyz = self.ref.new_tensor
        q = rotation(xyz([[0.72, -0.19, 0.43]]))[0]
        offset = xyz([1.4, -8.0, 2.2])
        transformed = dict(d)
        for key in ("center", "res_xyz", "surf_xyz", "points", "lig_xyz"):
            transformed[key] = d[key] @ q.T + offset
        transformed["res_frame"] = q @ d["res_frame"]  # axes are columns
        poses = initial_poses(d, 2, scale=0.7)
        times = xyz([0.17, 0.81])
        for center in ("centroid", "residue"):
            with self.subTest(pool_center=center):
                cfg = dict(self.cfg, pool_center=center)
                fixed, moved = (fixed_graph(case, cfg) for case in (d, transformed))
                torch.testing.assert_close(fixed["pool"], moved["pool"], atol=1e-10, rtol=1e-10)
                model = SiGSPPrototype(cfg, d["seq"].shape[-1]).double().eval()
                tr, rot, tor, rank = model(d, fixed, poses, times)
                result = model(transformed, moved, poses @ q.T + offset, times)
                self.assertGreater(tr.norm().item(), 0.0)
                self.assertGreater(rot.norm().item(), 0.0)
                self.assertEqual(tor.shape, (len(poses), len(d["torsions"])))
                for actual, expected in zip(result, (tr @ q.T, rot @ q.T, tor, rank)):
                    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)

    def test_noise_schedule_endpoints(self):
        t = self.ref.new_tensor([0.0, 1.0])
        torch.testing.assert_close(
            sigma_at(t, self.cfg), t.new_tensor([self.cfg["sigma_min"], self.cfg["sigma_max"]])
        )


if __name__ == "__main__":
    unittest.main()
