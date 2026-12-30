"""Fast checks of ranking, inputs and the end-to-end CPU command."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from run import ROOT, rank_ids


class TestWorkflow(unittest.TestCase):
    def test_rank_prioritizes_score_then_distance_then_index(self):
        poses = torch.zeros((4, 1, 3))
        poses[0, 0, 1] = 9
        poses[1, 0, 1] = 1
        scores = torch.tensor([2.0, 1.0, 1.0, 1.0])
        self.assertEqual(rank_ids(poses, scores, torch.zeros(3)), [0, 2, 3, 1])
        scores[1] = torch.nan
        with self.assertRaises(FloatingPointError):
            rank_ids(poses, scores, torch.zeros(3))

    def test_quick_from_outside_project(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "results"
            cmd = [sys.executable, "-B", str(ROOT / "run.py"), "--quick", "--out", str(out)]
            subprocess.run(cmd, cwd=work, check=True, stdout=subprocess.DEVNULL)
            self.assertEqual(
                {file.name for file in out.iterdir()},
                {"summary.json", "run.json", "poses.csv", "poses.npz", "fit.csv"},
            )
            summary = json.loads((out / "summary.json").read_text())
            with (out / "poses.csv").open(newline="") as stream:
                poses = list(csv.DictReader(stream))
            cfg = json.loads((ROOT / "config.json").read_text())
            self.assertEqual(summary["example"], cfg["complex_name"])
            self.assertEqual(len(poses), 4)
            self.assertEqual(int(poses[0]["candidate_id"]), summary["rank1_id"])
            self.assertEqual(float(poses[0]["final_RMSD_A"]), summary["rank1_RMSD_A"])
            self.assertEqual(
                min(float(row["final_RMSD_A"]) for row in poses), summary["min_RMSD_A_oracle_only"]
            )
            with np.load(out / "poses.npz", allow_pickle=False) as data:
                self.assertEqual(data["xyz"].shape, (4, 9, 3))
                self.assertTrue(np.isfinite(data["xyz"]).all())
                ids = [int(row["candidate_id"]) - 1 for row in poses]
                self.assertEqual(ids, list(data["rank_to_index"]))
                self.assertTrue(np.all(np.diff(data["score"][ids]) <= 0))
            refused = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
            self.assertEqual(refused.returncode, 2)
            self.assertIn("empty or new", refused.stderr)


if __name__ == "__main__":
    unittest.main()
