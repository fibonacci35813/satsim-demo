"""
Pure-Python validation tests for the dual-scene demo.

Run:
    python validate/test_dual_scene.py
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.make_final_story import _validate_inputs
from demo.make_perception_outputs import _required_inputs
from dynamics.global_orbits import build_overview_scenario, load_config
from fusion.fuse_sequence import fuse_sequence
from orchestrator.run_paths import ensure_run_tree, resolve_run_root, stage_paths


def _inclination_from_path(path):
    r0 = path[0]
    r1 = path[1]
    h = np.cross(r0, r1 - r0)
    h /= np.linalg.norm(h)
    return np.degrees(np.arccos(np.clip(h[2], -1.0, 1.0)))


class DualSceneTests(unittest.TestCase):
    def test_overview_trajectory_geometry(self):
        cfg = load_config()
        scenario = build_overview_scenario(cfg)
        re = float(cfg["earth"]["radius_km"])
        jason_r = np.linalg.norm(scenario["jason_eci_km"], axis=1)
        insp_r = np.linalg.norm(scenario["inspector_eci_km"], axis=1)
        # Altitudes read from config rather than hard-coded, so the test tracks
        # the target/camera assignment (Jason = target at 550 km, Inspector at
        # 510 km) instead of breaking whenever the two are swapped.
        jason_alt = float(cfg["satellites"]["jason"]["altitude_km"])
        insp_alt = float(cfg["satellites"]["inspector"]["altitude_km"])
        self.assertTrue(np.allclose(jason_r, re + jason_alt, atol=1e-6))
        self.assertTrue(np.allclose(insp_r, re + insp_alt, atol=1e-6))
        self.assertAlmostEqual(
            _inclination_from_path(scenario["jason_orbit_path_km"]),
            53.0,
            places=2,
        )
        self.assertAlmostEqual(
            _inclination_from_path(scenario["inspector_orbit_path_km"]),
            97.4,
            places=2,
        )
        self.assertEqual(len(scenario["t"]), len(scenario["separation_km"]))
        self.assertTrue(np.isfinite(scenario["separation_km"]).all())
        self.assertGreaterEqual(scenario["closest_approach_frame"], 0)
        self.assertLess(scenario["closest_approach_frame"], len(scenario["t"]))

    def test_run_root_paths_are_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            root = resolve_run_root("unit_run", td)
            dirs = ensure_run_tree(root)
            paths = stage_paths(root)
            self.assertEqual(root, Path(td).resolve())
            self.assertTrue(str(paths["relative_npz"]).startswith(str(root)))
            self.assertTrue(dirs["relative_frames"].exists())
            self.assertNotIn("/outputs/frames", str(paths["relative_labels"]))

    def test_fusion_reads_selected_frames_dir(self):
        with tempfile.TemporaryDirectory() as td:
            frames = Path(td)
            vis = np.zeros((12, 16, 3), dtype=np.uint8)
            vis[:, 3:8] = (220, 220, 220)
            tir = np.zeros((12, 16, 3), dtype=np.uint8)
            tir[:, 6:12] = (255, 100, 30)
            Image.fromarray(vis).save(frames / "frame_0000_rgb.png")
            Image.fromarray(tir).save(frames / "frame_0000_thermal.png")
            fuse_sequence(frames_dir=str(frames), force=True)
            self.assertTrue((frames / "frame_0000_fused.png").exists())

    def test_modality_sync_validation(self):
        with tempfile.TemporaryDirectory() as td:
            frames = Path(td)
            for suffix in ("rgb", "thermal", "seg", "fused"):
                Image.new("RGB", (8, 8), (0, 0, 0)).save(frames / f"frame_0000_{suffix}.png")
            with open(frames / "labels.json", "w") as f:
                json.dump([{"frame": 0}], f)
            self.assertEqual(len(_required_inputs(frames)), 1)
            (frames / "frame_0000_fused.png").unlink()
            with self.assertRaises(FileNotFoundError) as ctx:
                _required_inputs(frames)
            self.assertIn("fusion", str(ctx.exception))

    def test_final_story_missing_inputs_are_actionable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ensure_run_tree(root)
            with self.assertRaises(FileNotFoundError) as ctx:
                _validate_inputs(root, preview=True)
            msg = str(ctx.exception)
            self.assertIn("generate with", msg)
            self.assertIn("camera_pov.mp4", msg)


if __name__ == "__main__":
    unittest.main()
