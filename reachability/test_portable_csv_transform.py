"""Portable painting CSV conversion must agree with the ROS-side CLI."""
import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from Coordinate_Transform import (
    coordinate_transform, inverse_transform_pose as legacy_inverse, make_transform,
)

APP = Path(__file__).resolve().parents[1] / "openarmx-painting-robot"
sys.path.insert(0, str(APP))
from core.trajectory_csv_transform import transform_csv_rows, inverse_transform_pose


class PortableCSVTests(unittest.TestCase):
    def test_forward_matches_cli_including_metadata_and_gimbal_lock(self):
        fields = ["t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id"]
        rows = [
            dict(zip(fields, ["0.00", "0.1", "-0.2", "0.3", "0", "0", "0", "1", "7"])),
            dict(zip(fields, ["0.01", "-0.4", "0.5", "0.6", "0.5", "0.5", "0.5", "0.5", "8"])),
        ]
        with tempfile.TemporaryDirectory() as directory:
            src, dst = Path(directory) / "input.csv", Path(directory) / "output.csv"
            with src.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            for rpy in ([0, 0, 0], [35, -28, 71], [15, 90, 30]):
                with self.subTest(rpy=rpy):
                    position = [.59, -.2, .4]
                    transform = make_transform(position, rpy)
                    coordinate_transform(src, dst, position, rpy)
                    with dst.open() as stream:
                        expected = list(csv.DictReader(stream))
                    result = list(transform_csv_rows(rows, transform))
                    for actual, old in zip(result, expected):
                        self.assertEqual(list(actual), fields)
                        for key in ("t", "group_id"):
                            self.assertEqual(actual[key], old[key])
                        np.testing.assert_allclose([float(actual[k]) for k in fields[1:4]],
                                                   [float(old[k]) for k in fields[1:4]], atol=1e-11)
                        np.testing.assert_allclose(
                            Rotation.from_quat([float(actual[k]) for k in fields[4:8]]).as_matrix(),
                            Rotation.from_quat([float(old[k]) for k in fields[4:8]]).as_matrix(),
                            atol=1e-11)
        self.assertEqual(rows[0]["x"], "0.1")

    def test_inverse_matches_cli_and_recovers_original_pose(self):
        matrix = make_transform([.59, .1, -.2], [30, -20, 115])
        original_p = np.array([.3, .2, -.15])
        original_q = Rotation.from_euler("xyz", [25, 40, -35], degrees=True).as_quat()
        row = dict(zip(("x", "y", "z", "qx", "qy", "qz", "qw"), np.r_[original_p, original_q]))
        converted, = transform_csv_rows([row], matrix)
        robot_p = [float(converted[k]) for k in ("x", "y", "z")]
        robot_q = [float(converted[k]) for k in ("qx", "qy", "qz", "qw")]
        p, q = inverse_transform_pose(matrix, robot_p, robot_q)
        old_p, old_q = legacy_inverse(matrix, robot_p, robot_q)
        np.testing.assert_allclose(p, old_p)
        np.testing.assert_allclose(q, old_q)
        np.testing.assert_allclose(p, original_p, atol=1e-11)
        np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(),
                                   Rotation.from_quat(original_q).as_matrix(), atol=1e-11)

    def test_portable_module_without_reachability_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "relocated_app"
            (root / "core").mkdir(parents=True)
            shutil.copy2(APP / "core/trajectory_csv_transform.py", root / "core")
            self.assertFalse((root.parent / "reachability").exists())
            code = """
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from core.trajectory_csv_transform import transform_csv_rows, inverse_transform_pose
row = dict(x='0.1', y='0.2', z='0.3', qx='0', qy='0', qz='0', qw='1', group_id='1')
converted, = transform_csv_rows([row], np.eye(4))
assert converted == row
assert np.allclose(inverse_transform_pose(np.eye(4), [.1,.2,.3], [0,0,0,1])[0], [.1,.2,.3])
assert 'Coordinate_Transform' not in sys.modules
assert 'Config' not in sys.modules
"""
            result = subprocess.run([sys.executable, "-I", "-c", code, str(root)],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_nonfinite_pose_or_invalid_transform_rejected(self):
        row = dict(x="nan", y="0", z="0", qx="0", qy="0", qz="0", qw="1")
        with self.assertRaisesRegex(ValueError, "CSV row 1"):
            list(transform_csv_rows([row], np.eye(4)))
        with self.assertRaisesRegex(ValueError, "finite 4x4"):
            list(transform_csv_rows([row], np.eye(3)))
        with self.assertRaisesRegex(ValueError, "finite"):
            inverse_transform_pose(np.eye(4), [np.nan, 0, 0], [0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()
