from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.robot_control import LocalSlamState


class SlamCoordinateFrameTest(unittest.TestCase):
    def setUp(self) -> None:
        self.slam = LocalSlamState(size=120, resolution=0.10)
        self.slam.reset()

    @staticmethod
    def front_wall_scan(distance_m: float = 2.0) -> list[tuple[float, float]]:
        points: list[tuple[float, float]] = []
        for index in range(-24, 25):
            angle = math.radians(index)
            points.append((angle, distance_m / max(0.25, math.cos(angle))))
        return points

    def test_start_pose_is_world_origin(self) -> None:
        meta = self.slam.map_metadata()
        self.assertEqual(meta["startOriginWorld"], [0.0, 0.0])
        self.assertEqual(meta["robotWorld"][:2], [0.0, 0.0])
        self.assertEqual(meta["startOriginGrid"], [60, 60])
        self.assertEqual(meta["axisConvention"], "start_origin_x_right_y_forward")
        self.assertTrue(meta["frameLockedToStart"])

    def test_forward_motion_is_positive_y_axis(self) -> None:
        self.slam.update_robot_motion(linear=0.20, angular=0.0, dt=1.0)
        x, y, theta = self.slam.map_metadata()["robotWorld"]
        self.assertAlmostEqual(x, 0.0, places=3)
        self.assertGreater(y, 0.0)
        self.assertAlmostEqual(theta, 0.0, places=3)

    def test_coverage_path_forward_motion_renders_upward(self) -> None:
        self.slam.update_robot_motion(linear=0.20, angular=0.0, dt=1.0)
        image = self.slam._render_coverage_path_locked()
        white_pixels = (image[:, :, 0] == 255) & (image[:, :, 1] == 255) & (image[:, :, 2] == 255)
        ys, xs = white_pixels.nonzero()
        self.assertGreater(len(xs), 0)
        origin_x, origin_y = self.slam._origin_grid
        origin_image_y = self.slam.size - 1 - origin_y
        self.assertTrue((ys < origin_image_y).any())
        self.assertFalse((ys > origin_image_y + 2).any())
        self.assertLess(abs(float(xs.mean()) - origin_x), 3.0)

    def test_world_frame_does_not_rotate_with_robot_heading(self) -> None:
        self.slam.update_robot_motion(linear=0.0, angular=math.pi, dt=0.5)
        self.slam.update([(0.0, 1.0)])
        points = list(self.slam._pointcloud_points)
        self.assertTrue(points)
        gx, gy, _z, _value = points[-1]
        wx, wy = self.slam._grid_to_world(gx, gy)
        self.assertLess(wx, -0.5)
        self.assertAlmostEqual(wy, 0.0, delta=0.25)
        meta = self.slam.map_metadata()
        self.assertEqual(meta["startOriginWorld"], [0.0, 0.0])

    def test_bresenham_ray_marks_free_cells_and_hit_endpoint(self) -> None:
        self.slam._trace(0.0, 0.50, mark_obstacle=True)
        rx, ry = self.slam.robot
        for y in range(ry, ry + 5):
            self.assertEqual(self.slam._cells[y][rx], 0)
        self.assertEqual(self.slam._cells[ry + 5][rx], 100)

    def test_bresenham_ray_keeps_diagonal_cells_continuous(self) -> None:
        self.slam._trace(-math.pi / 4.0, math.sqrt(2.0) * 0.50, mark_obstacle=True)
        rx, ry = self.slam.robot
        for step in range(5):
            self.assertEqual(self.slam._cells[ry + step][rx + step], 0)
        self.assertEqual(self.slam._cells[ry + 5][rx + 5], 100)

    def test_scan_matching_corrects_odometry_drift_against_start_frame(self) -> None:
        scan = self.front_wall_scan()
        self.slam.update(scan)
        self.slam.update_robot_motion(linear=0.20, angular=0.0, dt=1.0)
        drifted = self.slam.map_metadata()["robotWorld"][1]
        self.assertGreater(drifted, 0.08)

        self.slam.update(scan)
        meta = self.slam.map_metadata()

        self.assertEqual(meta["scanMatching"], "odometry_seeded_correlative_lidar")
        self.assertGreaterEqual(meta["matchedScanCount"], 2)
        self.assertLess(abs(meta["robotWorld"][1]), 0.08)


if __name__ == "__main__":
    unittest.main(verbosity=2)
