from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def install_mentorpi_stubs() -> None:
    controller = types.ModuleType("controller")
    mecanum = types.ModuleType("controller.mecanum")

    class MecanumChassis:
        def __init__(self, *args, **kwargs):
            pass

    mecanum.MecanumChassis = MecanumChassis
    controller.mecanum = mecanum

    ros_pkg = types.ModuleType("ros_robot_controller")
    sdk = types.ModuleType("ros_robot_controller.ros_robot_controller_sdk")

    class Board:
        def __init__(self, *args, **kwargs):
            self.port = types.SimpleNamespace(flush=lambda: None)
            self.parsers = {}

        def enable_reception(self):
            return None

        def set_motor_speed(self, _motors):
            return None

    class PacketFunction:
        PACKET_FUNC_MOTOR = 0

    sdk.Board = Board
    sdk.PacketFunction = PacketFunction

    sys.modules.setdefault("controller", controller)
    sys.modules.setdefault("controller.mecanum", mecanum)
    sys.modules.setdefault("ros_robot_controller", ros_pkg)
    sys.modules.setdefault("ros_robot_controller.ros_robot_controller_sdk", sdk)


def make_scan(**sectors: float) -> list[tuple[float, float]]:
    centers = {
        "front": 0.0,
        "left_front": 60.0,
        "left_rear": 120.0,
        "rear": 180.0,
        "right_rear": -120.0,
        "right_front": -60.0,
    }
    points: list[tuple[float, float]] = []
    for name, distance in sectors.items():
        center = centers[name]
        for offset in range(-10, 11, 5):
            points.append((math.radians(center + offset), float(distance)))
    return points


class AvoidanceLogicTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        install_mentorpi_stubs()
        cls.bridge = importlib.import_module("rpi_wifi_bridge.mentorpi_wifi_bridge")

    def setUp(self) -> None:
        self.bridge._clear_avoid_state()

    def test_front_obstacle_turns_to_nearest_clear_zone(self) -> None:
        linear, angular, phase = self.bridge._compute_autonomy_command(
            make_scan(front=0.80, rear=3.50),
            100.0,
        )
        self.assertGreater(linear, 0.0)
        self.assertGreater(angular, 0.0)
        self.assertIn("CLEAR_LEFT", phase)
        self.assertEqual(self.bridge._latest_speed_arbiter, "six_zone_hysteresis_escape")

    def test_hysteresis_band_keeps_turning_to_clear_zone(self) -> None:
        self.bridge._compute_autonomy_command(make_scan(front=0.80, rear=3.50), 100.0)
        linear, angular, phase = self.bridge._compute_autonomy_command(
            make_scan(front=1.10, rear=3.50),
            100.10,
        )
        self.assertGreater(linear, 0.0)
        self.assertGreater(angular, 0.0)
        self.assertIn("CLEAR_LEFT", phase)

    def test_1_4m_is_still_inside_escape_zone(self) -> None:
        self.bridge._compute_autonomy_command(make_scan(front=0.80, rear=3.50), 100.0)
        linear, angular, phase = self.bridge._compute_autonomy_command(
            make_scan(front=1.40, rear=3.50),
            100.10,
        )
        self.assertGreater(linear, 0.0)
        self.assertGreater(angular, 0.0)
        self.assertIn("CLEAR_LEFT", phase)

    def test_clear_requires_stable_confirmation_before_resume(self) -> None:
        self.bridge._compute_autonomy_command(make_scan(front=0.80, rear=3.50), 100.0)
        linear, angular, phase = self.bridge._compute_autonomy_command(
            make_scan(front=3.20, rear=3.50),
            100.10,
        )
        self.assertEqual((linear, angular), (0.0, 0.0))
        self.assertEqual(phase, "MS200_ESCAPE_CLEAR_CONFIRM")

    def test_resume_after_clear_stable_time(self) -> None:
        self.bridge._compute_autonomy_command(make_scan(front=0.80, rear=3.50), 100.0)
        self.bridge._compute_autonomy_command(make_scan(front=3.20, rear=3.50), 100.10)
        linear, angular, phase = self.bridge._compute_autonomy_command(
            make_scan(front=3.20, rear=3.50),
            100.50,
        )
        self.assertGreater(linear, 0.0)
        self.assertEqual(angular, 0.0)
        self.assertEqual(phase, "MS200_LOCAL_EXPLORE")

    def test_side_obstacle_uses_escape_until_clear(self) -> None:
        linear, angular, phase = self.bridge._compute_autonomy_command(
            make_scan(left_front=0.75, right_front=3.50, front=3.50, rear=3.50),
            100.0,
        )
        self.assertGreater(linear, 0.0)
        self.assertEqual(angular, 0.0)
        self.assertIn("CLEAR_FRONT", phase)

    def test_front_and_left_obstacles_turn_to_clear_right_zone(self) -> None:
        linear, angular, phase = self.bridge._compute_autonomy_command(
            make_scan(front=0.75, left_front=0.70, left_rear=0.80, right_front=3.50, rear=3.50),
            100.0,
        )
        self.assertGreater(linear, 0.0)
        self.assertLess(angular, 0.0)
        self.assertIn("CLEAR_RIGHT", phase)

    def test_backoff_turn_uses_self_test_backward_state(self) -> None:
        original_backward = self.bridge.CHASSIS_BACKWARD_LINEAR
        try:
            self.bridge.CHASSIS_BACKWARD_LINEAR = abs(original_backward)
            linear, angular, phase = self.bridge._escape_command_until_clear(
                {
                    "front": 0.70,
                    "left_front": 0.60,
                    "left_rear": 0.60,
                    "rear": 2.00,
                    "right_rear": 2.00,
                    "right_front": 2.00,
                }
            )
            expected_linear, _ = self.bridge._direction_command(
                "backward",
                linear_scale=abs(self.bridge.CHASSIS_AVOID_BACKWARD_LINEAR)
                / max(0.01, abs(self.bridge._self_test_backward_linear())),
            )
            _, expected_angular = self.bridge._direction_command(
                "right",
                angular_scale=self.bridge.CHASSIS_AVOID_ESCAPE_TURN_ANGULAR
                / max(0.01, abs(self.bridge._self_test_right_angular())),
            )
            self.assertAlmostEqual(linear, expected_linear)
            self.assertAlmostEqual(angular, expected_angular)
            self.assertIn("BACKOFF_RIGHT", phase)
        finally:
            self.bridge.CHASSIS_BACKWARD_LINEAR = original_backward

    def test_set_desired_writes_self_test_aligned_motor_state(self) -> None:
        motors = self.bridge._set_desired(0.05, -0.58)
        expected_linear, expected_angular = self.bridge._self_test_aligned_command(0.05, -0.58)
        self.assertEqual(motors, self.bridge._motor_values(expected_linear, expected_angular))
        status = self.bridge._read_motor_status()
        self.assertAlmostEqual(status["linear"], expected_linear)
        self.assertAlmostEqual(status["angular"], expected_angular)
        self.assertEqual(status["motors"], motors)


if __name__ == "__main__":
    unittest.main(verbosity=2)
