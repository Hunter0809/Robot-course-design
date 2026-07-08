import importlib.util
from pathlib import Path
import sys
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent


def install_bridge_stubs() -> None:
    controller = types.ModuleType("controller")
    mecanum = types.ModuleType("controller.mecanum")

    class MecanumChassis:
        def __init__(self, *args, **kwargs):
            pass

    mecanum.MecanumChassis = MecanumChassis
    controller.mecanum = mecanum
    sys.modules["controller"] = controller
    sys.modules["controller.mecanum"] = mecanum

    ros_robot_controller = types.ModuleType("ros_robot_controller")
    sdk = types.ModuleType("ros_robot_controller.ros_robot_controller_sdk")

    class Board:
        pass

    class PacketFunction:
        PACKET_FUNC_MOTOR = 0

    sdk.Board = Board
    sdk.PacketFunction = PacketFunction
    ros_robot_controller.ros_robot_controller_sdk = sdk
    sys.modules["ros_robot_controller"] = ros_robot_controller
    sys.modules["ros_robot_controller.ros_robot_controller_sdk"] = sdk


def load_bridge_module():
    install_bridge_stubs()
    path = REPO_ROOT / "rpi_wifi_bridge" / "mentorpi_wifi_bridge.py"
    spec = importlib.util.spec_from_file_location("mentorpi_wifi_bridge_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class PathFollowCoordinateFrameTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bridge = load_bridge_module()

    def test_forward_y_path_moves_forward_without_initial_spin(self) -> None:
        result = self.bridge._set_follow_path([[0.0, 0.0], [0.0, 1.0]], linear_limit=0.14, angular_limit=0.75)
        self.assertTrue(result["ok"])
        linear, angular, phase = self.bridge._path_follow_command(self.bridge._local_path_last_update + 0.05)
        self.assertGreater(linear, 0.03)
        self.assertAlmostEqual(angular, 0.0, delta=0.08)
        self.assertIn("LOCAL_PATH_PID_COVERAGE", phase)

    def test_left_x_path_turns_left_before_advancing(self) -> None:
        result = self.bridge._set_follow_path([[0.0, 0.0], [-1.0, 0.0]], linear_limit=0.14, angular_limit=0.75)
        self.assertTrue(result["ok"])
        linear, angular, _phase = self.bridge._path_follow_command(self.bridge._local_path_last_update + 0.05)
        self.assertGreater(linear, 0.0)
        self.assertGreater(angular, 0.20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
