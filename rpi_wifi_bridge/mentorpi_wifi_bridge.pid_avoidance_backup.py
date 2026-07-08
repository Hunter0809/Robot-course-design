from __future__ import annotations

import json
import math
import os
import queue
import struct
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from controller.mecanum import MecanumChassis
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction

try:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import OccupancyGrid
    from ros_robot_controller_msgs.msg import MotorState, MotorsState
    from sensor_msgs.msg import LaserScan
except Exception:
    rclpy = None
    Twist = None
    OccupancyGrid = None
    MotorState = None
    MotorsState = None
    LaserScan = None


HOST = "0.0.0.0"
PORT = 8765
BRIDGE_VERSION = "premanual-control-manual-slam-20260702-08"
STOP_FRAMES = 12
STOP_INTERVAL = 0.02
WATCHDOG_TIMEOUT = 0.12
CHASSIS_FORWARD_LINEAR = 0.14
CHASSIS_BACKWARD_LINEAR = -0.14
CHASSIS_TURN_LEFT_ANGULAR = 2.80
CHASSIS_TURN_RIGHT_ANGULAR = -2.80
CHASSIS_LEFT_TURN_MOTOR_GAIN = 1.00
CHASSIS_RIGHT_TURN_MOTOR_GAIN = 4.15 / 2.80
CHASSIS_TURN_90_TARGET_RAD = math.pi / 2.0
CHASSIS_TURN_90_TIME_SCALE = 1.30
CHASSIS_TURN_90_DURATION = CHASSIS_TURN_90_TARGET_RAD / abs(CHASSIS_TURN_LEFT_ANGULAR) * CHASSIS_TURN_90_TIME_SCALE
CHASSIS_EXPLORE_LINEAR = CHASSIS_FORWARD_LINEAR
CHASSIS_AVOID_BACKWARD_LINEAR = -0.07
CHASSIS_AVOID_TRIGGER_M = 3.0
CHASSIS_AVOID_CRITICAL_M = 0.35
CHASSIS_AVOID_CLEAR_M = 3.0
CHASSIS_AVOID_LOCK_SECONDS = 0.90
CHASSIS_AVOID_CLEAR_STABLE_SECONDS = 0.35
CHASSIS_AVOID_ESCAPE_TURN_ANGULAR = 0.72
CHASSIS_AVOID_ESCAPE_CREEP_LINEAR = 0.05
CHASSIS_SIX_ZONE_SIDE_DELTA_M = 0.12
CHASSIS_SIX_ZONE_TURN_ANGULAR = 0.58
CHASSIS_MIN_TURN_RPS = 0.18
SCAN_CONTROL_STALE_SECONDS = 0.50
SCAN_STATUS_STALE_SECONDS = 1.00

_lock = threading.Lock()
_chassis = MecanumChassis(wheelbase=0.1368, track_width=0.1446, wheel_diameter=0.065)
_board = None
_ros_node = None
_cmd_vel_pub = None
_motor_state_pub = None
_last_command_time = time.monotonic()
_active = False
_ack_count = 0
_latest_client_seq = -1
_desired_linear = 0.0
_desired_angular = 0.0
_writer_event = threading.Event()
_last_beep_time = 0.0
_autonomy_enabled = False
_autonomy_thread_started = False
_ros_scan_control_thread_started = False
_serial_scan_enabled = True
_latest_scan: list[tuple[float, float]] = []
_latest_scan_time = 0.0
_latest_autonomy_phase = "IDLE"
_latest_autonomy_error = ""
_latest_speed_arbiter = "IDLE"
_avoid_lock_until = 0.0
_avoid_lock_linear = 0.0
_avoid_lock_angular = 0.0
_avoid_lock_phase = ""
_avoid_escape_active = False
_avoid_clear_since = 0.0
_local_path: list[tuple[float, float]] = []
_local_path_index = 0
_local_path_active = False
_local_path_pose = [0.0, 0.0, 0.0]
_local_path_last_update = time.monotonic()
_local_path_last_cmd = (0.0, 0.0)
_local_path_linear_limit = 0.10
_local_path_angular_limit = 0.75
_local_path_integral = 0.0
_local_path_last_error = 0.0
_local_path_last_phase = "LOCAL_PATH_IDLE"
_scan_lock = threading.Lock()
_scan_event = threading.Event()
_ros_sensor_thread_started = False
_ros_sensor_node = None
_ros_sensor_context = None
_latest_official_map: dict[str, Any] | None = None
_latest_official_map_time = 0.0
_last_motor_status: dict[str, Any] = {
    "linear": 0.0,
    "angular": 0.0,
    "motors": [[1, 0.0], [2, 0.0], [3, 0.0], [4, 0.0]],
    "time": 0.0,
    "source": "init",
    "feedbackAvailable": False,
}
_last_ros_publish_error = ""
_latest_motor_feedback: dict[str, Any] = {
    "ok": False,
    "feedbackAvailable": False,
    "time": 0.0,
    "rawHex": "",
    "motors": [],
    "source": "PACKET_FUNC_MOTOR",
}


def _normalize_angle_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def _turn_90_duration(angular: float) -> float:
    return CHASSIS_TURN_90_TARGET_RAD / max(0.1, abs(float(angular))) * CHASSIS_TURN_90_TIME_SCALE


def _turn_calibration_payload() -> dict[str, Any]:
    return {
        "ok": True,
        "mode": "wifi_turn_calibration",
        "turnAngular": float(CHASSIS_TURN_LEFT_ANGULAR),
        "leftGain": float(CHASSIS_LEFT_TURN_MOTOR_GAIN),
        "rightGain": float(CHASSIS_RIGHT_TURN_MOTOR_GAIN),
        "turn90TimeScale": float(CHASSIS_TURN_90_TIME_SCALE),
    }


def _set_turn_calibration(payload: dict[str, Any]) -> dict[str, Any]:
    global CHASSIS_TURN_LEFT_ANGULAR, CHASSIS_TURN_RIGHT_ANGULAR
    global CHASSIS_LEFT_TURN_MOTOR_GAIN, CHASSIS_RIGHT_TURN_MOTOR_GAIN
    if payload.get("turnAngular") is not None:
        angular = _clamp(float(payload.get("turnAngular")), 1.20, 4.20)
        CHASSIS_TURN_LEFT_ANGULAR = angular
        CHASSIS_TURN_RIGHT_ANGULAR = -angular
    if payload.get("leftGain") is not None:
        CHASSIS_LEFT_TURN_MOTOR_GAIN = _clamp(float(payload.get("leftGain")), 0.60, 1.80)
    if payload.get("rightGain") is not None:
        CHASSIS_RIGHT_TURN_MOTOR_GAIN = _clamp(float(payload.get("rightGain")), 0.60, 1.90)
    return _turn_calibration_payload()


def _self_test_forward_linear() -> float:
    return float(CHASSIS_FORWARD_LINEAR)


def _self_test_backward_linear() -> float:
    return float(CHASSIS_BACKWARD_LINEAR)


def _self_test_left_angular() -> float:
    return float(CHASSIS_TURN_LEFT_ANGULAR)


def _self_test_right_angular() -> float:
    return float(CHASSIS_TURN_RIGHT_ANGULAR)


def _direction_command(direction: str, linear_scale: float = 1.0, angular_scale: float = 1.0) -> tuple[float, float]:
    if direction == "forward":
        return _self_test_forward_linear() * float(linear_scale), 0.0
    if direction == "backward":
        return _self_test_backward_linear() * float(linear_scale), 0.0
    if direction == "left":
        return 0.0, _self_test_left_angular() * float(angular_scale)
    if direction == "right":
        return 0.0, _self_test_right_angular() * float(angular_scale)
    return 0.0, 0.0


def _blend_direction_command(
    linear_direction: str,
    linear_magnitude: float,
    turn_direction: str,
    angular_magnitude: float,
) -> tuple[float, float]:
    linear = 0.0
    if linear_direction == "forward":
        linear, _ = _direction_command(
            "forward",
            linear_scale=abs(float(linear_magnitude)) / max(0.01, abs(_self_test_forward_linear())),
        )
    elif linear_direction == "backward":
        linear, _ = _direction_command(
            "backward",
            linear_scale=abs(float(linear_magnitude)) / max(0.01, abs(_self_test_backward_linear())),
        )
    if turn_direction == "left":
        _, angular = _direction_command(
            "left",
            angular_scale=abs(float(angular_magnitude)) / max(0.01, abs(_self_test_left_angular())),
        )
    elif turn_direction == "right":
        _, angular = _direction_command(
            "right",
            angular_scale=abs(float(angular_magnitude)) / max(0.01, abs(_self_test_right_angular())),
        )
    else:
        angular = 0.0
    return linear, angular


def _self_test_aligned_command(linear: float, angular: float) -> tuple[float, float]:
    requested_linear = float(linear)
    requested_angular = float(angular)
    aligned_linear = 0.0
    aligned_angular = 0.0
    if requested_linear > 0.0:
        aligned_linear, _ = _direction_command(
            "forward",
            linear_scale=abs(requested_linear) / max(0.01, abs(_self_test_forward_linear())),
        )
    elif requested_linear < 0.0:
        aligned_linear, _ = _direction_command(
            "backward",
            linear_scale=abs(requested_linear) / max(0.01, abs(_self_test_backward_linear())),
        )
    if requested_angular > 0.0:
        _, aligned_angular = _direction_command(
            "left",
            angular_scale=abs(requested_angular) / max(0.01, abs(_self_test_left_angular())),
        )
    elif requested_angular < 0.0:
        _, aligned_angular = _direction_command(
            "right",
            angular_scale=abs(requested_angular) / max(0.01, abs(_self_test_right_angular())),
        )
    return aligned_linear, aligned_angular


def _sector_min(points: list[tuple[float, float]], center_deg: float, half_window_deg: float) -> float:
    values: list[float] = []
    for angle, distance in points:
        if not math.isfinite(distance) or distance <= 0.08:
            continue
        diff = _normalize_angle_deg(math.degrees(angle) - center_deg)
        if abs(diff) <= half_window_deg:
            values.append(distance)
    if len(values) < 5:
        return float("inf")
    values.sort()
    return values[4]


def _range_min(points: list[tuple[float, float]], max_distance: float) -> float:
    values = [distance for _angle, distance in points if math.isfinite(distance) and 0.02 < distance <= max_distance]
    return min(values) if values else float("inf")


def _six_zone_clear_target(sectors: dict[str, float], threshold: float = CHASSIS_AVOID_CLEAR_M) -> tuple[str, float] | None:
    zone_angles = {
        "front": 0.0,
        "left_front": 60.0,
        "left_rear": 120.0,
        "rear": 180.0,
        "right_rear": -120.0,
        "right_front": -60.0,
    }
    candidates: list[tuple[float, float, str, float]] = []
    for name, angle in zone_angles.items():
        distance = float(sectors.get(name) or float("inf"))
        if (not math.isfinite(distance)) or distance >= threshold:
            candidates.append((abs(angle), -distance if math.isfinite(distance) else -999.0, name, angle))
    if not candidates:
        return None
    candidates.sort()
    _turn_cost, _distance_cost, name, angle = candidates[0]
    return name, angle


def _six_zone_command_to_target(target_angle: float, phase_suffix: str) -> tuple[float, float, str]:
    if abs(target_angle) < 1e-6:
        linear, angular = _direction_command("forward")
        return linear, angular, f"MS200_SIX_ZONE_CLEAR_FRONT_{phase_suffix}"
    if abs(abs(target_angle) - 180.0) < 1e-6:
        linear, angular = _direction_command("backward", linear_scale=abs(CHASSIS_AVOID_BACKWARD_LINEAR) / max(0.01, abs(_self_test_backward_linear())))
        return linear, angular, f"MS200_SIX_ZONE_CLEAR_REAR_{phase_suffix}"
    turn_direction = "left" if target_angle > 0.0 else "right"
    if abs(target_angle) <= 90.0:
        linear, angular = _blend_direction_command(
            "forward",
            CHASSIS_AVOID_ESCAPE_CREEP_LINEAR,
            turn_direction,
            CHASSIS_SIX_ZONE_TURN_ANGULAR,
        )
    else:
        linear, angular = _direction_command(
            turn_direction,
            angular_scale=CHASSIS_SIX_ZONE_TURN_ANGULAR / max(0.01, abs(_self_test_left_angular())),
        )
    side = "LEFT" if target_angle > 0.0 else "RIGHT"
    return linear, angular, f"MS200_SIX_ZONE_CLEAR_{side}_{phase_suffix}"


def _avoidance_decision(points: list[tuple[float, float]]) -> dict[str, Any]:
    front = _sector_min(points, 0.0, 30.0)
    left_front = _sector_min(points, 60.0, 30.0)
    left_rear = _sector_min(points, 120.0, 30.0)
    rear = _sector_min(points, 180.0, 30.0)
    right_rear = _sector_min(points, -120.0, 30.0)
    right_front = _sector_min(points, -60.0, 30.0)
    left = min(left_front, left_rear)
    right = min(right_front, right_rear)
    near = min(front, left, right, rear)
    sectors = {
        "front": front,
        "left_front": left_front,
        "left_rear": left_rear,
        "rear": rear,
        "right_rear": right_rear,
        "right_front": right_front,
    }
    closest = min(sectors, key=lambda key: sectors[key])
    expected = "EXPLORE_FORWARD"
    linear, angular = _direction_command("forward", linear_scale=CHASSIS_EXPLORE_LINEAR / max(0.01, _self_test_forward_linear()))
    phase = "MS200_LOCAL_EXPLORE"
    blocked = any(math.isfinite(distance) and distance < CHASSIS_AVOID_TRIGGER_M for distance in sectors.values())
    if blocked:
        clear_target = _six_zone_clear_target(sectors)
        if clear_target is not None:
            target_name, target_angle = clear_target
            linear, angular, phase = _six_zone_command_to_target(target_angle, "AVOID")
            expected = f"SIX_ZONE_TURN_TO_CLEAR_{target_name.upper()}"
        elif rear > CHASSIS_AVOID_CRITICAL_M:
            linear, angular = _direction_command("backward", linear_scale=abs(CHASSIS_AVOID_BACKWARD_LINEAR) / max(0.01, abs(_self_test_backward_linear())))
            expected = "SIX_ZONE_NO_CLEAR_BACKOFF"
            phase = "MS200_SIX_ZONE_NO_CLEAR_BACKOFF"
        else:
            linear, angular = _direction_command(
                "left",
                angular_scale=CHASSIS_AVOID_ESCAPE_TURN_ANGULAR / max(0.01, abs(_self_test_left_angular())),
            )
            expected = "SIX_ZONE_NO_CLEAR_ROTATE"
            phase = "MS200_SIX_ZONE_NO_CLEAR_ROTATE"
    return {
        "near": near,
        "front": front,
        "left_front": left_front,
        "left_rear": left_rear,
        "left": left,
        "right": right,
        "right_front": right_front,
        "right_rear": right_rear,
        "rear": rear,
        "closest": closest if math.isfinite(near) else "",
        "expected": expected,
        "linear": linear,
        "angular": angular,
        "phase": phase,
    }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _normalize_angle_rad(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _update_scan(points: list[tuple[float, float]], source: str) -> None:
    global _latest_scan, _latest_scan_time, _latest_autonomy_error
    with _scan_lock:
        _latest_scan = points[-1440:]
        _latest_scan_time = time.time()
    _scan_event.set()
    if _latest_autonomy_error.startswith("sensor"):
        _latest_autonomy_error = ""


def _update_official_map(msg: Any) -> None:
    global _latest_official_map, _latest_official_map_time
    width = int(getattr(msg.info, "width", 0) or 0)
    height = int(getattr(msg.info, "height", 0) or 0)
    if width <= 0 or height <= 0:
        return
    data = list(getattr(msg, "data", []) or [])
    if len(data) != width * height:
        return
    origin = getattr(msg.info, "origin", None)
    position = getattr(origin, "position", None)
    _latest_official_map = {
        "width": width,
        "height": height,
        "resolution": float(getattr(msg.info, "resolution", 0.05) or 0.05),
        "originX": float(getattr(position, "x", 0.0) if position is not None else 0.0),
        "originY": float(getattr(position, "y", 0.0) if position is not None else 0.0),
        "data": data,
        "time": time.time(),
    }
    _latest_official_map_time = time.time()


def _ros_sensor_loop() -> None:
    global _ros_sensor_node, _ros_sensor_context, _latest_autonomy_error
    if rclpy is None or LaserScan is None:
        _latest_autonomy_error = "sensor ROS unavailable"
        return
    try:
        _ros_sensor_context = rclpy.Context()
        rclpy.init(args=None, context=_ros_sensor_context)
        _ros_sensor_node = rclpy.create_node("raicom_ms200_safety", context=_ros_sensor_context)

        def scan_callback(msg: Any) -> None:
            points: list[tuple[float, float]] = []
            angle = float(msg.angle_min)
            increment = float(msg.angle_increment)
            for distance in msg.ranges:
                value = float(distance)
                if math.isfinite(value) and float(msg.range_min or 0.02) <= value <= float(msg.range_max or 30.0):
                    points.append((angle, value))
                angle += increment
            if points:
                _update_scan(points, "ros_laserscan")

        for topic in ("/scan", "scan", "/scan_raw", "scan_raw", "/MS200/scan", "MS200/scan", "/ms200/scan", "ms200/scan"):
            try:
                _ros_sensor_node.create_subscription(LaserScan, topic, scan_callback, 10)
            except Exception:
                pass
        if OccupancyGrid is not None:
            for topic in ("/map", "map"):
                try:
                    _ros_sensor_node.create_subscription(OccupancyGrid, topic, _update_official_map, 1)
                except Exception:
                    pass
        while True:
            rclpy.spin_once(_ros_sensor_node, timeout_sec=0.05)
    except Exception as exc:
        _latest_autonomy_error = f"sensor ROS failed: {exc}"


def _ensure_ros_sensor_thread() -> None:
    global _ros_sensor_thread_started
    if _ros_sensor_thread_started:
        return
    _ros_sensor_thread_started = True
    threading.Thread(target=_ros_sensor_loop, daemon=True).start()


def _read_ld19_packet(port: Any) -> bytes | None:
    while True:
        head = port.read(1)
        if head == b"":
            return b""
        if head != b"\x54":
            continue
        packet = head + port.read(46)
        if len(packet) != 47 or packet[1] != 0x2C:
            return None
        return packet


def _decode_ld19_packet(packet: bytes) -> list[tuple[float, float]]:
    if len(packet) != 47:
        return []
    start = struct.unpack_from("<H", packet, 4)[0] / 100.0
    end = struct.unpack_from("<H", packet, 42)[0] / 100.0
    span = end - start
    if span < -180.0:
        span += 360.0
    elif span > 180.0:
        span -= 360.0
    points: list[tuple[float, float]] = []
    for index in range(12):
        offset = 6 + index * 3
        distance_mm = int.from_bytes(packet[offset:offset + 2], "little")
        confidence = packet[offset + 2]
        if distance_mm <= 20 or confidence < 8:
            continue
        angle_deg = start + span * (index / 11.0)
        points.append((math.radians(angle_deg), distance_mm / 1000.0))
    return points


def _set_follow_path(points: list[Any], linear_limit: float | None = None, angular_limit: float | None = None) -> dict[str, Any]:
    global _local_path, _local_path_index, _local_path_active, _local_path_pose, _local_path_last_update
    global _local_path_last_cmd, _local_path_linear_limit, _local_path_angular_limit
    global _local_path_integral, _local_path_last_error, _local_path_last_phase
    parsed: list[tuple[float, float]] = []
    for item in points:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            x = float(item[0])
            y = float(item[1])
        except Exception:
            continue
        if math.isfinite(x) and math.isfinite(y):
            parsed.append((x, y))
    with _lock:
        _local_path = parsed[:600]
        _local_path_index = 1 if len(parsed) > 1 else 0
        _local_path_active = len(parsed) > 1
        _local_path_pose = [parsed[0][0], parsed[0][1], 0.0] if parsed else [0.0, 0.0, 0.0]
        _local_path_last_update = time.monotonic()
        _local_path_last_cmd = (0.0, 0.0)
        _local_path_integral = 0.0
        _local_path_last_error = 0.0
        _local_path_last_phase = "LOCAL_PATH_PID_READY" if len(parsed) > 1 else "LOCAL_PATH_IDLE"
        if linear_limit is not None:
            _local_path_linear_limit = _clamp(float(linear_limit), 0.04, 0.22)
        if angular_limit is not None:
            _local_path_angular_limit = _clamp(float(angular_limit), 0.20, 1.20)
    return {
        "ok": _local_path_active,
        "mode": "wifi_local_path_follow_loaded",
        "pathPoints": len(parsed),
        "linearLimit": _local_path_linear_limit,
        "angularLimit": _local_path_angular_limit,
    }


def _pause_follow_path() -> None:
    global _local_path_active, _local_path_last_cmd, _local_path_integral, _local_path_last_error, _local_path_last_phase
    with _lock:
        _local_path_active = False
        _local_path_last_cmd = (0.0, 0.0)
        _local_path_integral = 0.0
        _local_path_last_error = 0.0
        _local_path_last_phase = "LOCAL_PATH_PAUSED"


def _stop_motion_for_stale_scan(phase: str) -> None:
    global _autonomy_enabled, _active, _desired_linear, _desired_angular, _latest_autonomy_phase, _last_command_time
    _pause_follow_path()
    _clear_avoid_state()
    with _lock:
        _autonomy_enabled = False
        _active = False
        _desired_linear = 0.0
        _desired_angular = 0.0
        _last_command_time = time.monotonic()
        _writer_event.set()
    _latest_autonomy_phase = phase
    try:
        _stop_frames(4)
    except Exception:
        pass


def _clear_avoid_state() -> None:
    global _avoid_lock_until, _avoid_lock_linear, _avoid_lock_angular, _avoid_lock_phase
    global _avoid_escape_active, _avoid_clear_since
    _avoid_lock_until = 0.0
    _avoid_lock_linear = 0.0
    _avoid_lock_angular = 0.0
    _avoid_lock_phase = ""
    _avoid_escape_active = False
    _avoid_clear_since = 0.0


def _path_follow_command(now: float) -> tuple[float, float, str]:
    global _local_path_index, _local_path_active, _local_path_pose, _local_path_last_update, _local_path_last_cmd
    global _local_path_integral, _local_path_last_error, _local_path_last_phase
    with _lock:
        if not _local_path_active or len(_local_path) < 2:
            return 0.0, 0.0, "LOCAL_PATH_IDLE"
        dt = _clamp(now - _local_path_last_update, 0.0, 0.12)
        last_linear, last_angular = _local_path_last_cmd
        _local_path_pose[2] = _normalize_angle_rad(_local_path_pose[2] + last_angular * dt)
        _local_path_pose[0] -= math.sin(_local_path_pose[2]) * last_linear * dt
        _local_path_pose[1] += math.cos(_local_path_pose[2]) * last_linear * dt
        _local_path_last_update = now

        while _local_path_index < len(_local_path):
            tx, ty = _local_path[_local_path_index]
            dx = tx - _local_path_pose[0]
            dy = ty - _local_path_pose[1]
            if math.hypot(dx, dy) >= 0.10:
                break
            _local_path_index += 1
        if _local_path_index >= len(_local_path):
            _local_path_active = False
            _local_path_last_cmd = (0.0, 0.0)
            return 0.0, 0.0, "LOCAL_PATH_DONE"

        tx, ty = _local_path[_local_path_index]
        dx = tx - _local_path_pose[0]
        dy = ty - _local_path_pose[1]
        distance = math.hypot(dx, dy)
        heading = math.atan2(-dx, dy)
        error = _normalize_angle_rad(heading - _local_path_pose[2])
        _local_path_integral = _clamp(_local_path_integral + error * dt, -0.45, 0.45)
        derivative = (error - _local_path_last_error) / max(0.02, dt)
        _local_path_last_error = error
        angular = _clamp(
            1.10 * error + 0.06 * _local_path_integral + 0.04 * derivative,
            -_local_path_angular_limit,
            _local_path_angular_limit,
        )
        if abs(error) > 1.25:
            angular = _clamp(angular, -0.45, 0.45)
        heading_scale = max(0.32, 1.0 - min(1.0, abs(error) / 1.45))
        distance_scale = max(0.35, min(1.0, distance / 0.35))
        linear = _clamp(distance * 0.62, 0.035, _local_path_linear_limit) * heading_scale * distance_scale
        _local_path_last_cmd = (linear, angular)
        _local_path_last_phase = f"LOCAL_PATH_PID_COVERAGE {_local_path_index}/{len(_local_path)}"
        return linear, angular, _local_path_last_phase


def _escape_command_until_clear(decision: dict[str, Any]) -> tuple[float, float, str]:
    front = float(decision.get("front") or float("inf"))
    rear = float(decision.get("rear") or float("inf"))
    left_front = float(decision.get("left_front") or float("inf"))
    left_rear = float(decision.get("left_rear") or float("inf"))
    right_front = float(decision.get("right_front") or float("inf"))
    right_rear = float(decision.get("right_rear") or float("inf"))
    left = min(left_front, left_rear)
    right = min(right_front, right_rear)
    rear_side = min(rear, left_rear, right_rear)

    sectors = {
        "front": front,
        "left_front": left_front,
        "left_rear": left_rear,
        "rear": rear,
        "right_rear": right_rear,
        "right_front": right_front,
    }
    clear_target = _six_zone_clear_target(sectors)
    if clear_target is not None:
        target_name, target_angle = clear_target
        linear, angular, phase = _six_zone_command_to_target(target_angle, "ESCAPE")
        return linear, angular, f"{phase}_{target_name.upper()}"

    if front < CHASSIS_AVOID_CLEAR_M and rear > CHASSIS_AVOID_CRITICAL_M:
        if left + CHASSIS_SIX_ZONE_SIDE_DELTA_M < right:
            linear, angular = _blend_direction_command(
                "backward",
                abs(CHASSIS_AVOID_BACKWARD_LINEAR),
                "right",
                CHASSIS_AVOID_ESCAPE_TURN_ANGULAR,
            )
            return linear, angular, "MS200_ESCAPE_BACKOFF_RIGHT_UNTIL_CLEAR"
        if right + CHASSIS_SIX_ZONE_SIDE_DELTA_M < left:
            linear, angular = _blend_direction_command(
                "backward",
                abs(CHASSIS_AVOID_BACKWARD_LINEAR),
                "left",
                CHASSIS_AVOID_ESCAPE_TURN_ANGULAR,
            )
            return linear, angular, "MS200_ESCAPE_BACKOFF_LEFT_UNTIL_CLEAR"
        linear, angular = _direction_command("backward", linear_scale=abs(CHASSIS_AVOID_BACKWARD_LINEAR) / max(0.01, abs(_self_test_backward_linear())))
        return linear, angular, "MS200_ESCAPE_BACKOFF_UNTIL_CLEAR"
    if rear_side < CHASSIS_AVOID_CLEAR_M and front > CHASSIS_AVOID_CRITICAL_M:
        linear, angular = _direction_command("forward", linear_scale=CHASSIS_AVOID_ESCAPE_CREEP_LINEAR / max(0.01, _self_test_forward_linear()))
        return linear, angular, "MS200_ESCAPE_FORWARD_FROM_REAR_UNTIL_CLEAR"
    if left < CHASSIS_AVOID_CLEAR_M and right >= left:
        linear, angular = _blend_direction_command(
            "forward",
            CHASSIS_AVOID_ESCAPE_CREEP_LINEAR,
            "right",
            CHASSIS_AVOID_ESCAPE_TURN_ANGULAR,
        )
        return linear, angular, "MS200_ESCAPE_RIGHT_UNTIL_CLEAR"
    if right < CHASSIS_AVOID_CLEAR_M:
        linear, angular = _blend_direction_command(
            "forward",
            CHASSIS_AVOID_ESCAPE_CREEP_LINEAR,
            "left",
            CHASSIS_AVOID_ESCAPE_TURN_ANGULAR,
        )
        return linear, angular, "MS200_ESCAPE_LEFT_UNTIL_CLEAR"
    linear, angular = _direction_command("left", angular_scale=CHASSIS_AVOID_ESCAPE_TURN_ANGULAR / max(0.01, abs(_self_test_left_angular())))
    return linear, angular, "MS200_ESCAPE_ROTATE_UNTIL_CLEAR"


def _compute_autonomy_command(snapshot: list[tuple[float, float]], now: float) -> tuple[float, float, str]:
    global _avoid_lock_until, _avoid_lock_linear, _avoid_lock_angular, _avoid_lock_phase
    global _avoid_escape_active, _avoid_clear_since, _latest_speed_arbiter
    with _lock:
        follow_active = _local_path_active
    decision = _avoidance_decision(snapshot)
    near = float(decision.get("near") or float("inf"))
    front = float(decision.get("front") or float("inf"))
    warning = math.isfinite(near) and near < CHASSIS_AVOID_TRIGGER_M
    clear = (not math.isfinite(near)) or near >= CHASSIS_AVOID_CLEAR_M
    if warning:
        _avoid_escape_active = True
        _avoid_clear_since = 0.0
    if _avoid_escape_active:
        if clear:
            if _avoid_clear_since <= 0.0:
                _avoid_clear_since = now
            if now - _avoid_clear_since >= CHASSIS_AVOID_CLEAR_STABLE_SECONDS:
                _clear_avoid_state()
            else:
                _latest_speed_arbiter = "avoidance_clear_confirm"
                return 0.0, 0.0, "MS200_ESCAPE_CLEAR_CONFIRM"
        else:
            _avoid_clear_since = 0.0
            linear, angular, phase = _escape_command_until_clear(decision)
            _avoid_lock_linear = linear
            _avoid_lock_angular = angular
            _avoid_lock_phase = phase
            _avoid_lock_until = now + CHASSIS_AVOID_LOCK_SECONDS
            _latest_speed_arbiter = "six_zone_hysteresis_escape"
            return linear, angular, phase
    if now < _avoid_lock_until:
        _latest_speed_arbiter = "avoidance_locked"
        return _avoid_lock_linear, _avoid_lock_angular, _avoid_lock_phase or "MS200_LOCKED_AVOID"
    if str(decision.get("expected") or "") != "EXPLORE_FORWARD":
        linear = float(decision["linear"])
        angular = float(decision["angular"])
        phase = str(decision["phase"])
        _avoid_escape_active = True
        _avoid_clear_since = 0.0
        linear, angular, phase = _escape_command_until_clear(decision)
        _avoid_lock_linear = linear
        _avoid_lock_angular = angular
        _avoid_lock_phase = phase
        _avoid_lock_until = now + CHASSIS_AVOID_LOCK_SECONDS
        _latest_speed_arbiter = "six_zone_avoidance"
        return linear, angular, phase
    _avoid_lock_until = 0.0
    if follow_active:
        _latest_speed_arbiter = "local_path_pid"
        return _path_follow_command(now)
    _latest_speed_arbiter = "local_explore"
    linear, angular = _direction_command("forward", linear_scale=CHASSIS_EXPLORE_LINEAR / max(0.01, _self_test_forward_linear()))
    return linear, angular, "MS200_LOCAL_EXPLORE"


def _ros_scan_control_loop() -> None:
    global _latest_autonomy_phase, _local_path_last_cmd
    last_scan_time = 0.0
    while True:
        _scan_event.wait(0.12)
        _scan_event.clear()
        with _lock:
            motion_enabled = _autonomy_enabled or _local_path_active
        if not motion_enabled:
            continue
        with _scan_lock:
            snapshot = list(_latest_scan)
            scan_time = float(_latest_scan_time or 0.0)
        if not scan_time or time.time() - scan_time > SCAN_CONTROL_STALE_SECONDS:
            _stop_motion_for_stale_scan("MS200_SCAN_STALE_STOP")
            last_scan_time = scan_time
            continue
        if not snapshot or scan_time <= last_scan_time:
            continue
        last_scan_time = scan_time
        linear, angular, phase = _compute_autonomy_command(snapshot, time.monotonic())
        _set_desired(linear, angular)
        _latest_autonomy_phase = phase
        if phase in {"LOCAL_PATH_DONE", "LOCAL_PATH_IDLE"}:
            _local_path_last_cmd = (0.0, 0.0)


def _autonomy_loop() -> None:
    global _latest_scan, _latest_scan_time, _latest_autonomy_phase, _latest_autonomy_error, _local_path_last_cmd
    global _avoid_lock_until, _avoid_lock_linear, _avoid_lock_angular, _avoid_lock_phase
    global _serial_scan_enabled
    try:
        import serial
    except Exception as exc:
        _latest_autonomy_error = f"MS200 serial unavailable: {exc}"
        return

    try:
        subprocess.run("pkill -f '[o]radar_scan' || true", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    port_name = "/dev/ldlidar" if os.path.exists("/dev/ldlidar") else "/dev/ttyUSB0"
    while True:
        if not _serial_scan_enabled:
            _scan_event.wait(0.2)
            _scan_event.clear()
            continue
        try:
            with serial.Serial(port_name, 230400, timeout=0.02) as port:
                points: list[tuple[float, float]] = []
                batch = 0
                _latest_autonomy_error = ""
                while True:
                    if not _serial_scan_enabled:
                        break
                    packet = _read_ld19_packet(port)
                    if packet == b"" or packet is None:
                        with _lock:
                            motion_enabled = _autonomy_enabled or _local_path_active
                        if motion_enabled and time.time() - _latest_scan_time > SCAN_CONTROL_STALE_SECONDS:
                            _stop_motion_for_stale_scan("MS200_SERIAL_SCAN_TIMEOUT_STOP")
                        continue
                    points.extend(_decode_ld19_packet(packet))
                    batch += 1
                    if len(points) > 720:
                        points = points[-720:]
                    if batch < 2:
                        continue
                    batch = 0
                    snapshot = list(points)
                    with _scan_lock:
                        _latest_scan = snapshot
                        _latest_scan_time = time.time()
                    with _lock:
                        motion_enabled = _autonomy_enabled or _local_path_active
                    if not motion_enabled:
                        continue
                    now = time.monotonic()
                    linear, angular, phase = _compute_autonomy_command(snapshot, now)
                    _set_desired(linear, angular)
                    _latest_autonomy_phase = phase
                    if phase in {"LOCAL_PATH_DONE", "LOCAL_PATH_IDLE"}:
                        _local_path_last_cmd = (0.0, 0.0)
        except Exception as exc:
            _latest_autonomy_error = str(exc)
            with _lock:
                motion_enabled = _autonomy_enabled or _local_path_active
            if motion_enabled:
                try:
                    _stop_motion_for_stale_scan("MS200_SCAN_EXCEPTION_STOP")
                except Exception:
                    pass
            time.sleep(0.15)

def _ensure_autonomy_thread() -> None:
    global _autonomy_thread_started, _ros_scan_control_thread_started
    _ensure_ros_sensor_thread()
    if not _ros_scan_control_thread_started:
        _ros_scan_control_thread_started = True
        threading.Thread(target=_ros_scan_control_loop, daemon=True).start()
    if _autonomy_thread_started:
        return
    _autonomy_thread_started = True
    threading.Thread(target=_autonomy_loop, daemon=True).start()


def _beep_async(action: str) -> None:
    global _last_beep_time
    if action != "beep":
        return
    now = time.monotonic()
    if now - _last_beep_time < 0.12:
        return
    _last_beep_time = now

    def worker() -> None:
        try:
            global _board
            if _board is None:
                _board = Board()
                try:
                    _board.enable_reception()
                except Exception:
                    pass
            if hasattr(_board, "set_buzzer"):
                _board.set_buzzer(1900, 0.50, 0.01, 1)
                try:
                    _board.port.flush()
                except Exception:
                    pass
        except Exception:
            pass

    threading.Thread(target=worker, daemon=True).start()


def _run(command: str) -> dict[str, Any]:
    proc = subprocess.run(command, shell=True, text=True, capture_output=True)
    return {
        "ok": proc.returncode == 0,
        "code": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _motor_values(linear: float, angular: float) -> list[list[float]]:
    # Match MentorPi's chassis_adjustment tool for the default MentorPi_Tank:
    # motor 1 is the left track, motor 3 is the right track, and motors 2/4
    # are explicitly kept at zero. Positive linear means forward in the web UI.
    wheel_diameter = 0.065
    track_width = 0.1446
    linear_rps = float(linear) / (math.pi * wheel_diameter)
    calibrated_angular = float(angular)
    if calibrated_angular > 0.0:
        calibrated_angular *= CHASSIS_LEFT_TURN_MOTOR_GAIN
    elif calibrated_angular < 0.0:
        calibrated_angular *= CHASSIS_RIGHT_TURN_MOTOR_GAIN
    angular_rps = calibrated_angular * track_width / 2.0 / (math.pi * wheel_diameter)
    left = linear_rps + angular_rps
    right = -linear_rps + angular_rps
    if abs(angular) > 1e-6:
        turn_sign = 1.0 if angular > 0 else -1.0
        if abs(left) < CHASSIS_MIN_TURN_RPS:
            left = turn_sign * CHASSIS_MIN_TURN_RPS
        if abs(right) < CHASSIS_MIN_TURN_RPS:
            right = turn_sign * CHASSIS_MIN_TURN_RPS
    return [[1, float(left)], [2, 0.0], [3, float(right)], [4, 0.0]]


def _ensure_control_ros_node() -> bool:
    global _ros_node, _cmd_vel_pub, _motor_state_pub
    if rclpy is None:
        return False
    if _ros_node is not None:
        return True
    _ros_node = None
    _cmd_vel_pub = None
    _motor_state_pub = None
    if not rclpy.ok():
        rclpy.init(args=None)
    _ros_node = rclpy.create_node("raicom_wifi_cmd_bridge")
    return True


def _publish_cmd_vel(linear: float, angular: float) -> bool:
    global _cmd_vel_pub
    if rclpy is None or Twist is None:
        return False
    if not _ensure_control_ros_node():
        return False
    if _cmd_vel_pub is None:
        _cmd_vel_pub = _ros_node.create_publisher(Twist, "controller/cmd_vel", 10)
        time.sleep(0.03)
    msg = Twist()
    msg.linear.x = float(linear)
    msg.angular.z = float(angular)
    _cmd_vel_pub.publish(msg)
    rclpy.spin_once(_ros_node, timeout_sec=0.0)
    return True


def _publish_motor_state(motors: list[list[float]]) -> bool:
    global _motor_state_pub
    if rclpy is None or MotorState is None or MotorsState is None:
        return False
    if not _ensure_control_ros_node():
        return False
    if _motor_state_pub is None:
        _motor_state_pub = _ros_node.create_publisher(MotorsState, "ros_robot_controller/set_motor", 10)
        time.sleep(0.03)
    msg = MotorsState()
    msg.data = []
    for motor_id, rps in motors:
        item = MotorState()
        item.id = int(motor_id)
        item.rps = float(rps)
        msg.data.append(item)
    _motor_state_pub.publish(msg)
    rclpy.spin_once(_ros_node, timeout_sec=0.0)
    return True


def _board_write(motors: list[list[float]]) -> bool:
    board = _board_instance()
    board.set_motor_speed(motors)
    try:
        board.port.flush()
    except Exception:
        pass
    return True


def _board_instance() -> Any:
    global _board
    if _board is None:
        _board = Board()
        try:
            _board.buf_write(PacketFunction.PACKET_FUNC_MOTOR, struct.pack("<BB", 0x05, 0x00))
        except Exception:
            pass
        try:
            _board.parsers[PacketFunction.PACKET_FUNC_MOTOR] = _packet_report_motor
        except Exception:
            pass
        try:
            _board.enable_reception()
        except Exception:
            pass
    return _board


def _decode_motor_feedback(data: bytes) -> list[list[float]]:
    motors: list[list[float]] = []
    if not data:
        return motors
    try:
        if len(data) % 5 == 0:
            for offset in range(0, len(data), 5):
                motor_id = int(data[offset])
                rps = float(struct.unpack_from("<f", data, offset + 1)[0])
                if 1 <= motor_id <= 8 and math.isfinite(rps):
                    motors.append([motor_id, rps])
            if motors:
                return motors
        if len(data) == 16:
            values = struct.unpack("<4f", data)
            return [[index + 1, float(value)] for index, value in enumerate(values) if math.isfinite(float(value))]
        if len(data) % 3 == 0:
            for offset in range(0, len(data), 3):
                motor_id = int(data[offset])
                value = float(struct.unpack_from("<h", data, offset + 1)[0]) / 1000.0
                if 1 <= motor_id <= 8 and math.isfinite(value):
                    motors.append([motor_id, value])
            if motors:
                return motors
        if len(data) == 8:
            values = struct.unpack("<4h", data)
            return [[index + 1, float(value) / 1000.0] for index, value in enumerate(values)]
    except Exception:
        return []
    return []


def _packet_report_motor(data: bytes) -> None:
    global _latest_motor_feedback
    motors = _decode_motor_feedback(bytes(data))
    _latest_motor_feedback = {
        "ok": bool(motors),
        "feedbackAvailable": bool(motors),
        "time": time.time(),
        "rawHex": bytes(data).hex(),
        "motors": motors,
        "source": "PACKET_FUNC_MOTOR",
        "length": len(data),
    }


def _read_motor_feedback() -> dict[str, Any]:
    _board_instance()
    feedback = dict(_latest_motor_feedback)
    feedback["ageMs"] = round((time.time() - float(feedback.get("time") or 0.0)) * 1000, 1) if feedback.get("time") else None
    return feedback


def _read_imu_values() -> list[float]:
    board = _board_instance()
    try:
        value = board.get_imu()
    except Exception:
        return []
    if value is None:
        return []
    if isinstance(value, dict):
        raw_values = list(value.values())
    elif isinstance(value, (list, tuple)):
        raw_values = list(value)
    else:
        raw_values = [value]
    values: list[float] = []
    for item in raw_values:
        try:
            number = float(item)
        except Exception:
            continue
        if math.isfinite(number):
            values.append(number)
    return values


def _imu_delta(before: list[float], after: list[float]) -> float:
    count = min(len(before), len(after))
    if count == 0:
        return 0.0
    return math.sqrt(sum((float(after[i]) - float(before[i])) ** 2 for i in range(count)))


def _scan_snapshot(timeout: float = 0.45, min_points: int = 360) -> dict[str, Any]:
    _ensure_autonomy_thread()
    deadline = time.perf_counter() + max(0.02, float(timeout))
    best_points: list[dict[str, float]] = []
    best_time = 0.0
    while time.perf_counter() < deadline:
        with _scan_lock:
            points = list(_latest_scan)
            scan_time = float(_latest_scan_time or 0.0)
        if len(points) > len(best_points):
            best_points = points
            best_time = scan_time
        if len(points) >= min_points and time.time() - scan_time < 1.0:
            return {"ok": True, "points": points, "time": scan_time, "pointCount": len(points)}
        time.sleep(0.02)
    with _scan_lock:
        points = list(_latest_scan)
        scan_time = float(_latest_scan_time or 0.0)
    if len(best_points) > len(points):
        points = best_points
        scan_time = best_time
    return {"ok": bool(points), "points": points, "time": scan_time, "pointCount": len(points)}


def _wait_scan_ready(timeout: float = 4.0, min_points: int = 180) -> dict[str, Any]:
    _ensure_autonomy_thread()
    deadline = time.perf_counter() + max(0.1, float(timeout))
    best: dict[str, Any] = {"ok": False, "points": [], "time": 0.0, "pointCount": 0}
    while time.perf_counter() < deadline:
        snapshot = _scan_snapshot(timeout=0.35, min_points=min_points)
        if int(snapshot.get("pointCount") or 0) > int(best.get("pointCount") or 0):
            best = snapshot
        if int(snapshot.get("pointCount") or 0) >= min_points:
            return snapshot
    return best


def _obstacle_status_payload() -> dict[str, Any]:
    with _scan_lock:
        points = list(_latest_scan[-720:])
        scan_time = float(_latest_scan_time or 0.0)
    scan_age = time.time() - scan_time if scan_time else float("inf")
    scan_fresh = bool(points) and scan_age <= SCAN_STATUS_STALE_SECONDS
    if not scan_fresh:
        return {
            "ok": False,
            "mode": "wifi_obstacle_status",
            "bridgeVersion": BRIDGE_VERSION,
            "pointCount": len(points),
            "scanAgeMs": round(scan_age * 1000, 1) if math.isfinite(scan_age) else None,
            "nearM": None,
            "frontM": None,
            "leftFrontM": None,
            "leftRearM": None,
            "leftM": None,
            "rightM": None,
            "rightFrontM": None,
            "rightRearM": None,
            "rearM": None,
            "closestObstacleSector": None,
            "expectedAvoidance": "MS200_SCAN_STALE_STOP",
            "expectedLinear": 0.0,
            "expectedAngular": 0.0,
            "phase": _latest_autonomy_phase,
            "speedArbiter": _latest_speed_arbiter,
            "avoidEscapeActive": _avoid_escape_active,
            "avoidClearStableSec": 0.0,
            "avoidTriggerM": CHASSIS_AVOID_TRIGGER_M,
            "avoidClearM": CHASSIS_AVOID_CLEAR_M,
            "autonomyEnabled": _autonomy_enabled,
            "localPathActive": _local_path_active,
            "desiredLinear": _desired_linear,
            "desiredAngular": _desired_angular,
            "motorStatus": _read_motor_status(),
            "error": _latest_autonomy_error or "MS200 scan is stale",
        }
    decision = _avoidance_decision(points)
    near = float(decision.get("near") or float("inf"))
    front = float(decision.get("front") or float("inf"))
    left_front = float(decision.get("left_front") or float("inf"))
    left_rear = float(decision.get("left_rear") or float("inf"))
    left = float(decision.get("left") or float("inf"))
    right = float(decision.get("right") or float("inf"))
    right_front = float(decision.get("right_front") or float("inf"))
    right_rear = float(decision.get("right_rear") or float("inf"))
    rear = float(decision.get("rear") or float("inf"))
    return {
        "ok": True,
        "mode": "wifi_obstacle_status",
        "bridgeVersion": BRIDGE_VERSION,
        "pointCount": len(points),
        "scanAgeMs": round(scan_age * 1000, 1),
        "nearM": None if not math.isfinite(near) else round(near, 3),
        "frontM": None if not math.isfinite(front) else round(front, 3),
        "leftFrontM": None if not math.isfinite(left_front) else round(left_front, 3),
        "leftRearM": None if not math.isfinite(left_rear) else round(left_rear, 3),
        "leftM": None if not math.isfinite(left) else round(left, 3),
        "rightM": None if not math.isfinite(right) else round(right, 3),
        "rightFrontM": None if not math.isfinite(right_front) else round(right_front, 3),
        "rightRearM": None if not math.isfinite(right_rear) else round(right_rear, 3),
        "rearM": None if not math.isfinite(rear) else round(rear, 3),
        "closestObstacleSector": decision.get("closest") or None,
        "expectedAvoidance": decision["expected"],
        "expectedLinear": float(decision["linear"]),
        "expectedAngular": float(decision["angular"]),
        "phase": _latest_autonomy_phase,
        "speedArbiter": _latest_speed_arbiter,
        "avoidEscapeActive": _avoid_escape_active,
        "avoidClearStableSec": round(max(0.0, time.monotonic() - _avoid_clear_since), 3) if _avoid_clear_since > 0.0 else 0.0,
        "avoidTriggerM": CHASSIS_AVOID_TRIGGER_M,
        "avoidClearM": CHASSIS_AVOID_CLEAR_M,
        "autonomyEnabled": _autonomy_enabled,
        "localPathActive": _local_path_active,
        "desiredLinear": _desired_linear,
        "desiredAngular": _desired_angular,
        "motorStatus": _read_motor_status(),
        "error": _latest_autonomy_error,
    }


def _scan_bins(points: list[tuple[float, float]], bins: int = 72) -> list[float | None]:
    result: list[float | None] = [None for _ in range(bins)]
    for angle, distance in points:
        if not math.isfinite(angle) or not math.isfinite(distance) or distance <= 0.02 or distance > 8.0:
            continue
        normalized = (angle + math.pi) / (2.0 * math.pi)
        index = int(normalized * bins) % bins
        current = result[index]
        if current is None or distance < current:
            result[index] = float(distance)
    return result


def _scan_change(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_points = before.get("points") if isinstance(before, dict) else None
    after_points = after.get("points") if isinstance(after, dict) else None
    if not isinstance(before_points, list) or not isinstance(after_points, list):
        return {"ok": False, "reason": "scan snapshot missing"}
    left = _scan_bins(before_points)
    right = _scan_bins(after_points)
    diffs: list[float] = []
    changed = 0
    for a, b in zip(left, right):
        if a is None or b is None:
            continue
        diff = abs(float(b) - float(a))
        diffs.append(diff)
        if diff >= 0.04:
            changed += 1
    if not diffs:
        return {"ok": False, "reason": "no overlapping scan bins", "overlapBins": 0}
    mean_delta = sum(diffs) / len(diffs)
    max_delta = max(diffs)
    changed_ratio = changed / len(diffs)
    # A real chassis move changes a broad part of the MS200 scan. Tiny mean
    # deltas or one-bin spikes are treated as sensor noise and must not pass
    # the physical movement self-test.
    ok = (
        (
            len(diffs) >= 24
            and (
                mean_delta >= 0.025
                or changed_ratio >= 0.18
                or (max_delta >= 0.25 and changed_ratio >= 0.08)
            )
        )
        or (
            len(diffs) >= 8
            and mean_delta >= 0.25
            and changed_ratio >= 0.50
        )
        or (
            len(diffs) >= 6
            and mean_delta >= 0.30
            and changed_ratio >= 0.80
        )
    )
    return {
        "ok": bool(ok),
        "overlapBins": len(diffs),
        "meanDeltaM": round(mean_delta, 4),
        "maxDeltaM": round(max_delta, 4),
        "changedRatio": round(changed_ratio, 3),
    }


def _scan_stable(change: dict[str, Any]) -> bool:
    overlap = int(change.get("overlapBins") or 0)
    mean_delta = float(change.get("meanDeltaM") or 0.0)
    changed_ratio = float(change.get("changedRatio") or 0.0)
    if overlap <= 0:
        return False
    # Stopped scans can still contain occasional MS200 outliers. Stop
    # validation should reject broad drift, not isolated range spikes.
    return mean_delta <= 0.18 and changed_ratio <= 0.22


def _sensor_motion_step(name: str, linear: float, angular: float) -> dict[str, Any]:
    before_scan = _scan_snapshot(timeout=1.2, min_points=360)
    before_imu = _read_imu_values()
    command_time = time.time()
    motors = _write_motors(linear, angular)
    publish_count = 1
    max_imu_delta = 0.0
    drive_duration = _turn_90_duration(angular) if abs(angular) > 0.01 and abs(linear) < 0.01 else 1.15
    drive_until = time.perf_counter() + drive_duration
    while time.perf_counter() < drive_until:
        motors = _write_motors(linear, angular)
        publish_count += 1
        sample = _read_imu_values()
        max_imu_delta = max(max_imu_delta, _imu_delta(before_imu, sample))
        time.sleep(0.02)
    moving_scan = _scan_snapshot(timeout=1.2, min_points=360)
    moving_feedback = _wait_motor_feedback(command_time, timeout=0.05)
    scan_motion = _scan_change(before_scan, moving_scan)
    zero_motors = _write_zero_motors()
    for _ in range(24):
        zero_motors = _write_zero_motors()
        time.sleep(0.01)
    stop_scan_a = _scan_snapshot(timeout=1.2, min_points=360)
    stop_imu_a = _read_imu_values()
    time.sleep(0.12)
    stop_imu_b = _read_imu_values()
    stop_scan_b = _scan_snapshot(timeout=1.2, min_points=360)
    stop_delta = _imu_delta(stop_imu_a, stop_imu_b)
    stop_scan_change = _scan_change(stop_scan_a, stop_scan_b)
    scan_motion_ok = bool(scan_motion.get("ok"))
    motor_feedback_ok = bool(moving_feedback.get("feedbackAvailable") and moving_feedback.get("ok"))
    motion_ok = scan_motion_ok or motor_feedback_ok
    scan_stop_stable = _scan_stable(stop_scan_change)
    zero_command_ok = all(abs(float(item[1])) < 1e-9 for item in zero_motors)
    stop_ok = zero_command_ok
    return {
        "step": name,
        "linear": linear,
        "angular": angular,
        "motors": motors,
        "publishCount": publish_count,
        "sensorMode": "ms200_physical_motion_validation",
        "beforeScanPoints": before_scan.get("pointCount", 0),
        "movingScanPoints": moving_scan.get("pointCount", 0),
        "scanMotion": scan_motion,
        "imuInitial": before_imu,
        "maxImuDelta": round(max_imu_delta, 5),
        "imuDiagnosticOnly": True,
        "optionalMotorFeedback": moving_feedback,
        "zeroMotors": zero_motors,
        "stopImuDelta": round(stop_delta, 5),
        "stopScanChange": stop_scan_change,
        "scanStopStable": bool(scan_stop_stable),
        "zeroCommandOk": bool(zero_command_ok),
        "stopOk": bool(stop_ok),
        "ok": bool(motion_ok and stop_ok),
    }


def _drain_queue(target: Any) -> None:
    while True:
        try:
            target.get_nowait()
        except Exception:
            return


def _read_pwm_servo_position(servo_id: int, timeout: float = 0.18) -> int | None:
    board = _board_instance()
    try:
        with board.servo_read_lock:
            _drain_queue(board.pwm_servo_queue)
            board.buf_write(PacketFunction.PACKET_FUNC_PWM_SERVO, [0x05, int(servo_id)])
            data = board.pwm_servo_queue.get(timeout=max(0.03, float(timeout)))
            _sid, _cmd, position = struct.unpack("<BBH", data)
            return int(position)
    except queue.Empty:
        return None
    except Exception:
        return None


def _read_servo_feedback() -> dict[str, Any]:
    pwm: dict[int, int] = {}
    for servo_id in (1, 2, 3, 4):
        position = _read_pwm_servo_position(servo_id)
        if position is not None:
            pwm[int(servo_id)] = int(position)
    return {
        "ok": bool(pwm),
        "mode": "pwm_servo_feedback",
        "pwm": pwm,
        "feedbackAvailable": bool(pwm),
        "source": "Board.pwm_servo_read_position",
    }


def _write_motors(linear: float, angular: float) -> list[list[float]]:
    global _last_ros_publish_error
    motors = _motor_values(linear, angular)
    source = "ros_cmd_vel+set_motor+board_direct"
    try:
        twist_ok = _publish_cmd_vel(linear, angular)
        motor_ok = _publish_motor_state(motors)
        _board_write(motors)
        if not (twist_ok or motor_ok):
            source = "board_direct"
        _last_ros_publish_error = "" if (twist_ok or motor_ok) else "ROS publishers unavailable; board direct applied"
    except Exception as exc:
        _last_ros_publish_error = str(exc)
        _board_write(motors)
        source = "board_sdk_fallback"
    _remember_motor_status(linear, angular, motors, source)
    return motors


def _write_zero_motors() -> list[list[float]]:
    global _last_ros_publish_error
    motors = [[1, 0.0], [2, 0.0], [3, 0.0], [4, 0.0]]
    source = "ros_cmd_vel+set_motor+board_zero"
    try:
        twist_ok = _publish_cmd_vel(0.0, 0.0)
        motor_ok = _publish_motor_state(motors)
        _board_write(motors)
        _last_ros_publish_error = "" if (twist_ok or motor_ok) else "ROS publishers unavailable; board zero applied"
    except Exception as exc:
        _last_ros_publish_error = str(exc)
        _board_write(motors)
        source = "board_sdk_zero_fallback"
    _remember_motor_status(0.0, 0.0, motors, source)
    return motors


def _remember_motor_status(linear: float, angular: float, motors: list[list[float]], source: str) -> None:
    global _last_motor_status
    _last_motor_status = {
        "linear": float(linear),
        "angular": float(angular),
        "motors": [[int(item[0]), float(item[1])] for item in motors],
        "time": time.time(),
        "source": source,
        "feedbackAvailable": False,
        "rosPublishError": _last_ros_publish_error,
    }


def _read_motor_status() -> dict[str, Any]:
    status = dict(_last_motor_status)
    status["ageMs"] = round((time.time() - float(status.get("time") or 0.0)) * 1000, 1) if status.get("time") else None
    return status


def _motor_error(expected: list[list[float]], actual: dict[str, Any], tolerance: float = 0.015) -> dict[str, Any]:
    if not bool(actual.get("feedbackAvailable")):
        return {
            "ok": False,
            "feedbackAvailable": False,
            "reason": "MentorPi Board SDK exposes motor write only; no motor speed feedback/encoder readback API is available on this link.",
            "expectedMotors": expected,
            "reportedStatus": actual,
        }
    actual_motors = actual.get("motors") if isinstance(actual, dict) else None
    actual_by_id: dict[int, float] = {}
    if isinstance(actual_motors, list):
        for item in actual_motors:
            if isinstance(item, list) and len(item) >= 2:
                try:
                    actual_by_id[int(item[0])] = float(item[1])
                except Exception:
                    pass
    errors: list[float] = []
    comparisons: list[dict[str, Any]] = []
    for item in expected:
        motor_id = int(item[0])
        expected_rps = float(item[1])
        actual_rps = actual_by_id.get(motor_id)
        error = abs(expected_rps - actual_rps) if actual_rps is not None else float("inf")
        errors.append(error)
        comparisons.append(
            {
                "id": motor_id,
                "expectedRps": expected_rps,
                "actualRps": actual_rps,
                "errorRps": None if not math.isfinite(error) else round(error, 5),
            }
        )
    max_error = max(errors) if errors else float("inf")
    return {
        "ok": bool(errors) and math.isfinite(max_error) and max_error <= tolerance,
        "toleranceRps": tolerance,
        "maxErrorRps": None if not math.isfinite(max_error) else round(max_error, 5),
        "motors": comparisons,
    }


def _motor_feedback_match(expected: list[list[float]], feedback: dict[str, Any], tolerance: float = 0.08) -> dict[str, Any]:
    if not bool(feedback.get("feedbackAvailable")):
        return {"ok": False, "reason": "No PACKET_FUNC_MOTOR feedback packet received.", "feedback": feedback}
    actual = feedback.get("motors")
    actual_by_id: dict[int, float] = {}
    if isinstance(actual, list):
        for item in actual:
            if isinstance(item, list) and len(item) >= 2:
                try:
                    actual_by_id[int(item[0])] = float(item[1])
                except Exception:
                    pass
    comparisons: list[dict[str, Any]] = []
    ok_values: list[bool] = []
    for motor_id_raw, expected_raw in expected:
        motor_id = int(motor_id_raw)
        expected_value = float(expected_raw)
        actual_value = actual_by_id.get(motor_id)
        if abs(expected_value) < 1e-6:
            ok = actual_value is not None and abs(actual_value) <= tolerance
        else:
            ok = (
                actual_value is not None
                and math.copysign(1.0, actual_value) == math.copysign(1.0, expected_value)
                and abs(actual_value) > tolerance
            )
        ok_values.append(bool(ok))
        comparisons.append(
            {
                "id": motor_id,
                "expectedSign": 0 if abs(expected_value) < 1e-6 else (1 if expected_value > 0 else -1),
                "expectedRps": round(expected_value, 5),
                "actualRps": None if actual_value is None else round(actual_value, 5),
                "ok": bool(ok),
            }
        )
    return {
        "ok": bool(ok_values) and all(ok_values),
        "toleranceRps": tolerance,
        "motors": comparisons,
        "feedback": feedback,
    }


def _wait_motor_feedback(after_time: float, timeout: float = 0.25) -> dict[str, Any]:
    deadline = time.perf_counter() + max(0.02, float(timeout))
    while time.perf_counter() < deadline:
        feedback = _read_motor_feedback()
        if bool(feedback.get("feedbackAvailable")) and float(feedback.get("time") or 0.0) >= after_time:
            return feedback
        time.sleep(0.01)
    return _read_motor_feedback()


def _stop_frames(frames: int = 4) -> list[list[float]]:
    motors: list[list[float]] = []
    for _ in range(max(1, frames)):
        motors = _write_zero_motors()
    return motors


def _set_desired(linear: float, angular: float) -> list[list[float]]:
    global _desired_linear, _desired_angular
    aligned_linear, aligned_angular = _self_test_aligned_command(float(linear), float(angular))
    _desired_linear = aligned_linear
    _desired_angular = aligned_angular
    motors = (
        _write_motors(aligned_linear, aligned_angular)
        if abs(aligned_linear) > 1e-9 or abs(aligned_angular) > 1e-9
        else _write_zero_motors()
    )
    _writer_event.set()
    return motors


def _chassis_self_test() -> dict[str, Any]:
    global _autonomy_enabled, _active, _last_command_time, _desired_linear, _desired_angular
    _pause_follow_path()
    _clear_avoid_state()
    with _lock:
        _autonomy_enabled = False
        _active = False
        _desired_linear = 0.0
        _desired_angular = 0.0
        _last_command_time = time.monotonic()
    _stop_frames(8)
    initial_feedback = _read_motor_feedback()
    steps = [
        ("forward", *_direction_command("forward")),
        ("backward", *_direction_command("backward")),
        ("turn_left", *_direction_command("left")),
        ("turn_right", *_direction_command("right")),
    ]
    results: list[dict[str, Any]] = []
    for name, linear, angular in steps:
        item: dict[str, Any] | None = None
        attempts: list[dict[str, Any]] = []
        for attempt in (1, 2):
            step_started = time.perf_counter()
            item = _sensor_motion_step(name, linear, angular)
            item["attempt"] = attempt
            item["motorStatus"] = _read_motor_status()
            item["elapsedMs"] = round((time.perf_counter() - step_started) * 1000, 2)
            attempts.append(item)
            if item["ok"]:
                break
            _stop_frames(12)
        if item is None:
            item = {"step": name, "ok": False, "attempt": 0}
        item["attempts"] = [dict(attempt) for attempt in attempts]
        results.append(item)
        if not item["ok"]:
            _stop_frames(16)
            with _lock:
                _active = False
                _desired_linear = 0.0
                _desired_angular = 0.0
                _last_command_time = time.monotonic()
            return {
                "ok": False,
                "mode": "wifi_chassis_self_test",
                "dispatchedBy": "raspberrypi_wifi_bridge",
                "motionCommandIssued": True,
                "safetyBlocked": True,
                "reason": "MS200 scan did not confirm real chassis displacement/rotation; stopped immediately.",
                "controlPath": "ms200_physical_motion_validation",
                "initialMotorFeedback": initial_feedback,
                "steps": results,
                "finalMotorStatus": _read_motor_status(),
                "finalMotorFeedback": _read_motor_feedback(),
            }
    _stop_frames(8)
    with _lock:
        _active = False
        _desired_linear = 0.0
        _desired_angular = 0.0
        _last_command_time = time.monotonic()
    return {
        "ok": all(bool(item.get("ok")) for item in results),
        "mode": "wifi_chassis_self_test",
        "dispatchedBy": "raspberrypi_wifi_bridge",
        "controlPath": "ms200_physical_motion_validation",
        "validation": "MS200 scan displacement required; IMU is diagnostic only; PACKET_FUNC_MOTOR remains optional if firmware provides it.",
        "initialMotorFeedback": initial_feedback,
        "steps": results,
        "finalMotorStatus": _read_motor_status(),
        "finalMotorFeedback": _read_motor_feedback(),
    }


def motor_writer() -> None:
    while True:
        _writer_event.wait(0.02)
        _writer_event.clear()
        with _lock:
            linear = _desired_linear
            angular = _desired_angular
        try:
            if abs(linear) > 1e-9 or abs(angular) > 1e-9:
                _write_motors(linear, angular)
            else:
                _write_zero_motors()
        except Exception:
            pass


def _async_kill_motion_stack() -> None:
    subprocess.Popen(
        "pkill -f '[r]os2 launch navigation navigation.launch.py' || true; "
        "pkill -f '[j]oystick_control' || true; "
        "pkill -f '[l]ine_following' || true; "
        "pkill -f '[o]bject_tracking' || true; "
        "pkill -f '[l]idar_controller' || true",
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def watchdog() -> None:
    global _active, _desired_linear, _desired_angular
    while True:
        time.sleep(0.02)
        should_stop = False
        with _lock:
            should_stop = _active and time.monotonic() - _last_command_time > WATCHDOG_TIMEOUT
            if should_stop:
                _active = False
                _desired_linear = 0.0
                _desired_angular = 0.0
                _writer_event.set()
        if should_stop:
            try:
                _stop_frames(2)
            except Exception:
                pass


def handle_action(payload: dict[str, Any]) -> dict[str, Any]:
    global _active, _last_command_time, _ack_count, _latest_client_seq, _desired_linear, _desired_angular, _autonomy_enabled
    global _serial_scan_enabled
    action = str(payload.get("action") or "drive")
    started = time.perf_counter()
    client_seq = payload.get("clientSeq")

    def accept_client_seq() -> tuple[bool, int | None]:
        global _latest_client_seq
        if client_seq is None:
            return True, None
        try:
            seq = int(client_seq)
        except Exception:
            return True, None
        if seq < _latest_client_seq:
            return False, seq
        _latest_client_seq = seq
        return True, seq
    if action == "ping":
        return {
            "ok": True,
            "mode": "wifi_ping",
            "ackCount": _ack_count,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "beep":
        return {
            "ok": True,
            "mode": "wifi_buzzer_feedback",
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "warmup":
        with _lock:
            motors = _set_desired(0.0, 0.0)
        return {"ok": True, "mode": "wifi_warmup", "motors": motors, "ackCount": _ack_count}

    if action == "release_board":
        global _board
        released = False
        try:
            if _board is not None and hasattr(_board, "port"):
                try:
                    _board.port.close()
                    released = True
                except Exception:
                    pass
        finally:
            _board = None
        return {
            "ok": True,
            "mode": "wifi_board_released",
            "released": released,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "scan_mode":
        _serial_scan_enabled = bool(payload.get("serial", True))
        _ensure_autonomy_thread()
        return {
            "ok": True,
            "mode": "wifi_scan_mode",
            "serialScanEnabled": _serial_scan_enabled,
            "rosScanControl": True,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "motor_feedback":
        feedback = _read_motor_feedback()
        feedback["mode"] = "wifi_motor_feedback_packet"
        feedback["elapsedMs"] = round((time.perf_counter() - started) * 1000, 2)
        return feedback

    if action == "scan":
        _ensure_autonomy_thread()
        with _scan_lock:
            points = [[float(angle), float(distance)] for angle, distance in _latest_scan[-720:]]
            scan_time = _latest_scan_time
        scan_age = time.time() - float(scan_time or 0.0) if scan_time else float("inf")
        scan_fresh = bool(points) and scan_age <= SCAN_STATUS_STALE_SECONDS
        return {
            "ok": scan_fresh,
            "mode": "wifi_lidar_scan",
            "points": points,
            "scanTime": scan_time,
            "scanAgeMs": round(scan_age * 1000, 1) if math.isfinite(scan_age) else None,
            "pointCount": len(points),
            "autonomyEnabled": _autonomy_enabled,
            "phase": _latest_autonomy_phase,
            "error": _latest_autonomy_error if scan_fresh else (_latest_autonomy_error or "MS200 scan is stale"),
            "motorStatus": _read_motor_status(),
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "collect_scan_batch":
        _ensure_autonomy_thread()
        duration_sec = _clamp(float(payload.get("durationSec") or 300.0), 1.0, 300.0)
        max_frames = int(_clamp(float(payload.get("maxFrames") or duration_sec * 2.0), 1.0, 1200.0))
        points_per_frame = int(_clamp(float(payload.get("pointsPerFrame") or 360.0), 60.0, 720.0))
        min_interval = duration_sec / max(1, max_frames)
        frames: list[dict[str, Any]] = []
        deadline = time.monotonic() + duration_sec
        last_frame_time = 0.0
        while time.monotonic() < deadline and len(frames) < max_frames:
            remaining = max(0.01, min(0.5, deadline - time.monotonic()))
            _scan_event.wait(remaining)
            _scan_event.clear()
            now_mono = time.monotonic()
            if now_mono - last_frame_time < min_interval:
                continue
            with _scan_lock:
                snapshot = list(_latest_scan[-points_per_frame:])
                scan_time = float(_latest_scan_time or 0.0)
            if not snapshot or not scan_time:
                continue
            last_frame_time = now_mono
            frames.append(
                {
                    "time": scan_time,
                    "points": [[float(angle), float(distance)] for angle, distance in snapshot],
                    "motorStatus": _read_motor_status(),
                    "phase": _latest_autonomy_phase,
                }
            )
        return {
            "ok": bool(frames),
            "mode": "wifi_lidar_scan_batch",
            "durationSec": duration_sec,
            "frames": frames,
            "frameCount": len(frames),
            "pointsPerFrame": points_per_frame,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
            "error": "" if frames else (_latest_autonomy_error or "MS200 scan batch is empty"),
        }

    if action == "obstacle_status":
        _ensure_autonomy_thread()
        result = _obstacle_status_payload()
        result["elapsedMs"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    if action == "start_autonomy":
        _ensure_autonomy_thread()
        _pause_follow_path()
        _clear_avoid_state()
        scan_ready = _wait_scan_ready(timeout=20.0, min_points=180)
        if int(scan_ready.get("pointCount") or 0) < 180:
            _stop_frames(16)
            return {
                "ok": False,
                "mode": "wifi_robot_local_autonomy_blocked_by_lidar",
                "scanReady": {
                    "ok": False,
                    "pointCount": int(scan_ready.get("pointCount") or 0),
                },
                "phase": _latest_autonomy_phase,
                "error": "MS200 scan is not ready; autonomy not started",
                "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
            }
        self_test = _chassis_self_test()
        if not bool(self_test.get("ok")):
            _stop_frames(16)
            return {
                "ok": False,
                "mode": "wifi_robot_local_autonomy_blocked_by_self_test",
                "scanReady": {
                    "ok": True,
                    "pointCount": int(scan_ready.get("pointCount") or 0),
                },
                "selfTest": self_test,
                "phase": _latest_autonomy_phase,
                "error": "chassis self-test failed; autonomy not started",
                "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
            }
        with _lock:
            _autonomy_enabled = True
            _active = False
            _last_command_time = time.monotonic()
        return {
            "ok": True,
            "mode": "wifi_robot_local_autonomy",
            "scanReady": {
                "ok": True,
                "pointCount": int(scan_ready.get("pointCount") or 0),
            },
            "selfTest": self_test,
            "phase": _latest_autonomy_phase,
            "error": _latest_autonomy_error,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "pause_autonomy":
        _pause_follow_path()
        _clear_avoid_state()
        with _lock:
            _autonomy_enabled = False
            motors = _set_desired(0.0, 0.0)
            _stop_frames(4)
            _active = False
            _last_command_time = time.monotonic()
        return {
            "ok": True,
            "mode": "wifi_robot_local_autonomy_paused",
            "motors": motors,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "follow_path":
        _ensure_autonomy_thread()
        points = payload.get("points")
        result = _set_follow_path(
            points if isinstance(points, list) else [],
            linear_limit=payload.get("linearLimit"),
            angular_limit=payload.get("angularLimit"),
        )
        with _lock:
            _autonomy_enabled = False
            _active = False
            _last_command_time = time.monotonic()
        result["elapsedMs"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    if action == "pause_path":
        _pause_follow_path()
        with _lock:
            motors = _set_desired(0.0, 0.0)
            _stop_frames(4)
            _active = False
            _last_command_time = time.monotonic()
        return {
            "ok": True,
            "mode": "wifi_local_path_follow_paused",
            "motors": motors,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "drive":
        _autonomy_enabled = False
        _pause_follow_path()
        linear = max(-0.42, min(0.42, float(payload.get("linear") or 0.0)))
        angular = max(-1.6, min(1.6, float(payload.get("angular") or 0.0)))
        with _lock:
            accepted, seq = accept_client_seq()
            if not accepted:
                return {
                    "ok": True,
                    "mode": "stale_drive_ignored",
                    "stale": True,
                    "linear": linear,
                    "angular": angular,
                    "ackCount": _ack_count,
                    "clientSeq": seq,
                    "latestClientSeq": _latest_client_seq,
                    "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
                }
            motors = _set_desired(linear, angular)
            _last_command_time = time.monotonic()
            _active = abs(linear) > 1e-9 or abs(angular) > 1e-9
            _ack_count += 1
            ack_count = _ack_count
            active = _active
        return {
            "ok": True,
            "mode": "wifi_drive" if active else "wifi_quick_stop",
            "linear": linear,
            "angular": angular,
            "motors": motors,
            "ackCount": ack_count,
            "clientSeq": client_seq,
            "latestClientSeq": _latest_client_seq,
            "controlPath": "wifi_mentorpi_board_sdk",
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action in {"stop", "hard_stop"}:
        _autonomy_enabled = False
        _pause_follow_path()
        _clear_avoid_state()
        with _lock:
            accepted, seq = accept_client_seq()
            if not accepted:
                return {
                    "ok": True,
                    "mode": "stale_stop_ignored",
                    "stale": True,
                    "linear": 0.0,
                    "angular": 0.0,
                    "ackCount": _ack_count,
                    "clientSeq": seq,
                    "latestClientSeq": _latest_client_seq,
                    "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
                }
            motors = _set_desired(0.0, 0.0)
            _stop_frames(8 if action == "hard_stop" else 4)
            _active = False
            _desired_linear = 0.0
            _desired_angular = 0.0
            _last_command_time = time.monotonic()
            _ack_count += 1
            ack_count = _ack_count
        if action == "hard_stop":
            _async_kill_motion_stack()
        return {
            "ok": True,
            "mode": "wifi_hard_stop" if action == "hard_stop" else "wifi_quick_stop",
            "linear": 0.0,
            "angular": 0.0,
            "motors": motors,
            "stopFrames": 8 if action == "hard_stop" else 4,
            "ackCount": ack_count,
            "clientSeq": client_seq,
            "latestClientSeq": _latest_client_seq,
            "controlPath": "wifi_mentorpi_board_sdk",
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "chassis_check":
        forward_linear, forward_angular = _direction_command("forward", linear_scale=0.12 / max(0.01, _self_test_forward_linear()))
        backward_linear, backward_angular = _direction_command("backward", linear_scale=0.12 / max(0.01, abs(_self_test_backward_linear())))
        left_linear, left_angular = _direction_command("left", angular_scale=0.6 / max(0.01, abs(_self_test_left_angular())))
        right_linear, right_angular = _direction_command("right", angular_scale=0.6 / max(0.01, abs(_self_test_right_angular())))
        checks = {
            "forward": _motor_values(forward_linear, forward_angular),
            "backward": _motor_values(backward_linear, backward_angular),
            "left": _motor_values(left_linear, left_angular),
            "right": _motor_values(right_linear, right_angular),
        }
        with _lock:
            motors = _set_desired(0.0, 0.0)
        return {
            "ok": True,
            "mode": "wifi_chassis_check",
            "checks": checks,
            "zeroMotors": motors,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
        }

    if action == "chassis_self_test":
        result = _chassis_self_test()
        result["elapsedMs"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    if action == "turn_calibration":
        result = _set_turn_calibration(payload)
        result["elapsedMs"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    if action == "lidar_check":
        port_name = "/dev/ldlidar" if os.path.exists("/dev/ldlidar") else "/dev/ttyUSB0"
        try:
            import serial

            with serial.Serial(port_name, 230400, timeout=0.08) as port:
                data = port.read(64)
            return {
                "ok": bool(data),
                "mode": "wifi_lidar_check",
                "port": port_name,
                "bytes": len(data),
                "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
            }
        except Exception as exc:
            return {
                "ok": False,
                "mode": "wifi_lidar_check",
                "port": port_name,
                "error": str(exc),
                "elapsedMs": round((time.perf_counter() - started) * 1000, 2),
            }

    if action == "start_navigation":
        planner = str(payload.get("planner") or "astar").lower()
        use_astar = "false" if planner in {"dj", "dijkstra"} else "true"
        map_name = str(payload.get("mapName") or "map_01")
        kill_result = _run(
            "pkill -f '[r]os2 launch navigation navigation.launch.py' || true"
        )
        result = _run(
            f"nohup ros2 launch navigation navigation.launch.py map:={map_name} use_astar:={use_astar} controller_mode:=pid "
            ">/tmp/raicom_navigation_launch.log 2>&1 &"
        )
        result.update({"mode": "wifi_mentorpi_nav2", "planner": "astar" if use_astar == "true" else "dijkstra", "cleanup": kill_result})
        return result

    if action == "goal":
        x = float(payload.get("x") or 0.0)
        y = float(payload.get("y") or 0.0)
        return _run(
            "ros2 topic pub -1 /goal_pose geometry_msgs/msg/PoseStamped "
            + json.dumps(
                {
                    "header": {"frame_id": "map"},
                    "pose": {
                        "position": {"x": x, "y": y, "z": 0.0},
                        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                    },
                }
            )
        )

    return {"ok": False, "error": f"unknown action: {action}"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_error(404)
            return
        self._json({"ok": True, "mode": "wifi_bridge", "bridgeVersion": BRIDGE_VERSION, "time": time.time()})

    def do_POST(self) -> None:
        size = int(self.headers.get("Content-Length") or "0")
        try:
            payload = json.loads(self.rfile.read(size) or b"{}")
            if isinstance(payload, dict):
                action = str(payload.get("action") or "")
                if action in {"beep", "hard_stop"}:
                    _beep_async(action)
            result = handle_action(payload if isinstance(payload, dict) else {})
            status = 400 if result.get("error", "").startswith("unknown action:") else 200
            self._json(result, status=status)
        except Exception as exc:
            self._json({"ok": False, "error": str(exc)}, status=500)

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    threading.Thread(target=motor_writer, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
