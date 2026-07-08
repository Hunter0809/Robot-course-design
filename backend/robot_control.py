from __future__ import annotations

import base64
import heapq
import json
import math
import socket
import shlex
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from backend.config import SSH_HOST, SSH_PASSWORD, SSH_PORT, SSH_USERNAME, WIFI_CONTROL_URL


BASE_DIR = Path(__file__).resolve().parent.parent
ROBOT_RESULTS_ROOT = BASE_DIR / "results" / "robot_control"
REMOTE_MAP_DIR = "/home/ubuntu/ros2_ws/src/slam/maps"
REMOTE_MAP_NAME = "web_map"

_state_lock = threading.Lock()
_drive_lock = threading.Lock()
_wifi_bridge_deploy_lock = threading.Lock()
_latest_visuals: dict[str, dict[str, Any]] = {}
_drive_session: dict[str, Any] | None = None
_drive_client_seq_floor = 0
_robot_event_queue: deque[dict[str, Any]] = deque()
_mapping_session: dict[str, Any] = {"active": False, "frames": [], "lastFrameTime": 0.0, "startedAt": 0.0}
_navigation_planner: str | None = None
_latest_robot_distances: dict[str, Any] = {"ms200NearestM": None, "pointCount": 0, "phase": "IDLE"}
_wifi_bridge_start_running = False
TRANSIENT_SERIAL_ERROR = "device reports readiness to read but returned no data"
LIDAR_MIN_DISTANCE_M = 0.02
LIDAR_MAX_OBSTACLE_DISTANCE_M = 11.0
DEFAULT_LINEAR_LIMIT = 0.14
DEFAULT_ANGULAR_LIMIT = 0.95
_speed_limits = {"linear": DEFAULT_LINEAR_LIMIT, "angular": DEFAULT_ANGULAR_LIMIT}
_turn_calibration = {
    "turnAngular": 2.80,
    "leftGain": 1.00,
    "rightGain": 4.15 / 2.80,
}

def _normalize_planner(planner: str | None) -> str:
    value = str(planner or "astar").strip().lower()
    if value in {"dj", "dijkstra", "djk"}:
        return "dijkstra"
    return "astar"


def set_speed_limits(linear: float | None = None, angular: float | None = None) -> dict[str, Any]:
    with _state_lock:
        if linear is not None:
            _speed_limits["linear"] = max(0.04, min(DEFAULT_LINEAR_LIMIT, float(linear)))
        if angular is not None:
            _speed_limits["angular"] = max(0.20, min(1.60, float(angular)))
        return {"ok": True, "mode": "speed_limits", **_speed_limits}


def get_speed_limits() -> dict[str, Any]:
    with _state_lock:
        return {"ok": True, "mode": "speed_limits", **_speed_limits}


def set_turn_calibration(
    turn_angular: float | None = None,
    left_gain: float | None = None,
    right_gain: float | None = None,
) -> dict[str, Any]:
    with _state_lock:
        if turn_angular is not None:
            _turn_calibration["turnAngular"] = max(1.20, min(4.20, float(turn_angular)))
        if left_gain is not None:
            _turn_calibration["leftGain"] = max(0.60, min(1.80, float(left_gain)))
        if right_gain is not None:
            _turn_calibration["rightGain"] = max(0.60, min(1.90, float(right_gain)))
        payload = dict(_turn_calibration)
    try:
        remote = _wifi_control("turn_calibration", payload, timeout=0.8, allow_error=True)
    except Exception as exc:
        remote = {"ok": False, "error": str(exc)}
    return {"ok": bool(remote.get("ok", True)), "mode": "turn_calibration", **payload, "remote": remote}


def get_turn_calibration() -> dict[str, Any]:
    with _state_lock:
        payload = dict(_turn_calibration)
    return {"ok": True, "mode": "turn_calibration", **payload}


def _apply_speed_limits(linear: float, angular: float) -> tuple[float, float]:
    with _state_lock:
        linear_limit = float(_speed_limits["linear"])
        angular_limit = float(_speed_limits["angular"])
    return (
        max(-linear_limit, min(linear_limit, float(linear))),
        max(-angular_limit, min(angular_limit, float(angular))),
    )


def _wifi_control(
    action: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 0.35,
    allow_error: bool = False,
) -> dict[str, Any]:
    body = dict(payload or {})
    body["action"] = action
    data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        WIFI_CONTROL_URL.rstrip("/") + "/control",
        data=data,
        headers={"Content-Type": "application/json", "Connection": "close"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"WiFi control bridge unavailable at {WIFI_CONTROL_URL}: {exc}") from exc
    result = json.loads(raw) if raw else {}
    if not isinstance(result, dict):
        raise RuntimeError("WiFi control bridge returned non-object response")
    if result.get("ok") is False and not allow_error:
        raise RuntimeError(str(result.get("error") or result))
    return result


def wifi_bridge_health(timeout: float = 0.25) -> bool:
    try:
        with urllib.request.urlopen(WIFI_CONTROL_URL.rstrip("/") + "/health", timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def ensure_wifi_bridge_running(force: bool = False) -> dict[str, Any]:
    if not force and wifi_bridge_health(timeout=0.25):
        return {"ok": True, "mode": "wifi_bridge_ready", "url": WIFI_CONTROL_URL}

    with _wifi_bridge_deploy_lock:
        if not force and wifi_bridge_health(timeout=0.25):
            return {"ok": True, "mode": "wifi_bridge_ready", "url": WIFI_CONTROL_URL}

        script_path = BASE_DIR / "rpi_wifi_bridge" / "mentorpi_wifi_bridge.py"
        if not script_path.is_file():
            raise FileNotFoundError(f"WiFi bridge script not found: {script_path}")
        script_bytes = script_path.read_bytes()
        expected_size = len(script_bytes)

        client = _ssh_client()
        try:
            sftp = client.open_sftp()
            try:
                try:
                    sftp.mkdir("/home/pi/raicom")
                except OSError:
                    pass
                remote_tmp = "/home/pi/raicom/mentorpi_wifi_bridge.py.tmp"
                remote_final = "/home/pi/raicom/mentorpi_wifi_bridge.py"
                last_error: Exception | None = None
                for _ in range(3):
                    try:
                        with sftp.file(remote_tmp, "wb") as handle:
                            handle.write(script_bytes)
                            handle.flush()
                        if sftp.stat(remote_tmp).st_size != expected_size:
                            raise RuntimeError(f"remote bridge upload size mismatch: {sftp.stat(remote_tmp).st_size} != {expected_size}")
                        try:
                            sftp.posix_rename(remote_tmp, remote_final)
                        except Exception:
                            try:
                                sftp.remove(remote_final)
                            except OSError:
                                pass
                            sftp.rename(remote_tmp, remote_final)
                        if sftp.stat(remote_final).st_size != expected_size:
                            raise RuntimeError(f"remote bridge final size mismatch: {sftp.stat(remote_final).st_size} != {expected_size}")
                        break
                    except Exception as exc:
                        last_error = exc
                        time.sleep(0.2)
                else:
                    raise RuntimeError(f"upload WiFi bridge script failed: {last_error}")
            finally:
                sftp.close()

            start_script = """#!/bin/bash
set -e
docker start MentorPi >/dev/null 2>&1 || true
for i in $(seq 1 20); do
    docker inspect -f '{{.State.Running}}' MentorPi 2>/dev/null | grep -q true && break
    sleep 0.5
done
if ! docker exec MentorPi true >/dev/null 2>&1; then
    docker restart MentorPi >/dev/null
    for i in $(seq 1 30); do
        docker inspect -f '{{.State.Running}}' MentorPi 2>/dev/null | grep -q true && break
        sleep 0.5
    done
fi
docker cp /home/pi/raicom/mentorpi_wifi_bridge.py MentorPi:/tmp/mentorpi_wifi_bridge.py
docker exec MentorPi bash -lc "pkill -9 -f '[m]entorpi_wifi_bridge.py' || true" || true
docker exec MentorPi bash -lc "pkill -9 -f '[l]idar_serial_loop' || true; pkill -f '[l]dlidar_stl_ros2_node' || true" || true
docker exec MentorPi bash -lc "pkill -f '[r]os2 launch ros_robot_controller' || true; pkill -f '[r]os_robot_controller/ros_robot_controller' || true" || true
docker exec MentorPi bash -lc "pkill -f '[j]oystick_control' || true; pkill -f '[l]ine_following' || true; pkill -f '[o]bject_tracking' || true; pkill -f '[l]idar_controller' || true; pkill -f '[o]radar_scan' || true" || true
docker exec -d MentorPi bash -lc "source /home/ubuntu/ros2_ws/.typerc >/dev/null 2>&1 || true; source /opt/ros/humble/setup.bash >/dev/null 2>&1; source /home/ubuntu/ros2_ws/install/local_setup.bash >/dev/null 2>&1; source /home/ubuntu/third_party_ros2/third_party_ws/install/local_setup.bash >/dev/null 2>&1; python3 /tmp/mentorpi_wifi_bridge.py >/tmp/raicom_wifi_bridge.log 2>&1"
"""

            service = """[Unit]
Description=RAICOM MentorPi WiFi Bridge
After=docker.service network-online.target
Wants=network-online.target
Requires=docker.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/bash /home/pi/raicom/start_wifi_bridge.sh
ExecStop=/bin/bash -lc 'docker exec MentorPi bash -lc "pkill -f [m]entorpi_wifi_bridge.py || true; pkill -f [l]idar_serial_loop || true" || true'

[Install]
WantedBy=multi-user.target
"""
            sftp = client.open_sftp()
            try:
                with sftp.file("/home/pi/raicom/start_wifi_bridge.sh", "w") as handle:
                    handle.write(start_script)
                with sftp.file("/tmp/raicom-wifi-bridge.service", "w") as handle:
                    handle.write(service)
            finally:
                sftp.close()

            commands = [
                "mkdir -p /home/pi/raicom",
                "chmod +x /home/pi/raicom/start_wifi_bridge.sh",
                f"printf '%s\\n' {shlex.quote(SSH_PASSWORD)} | sudo -S mv /tmp/raicom-wifi-bridge.service /etc/systemd/system/raicom-wifi-bridge.service",
                f"printf '%s\\n' {shlex.quote(SSH_PASSWORD)} | sudo -S systemctl daemon-reload",
                f"printf '%s\\n' {shlex.quote(SSH_PASSWORD)} | sudo -S systemctl enable raicom-wifi-bridge.service",
                f"printf '%s\\n' {shlex.quote(SSH_PASSWORD)} | sudo -S systemctl restart raicom-wifi-bridge.service",
            ]
            for command in commands:
                stdin, stdout, stderr = client.exec_command(command, timeout=20)
                stdin.close()
                code = stdout.channel.recv_exit_status()
                error = stderr.read().decode("utf-8", errors="replace").strip()
                if code != 0:
                    raise RuntimeError(error or f"remote command failed: {command}")
        finally:
            client.close()

        deadline = time.perf_counter() + 8.0
        while time.perf_counter() < deadline:
            if wifi_bridge_health(timeout=0.5):
                return {"ok": True, "mode": "wifi_bridge_deployed", "url": WIFI_CONTROL_URL}
            time.sleep(0.25)
        raise RuntimeError(f"WiFi bridge did not become ready at {WIFI_CONTROL_URL}")


def _request_wifi_bridge_start() -> None:
    global _wifi_bridge_start_running
    with _state_lock:
        if _wifi_bridge_start_running:
            return
        _wifi_bridge_start_running = True

    def worker() -> None:
        global _wifi_bridge_start_running
        try:
            ensure_wifi_bridge_running(force=False)
        except Exception as exc:
            with _state_lock:
                _latest_robot_distances.update({"time": time.time(), "error": f"WiFi bridge 自动启动失败：{exc}"})
        finally:
            with _state_lock:
                _wifi_bridge_start_running = False

    threading.Thread(target=worker, name="raicom-wifi-bridge-start", daemon=True).start()


def _nearest_scan_distance(points: list[Any]) -> float | None:
    values: list[float] = []
    for item in points:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            distance = float(item[1])
        except Exception:
            continue
        if math.isfinite(distance) and LIDAR_MIN_DISTANCE_M < distance < LIDAR_MAX_OBSTACLE_DISTANCE_M:
            values.append(distance)
    return min(values) if values else None


def _remember_robot_distances(points: list[Any], phase: str = "MS200_STREAM") -> dict[str, Any]:
    nearest = _nearest_scan_distance(points)
    payload = {
        "ms200NearestM": nearest,
        "pointCount": len(points),
        "phase": phase,
        "time": time.time(),
    }
    with _state_lock:
        _latest_robot_distances.update(payload)
    return payload


def _official_map_event(official_map: dict[str, Any] | None) -> dict[str, Any] | None:
    # Mapping is intentionally performed on the Windows host. The Raspberry Pi
    # only supplies sensor streams, so a remote /map must not replace the local
    # SLAM view shown by the frontend.
    return None


def _drain_drive_acks(session: dict[str, Any]) -> None:
    stdout = session.get("stdout")
    while stdout is not None:
        try:
            raw = stdout.readline()
        except socket.timeout:
            continue
        except Exception as exc:
            session["last_error"] = str(exc)
            return
        if raw == "":
            return
        try:
            ack = json.loads(raw.strip())
            session["last_ack"] = ack
            session["ack_count"] = int(session.get("ack_count") or 0) + 1
            cmd_id = ack.get("cmdId")
            if isinstance(cmd_id, int):
                ack_by_id = session.setdefault("acks_by_id", {})
                ack_by_id[cmd_id] = ack
                if len(ack_by_id) > 32:
                    oldest = sorted(ack_by_id)[:-32]
                    for key in oldest:
                        ack_by_id.pop(key, None)
        except Exception:
            session["last_ack_raw"] = raw.strip()


class LocalSlamState:
    def __init__(self, size: int = 360, resolution: float = 0.04) -> None:
        self.size = size
        self.resolution = resolution
        self._origin_grid = (size // 2, size // 2)
        self.origin_x = -self._origin_grid[0] * resolution
        self.origin_y = -self._origin_grid[1] * resolution
        self.robot = self._origin_grid
        self._pose_x = float(self._origin_grid[0])
        self._pose_y = float(self._origin_grid[1])
        self._pose_theta = 0.0
        self._trajectory: list[tuple[float, float]] = [(self._pose_x, self._pose_y)]
        self._lock = threading.Lock()
        self._cells: list[list[int]] = [[-1 for _ in range(size)] for _ in range(size)]
        self._last_points: list[tuple[float, float]] = []
        self._pointcloud_points: list[tuple[float, float, float, int]] = []
        self._matched_scan_count = 0
        self._scan_match_score = 0.0
        self._inflation_costs = None
        self._inflation_dirty = True

    def reset(self) -> None:
        with self._lock:
            self._cells = [[-1 for _ in range(self.size)] for _ in range(self.size)]
            self._last_points = []
            self._pose_x = float(self._origin_grid[0])
            self._pose_y = float(self._origin_grid[1])
            self._pose_theta = 0.0
            self.robot = self._origin_grid
            self._trajectory = [(self._pose_x, self._pose_y)]
            self._pointcloud_points = []
            self._matched_scan_count = 0
            self._scan_match_score = 0.0
            self._inflation_costs = None
            self._inflation_dirty = True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._map_event_from_image(self._render_map_locked())

    def coverage_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._event_from_image("coverage_path", self._render_coverage_path_locked(), "windows-local-coverage-path")

    def render_events(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        with self._lock:
            lidar_image = self._render_lidar_locked(self._last_points)
            map_image = self._render_map_locked()
            costmap_image = self._render_costmap_locked()
            pointcloud_image = self._render_pointcloud_locked(self._last_points)
            coverage_image = self._render_coverage_path_locked()
            return (
                self._event_from_image("lidar", lidar_image, "windows-local-lidar-batch"),
                self._map_event_from_image(map_image),
                self._event_from_image("costmap", costmap_image, "windows-local-costmap-inflation-batch"),
                self._event_from_image("pointcloud", pointcloud_image, "windows-local-depth-lidar-pointcloud-batch"),
                self._event_from_image("coverage_path", coverage_image, "windows-local-coverage-path-batch"),
            )

    def lidar_event(self, points: list[list[float]] | list[tuple[float, float]]) -> dict[str, Any]:
        normalized: list[tuple[float, float]] = []
        for raw_angle, raw_distance in points:
            try:
                angle = float(raw_angle)
                distance = float(raw_distance)
            except Exception:
                continue
            if math.isfinite(angle) and math.isfinite(distance) and distance > LIDAR_MIN_DISTANCE_M:
                normalized.append((angle, distance))
        with self._lock:
            self._last_points = normalized[-1440:]
            return self._event_from_image("lidar", self._render_lidar_locked(normalized), "windows-local-lidar-live")

    def coverage_stats(self) -> tuple[int, float]:
        with self._lock:
            known = sum(1 for row in self._cells for value in row if value >= 0)
            total = self.size * self.size
            ratio = (float(known) / float(total)) if total else 0.0
            return known, ratio

    def update_robot_motion(self, linear: float, angular: float, dt: float) -> None:
        with self._lock:
            dt = max(0.0, min(0.5, float(dt)))
            self._pose_theta += float(angular) * dt
            self._pose_x -= math.sin(self._pose_theta) * float(linear) * dt / self.resolution
            self._pose_y += math.cos(self._pose_theta) * float(linear) * dt / self.resolution
            self._clamp_pose_locked()
            self._append_trajectory_locked()

    def _clamp_pose_locked(self) -> None:
        self._pose_x = max(0.0, min(float(self.size - 1), self._pose_x))
        self._pose_y = max(0.0, min(float(self.size - 1), self._pose_y))
        self.robot = (int(round(self._pose_x)), int(round(self._pose_y)))

    def _append_trajectory_locked(self) -> None:
        last_x, last_y = self._trajectory[-1]
        if math.hypot(self._pose_x - last_x, self._pose_y - last_y) >= 0.35:
            self._trajectory.append((self._pose_x, self._pose_y))
            if len(self._trajectory) > 5000:
                self._trajectory = self._trajectory[-5000:]

    def _scan_local_points_locked(self, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        local: list[tuple[float, float]] = []
        if not points:
            return local
        step = max(1, len(points) // 180)
        for angle, distance in points[::step]:
            if not (math.isfinite(angle) and math.isfinite(distance)):
                continue
            if not (0.08 <= distance < LIDAR_MAX_OBSTACLE_DISTANCE_M):
                continue
            cells = distance / self.resolution
            local.append((-math.sin(angle) * cells, math.cos(angle) * cells))
        return local

    def _transform_local_points_locked(
        self,
        local_points: list[tuple[float, float]],
        pose_x: float,
        pose_y: float,
        pose_theta: float,
    ) -> list[tuple[float, float]]:
        sin_t = math.sin(pose_theta)
        cos_t = math.cos(pose_theta)
        return [
            (
                pose_x + local_x * cos_t - local_y * sin_t,
                pose_y + local_x * sin_t + local_y * cos_t,
            )
            for local_x, local_y in local_points
        ]

    def _occupied_alignment_score_locked(
        self,
        world_points: list[tuple[float, float]],
        shift_x: float,
        shift_y: float,
        theta_offset: float,
    ) -> float:
        score = 0.0
        used = 0
        for gx, gy in world_points:
            ix = int(round(gx))
            iy = int(round(gy))
            if not (1 <= ix < self.size - 1 and 1 <= iy < self.size - 1):
                score -= 3.0
                continue
            used += 1
            value = self._cells[iy][ix]
            if value >= 50:
                score += 5.0
                continue
            neighbor_hit = False
            for ny in range(iy - 1, iy + 2):
                for nx in range(ix - 1, ix + 2):
                    if self._cells[ny][nx] >= 50:
                        neighbor_hit = True
                        break
                if neighbor_hit:
                    break
            if neighbor_hit:
                score += 2.0
            elif value == 0:
                score -= 0.35
            else:
                score += 0.05
        if used < 12:
            return -1_000_000.0
        score -= 0.18 * (abs(shift_x) + abs(shift_y))
        score -= 12.0 * abs(theta_offset)
        return score / float(used)

    def _scan_match_pose_locked(self, local_points: list[tuple[float, float]]) -> None:
        if self._matched_scan_count < 1 or len(local_points) < 20:
            return
        base_x = self._pose_x
        base_y = self._pose_y
        base_theta = self._pose_theta
        best_pose = (base_x, base_y, base_theta)
        best_score = -1_000_000.0
        base_score = -1_000_000.0
        theta_offsets = (-0.105, -0.052, 0.0, 0.052, 0.105)
        shift_cells = tuple(float(value) for value in range(-4, 5))
        for theta_offset in theta_offsets:
            pose_theta = base_theta + theta_offset
            for shift_x in shift_cells:
                for shift_y in shift_cells:
                    pose_x = base_x + shift_x
                    pose_y = base_y + shift_y
                    transformed = self._transform_local_points_locked(local_points, pose_x, pose_y, pose_theta)
                    score = self._occupied_alignment_score_locked(transformed, shift_x, shift_y, theta_offset)
                    if shift_x == 0.0 and shift_y == 0.0 and theta_offset == 0.0:
                        base_score = score
                    if score > best_score:
                        best_score = score
                        best_pose = (pose_x, pose_y, pose_theta)
        if best_score > base_score + 0.18 and best_score > 0.18:
            self._pose_x, self._pose_y, self._pose_theta = best_pose
            self._clamp_pose_locked()
            self._scan_match_score = best_score

    def inflation_cost_ahead(self, angle_deg: float, distance_m: float = 0.50) -> float:
        with self._lock:
            costs = self._build_inflation_costs()
            angle = math.radians(angle_deg)
            gx = int(self.robot[0] + math.cos(angle) * distance_m / self.resolution)
            gy = int(self.robot[1] + math.sin(angle) * distance_m / self.resolution)
            if not (0 <= gx < self.size and 0 <= gy < self.size):
                return 254.0
            return float(costs[gy, gx])

    def update(self, points: list[list[float]] | list[tuple[float, float]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        with self._lock:
            normalized = self._ingest_points_locked(points)
            lidar_image = self._render_lidar_locked(normalized)
            map_image = self._render_map_locked()
            costmap_image = self._render_costmap_locked()
            pointcloud_image = self._render_pointcloud_locked(normalized)
            coverage_image = self._render_coverage_path_locked()
            return (
                self._event_from_image("lidar", lidar_image, "windows-local-lidar"),
                self._map_event_from_image(map_image),
                self._event_from_image("costmap", costmap_image, "windows-local-costmap-inflation"),
                self._event_from_image("pointcloud", pointcloud_image, "windows-local-depth-lidar-pointcloud"),
                self._event_from_image("coverage_path", coverage_image, "windows-local-coverage-path"),
            )

    def ingest(self, points: list[list[float]] | list[tuple[float, float]]) -> None:
        with self._lock:
            self._ingest_points_locked(points)

    def _ingest_points_locked(self, points: list[list[float]] | list[tuple[float, float]]) -> list[tuple[float, float]]:
        normalized: list[tuple[float, float]] = []
        for raw_angle, raw_distance in points:
            if not math.isfinite(raw_angle) or not math.isfinite(raw_distance) or raw_distance <= LIDAR_MIN_DISTANCE_M:
                continue
            angle = float(raw_angle)
            distance = float(raw_distance)
            normalized.append((angle, distance))
        local_match_points = self._scan_local_points_locked(normalized)
        self._scan_match_pose_locked(local_match_points)
        for angle, distance in normalized:
            mark_obstacle = distance < LIDAR_MAX_OBSTACLE_DISTANCE_M
            trace_distance = min(distance, LIDAR_MAX_OBSTACLE_DISTANCE_M)
            self._trace(angle, trace_distance, mark_obstacle=mark_obstacle)
            if mark_obstacle:
                global_angle = angle + self._pose_theta
                gx = self._pose_x - math.sin(global_angle) * distance / self.resolution
                gy = self._pose_y + math.cos(global_angle) * distance / self.resolution
                if 0.0 <= gx < self.size and 0.0 <= gy < self.size:
                    self._pointcloud_points.append((gx, gy, 0.42, 100))
        self._last_points = normalized[-1440:]
        if len(self._pointcloud_points) > 24000:
            self._pointcloud_points = self._pointcloud_points[-24000:]
        if local_match_points:
            self._matched_scan_count += 1
            self._append_trajectory_locked()
        self._inflation_dirty = True
        return normalized

    def save_map(self, name: str = "slam_map") -> Path:
        with self._lock:
            return self._write_image(self._render_costmap_locked(), name)

    def save_pointcloud(self, name: str = "slam_pointcloud") -> Path:
        with self._lock:
            return self._write_image(self._render_pointcloud_locked(self._last_points), name)

    def save_coverage_path(self, name: str = "slam_coverage_path") -> Path:
        with self._lock:
            return self._write_image(self._render_coverage_path_locked(), name)

    def plan_to_world(
        self,
        x: float,
        y: float,
        pixel_x: float | None = None,
        pixel_y: float | None = None,
        planner: str = "astar",
    ) -> tuple[Path, int, str, list[list[float]]]:
        with self._lock:
            planner_name = _normalize_planner(planner)
            goal = self._world_to_grid(x, y)
            path = self._plan_grid(self.robot, goal, planner_name)
            image = self._render_costmap_locked()
            try:
                import cv2

                if path:
                    pts = [(int(px), int(self.size - 1 - py)) for px, py in path]
                    color = (0, 180, 255) if planner_name == "astar" else (255, 120, 0)
                    for start, end in zip(pts, pts[1:]):
                        cv2.line(image, start, end, color, 2)
                marker = (int(goal[0]), int(self.size - 1 - goal[1]))
                cv2.circle(image, marker, 6, (0, 0, 255), -1)
            except Exception:
                pass
            sampled_path = path
            if len(path) > 180:
                step = max(1, len(path) // 180)
                sampled_path = path[::step]
                if sampled_path[-1] != path[-1]:
                    sampled_path.append(path[-1])
            path_world = [
                [
                    round(self._grid_to_world(float(px), float(py))[0], 3),
                    round(self._grid_to_world(float(px), float(py))[1], 3),
                ]
                for px, py in sampled_path
            ]
            return self._write_image(image, f"path_plan_{planner_name}"), len(path), planner_name, path_world

    @staticmethod
    def _bresenham_cells(x0: int, y0: int, x1: int, y1: int):
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        x, y = x0, y0
        while True:
            yield x, y
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy

    def _trace(self, angle: float, distance: float, mark_obstacle: bool = True) -> None:
        rx, ry = self.robot
        max_cells = (self.size // 2) - 3
        cells = max(1, min(max_cells, int(distance / self.resolution)))
        global_angle = angle + self._pose_theta
        raw_end_x = int(round(rx - math.sin(global_angle) * cells))
        raw_end_y = int(round(ry + math.cos(global_angle) * cells))
        endpoint_in_bounds = 0 <= raw_end_x < self.size and 0 <= raw_end_y < self.size
        end_x = max(0, min(self.size - 1, raw_end_x))
        end_y = max(0, min(self.size - 1, raw_end_y))
        ray = list(self._bresenham_cells(rx, ry, end_x, end_y))
        free_cells = ray[:-1] if mark_obstacle and endpoint_in_bounds else ray
        for x, y in free_cells:
            if 0 <= x < self.size and 0 <= y < self.size:
                self._cells[y][x] = 0
        if mark_obstacle and endpoint_in_bounds and ray:
            ox, oy = ray[-1]
            self._cells[oy][ox] = 100

    def _denoise_cells(self, cells):
        import cv2
        import numpy as np

        denoised = np.array(cells, dtype=np.int16, copy=True)
        obstacle = (denoised >= 50).astype(np.uint8)
        if not obstacle.any():
            return denoised

        kernel = np.ones((3, 3), dtype=np.uint8)
        neighbor_count = cv2.filter2D(obstacle, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        isolated = (obstacle == 1) & (neighbor_count <= 2)
        denoised[isolated] = 0

        count, labels, stats, _centroids = cv2.connectedComponentsWithStats((denoised >= 50).astype(np.uint8), 8)
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < 4:
                denoised[labels == label] = 0
        return denoised

    def _render_lidar_locked(self, points: list[list[float]] | list[tuple[float, float]]):
        import cv2
        import numpy as np

        image = np.full((260, 260, 3), 255, dtype=np.uint8)
        center = 130
        resolution = 0.04
        for raw_angle, raw_distance in points:
            if not math.isfinite(raw_angle) or not math.isfinite(raw_distance) or raw_distance <= LIDAR_MIN_DISTANCE_M:
                continue
            mark_obstacle = float(raw_distance) < LIDAR_MAX_OBSTACLE_DISTANCE_M
            cells = max(1, min(center - 3, int(min(float(raw_distance), LIDAR_MAX_OBSTACLE_DISTANCE_M) / resolution)))
            dx = -math.sin(float(raw_angle))
            dy = math.cos(float(raw_angle))
            for step in range(cells):
                px = int(center + step * dx)
                py = int(center - step * dy)
                if 0 <= px < 260 and 0 <= py < 260:
                    image[py, px] = (220, 220, 220)
            if not mark_obstacle:
                continue
            px = int(center + cells * dx)
            py = int(center - cells * dy)
            if 0 <= px < 260 and 0 <= py < 260:
                image[py, px] = (0, 0, 0)
        cv2.circle(image, (center, center), 5, (40, 60, 255), -1)
        cv2.line(image, (center, center), (center, 22), (0, 180, 255), 1)
        return image

    def _render_map_locked(self):
        import cv2
        import numpy as np

        cells = np.asarray(self._cells, dtype=np.int16)
        cells = self._denoise_cells(cells)
        display = np.flipud(cells)
        image = np.full((self.size, self.size, 3), 255, dtype=np.uint8)
        image[display < 0] = (255, 255, 255)
        image[display == 0] = (230, 230, 230)
        image[display >= 50] = (0, 0, 0)
        self._draw_start_origin(image)
        rx, ry = self.robot
        cv2.circle(image, (rx, self.size - 1 - ry), 5, (40, 60, 255), -1)
        hx = int(round(rx - math.sin(self._pose_theta) * 24))
        hy = int(round(ry + math.cos(self._pose_theta) * 24))
        cv2.line(image, (rx, self.size - 1 - ry), (hx, self.size - 1 - hy), (0, 180, 255), 1)
        return image

    def _render_costmap_locked(self):
        import cv2
        import numpy as np

        cells = np.asarray(self._cells, dtype=np.int16)
        cells = self._denoise_cells(cells)
        display = np.flipud(cells)
        costs = np.flipud(self._build_inflation_costs())
        image = np.full((self.size, self.size, 3), 255, dtype=np.uint8)
        image[display == 0] = (238, 238, 238)

        heat = np.zeros((self.size, self.size), dtype=np.uint8)
        mask = (costs > 0) & (display < 50)
        heat[mask] = np.clip(costs[mask], 0, 252).astype(np.uint8)
        if np.any(mask):
            heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
            image[mask] = cv2.addWeighted(image, 0.34, heat_color, 0.66, 0)[mask]

        image[display >= 50] = (0, 0, 0)
        self._draw_start_origin(image)
        rx, ry = self.robot
        cv2.circle(image, (rx, self.size - 1 - ry), 5, (40, 60, 255), -1)
        hx = int(round(rx - math.sin(self._pose_theta) * 24))
        hy = int(round(ry + math.cos(self._pose_theta) * 24))
        cv2.line(image, (rx, self.size - 1 - ry), (hx, self.size - 1 - hy), (0, 180, 255), 1)
        cv2.putText(image, "COSTMAP", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        return image

    def _render_coverage_path_locked(self):
        import cv2
        import numpy as np

        image = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        pts = [(int(round(x)), int(self.size - 1 - round(y))) for x, y in self._trajectory]
        if len(self._trajectory) > 1:
            for start, end in zip(pts, pts[1:]):
                cv2.line(image, start, end, (255, 255, 255), 2)
            start = pts[-2]
            end = pts[-1]
            if start != end:
                cv2.arrowedLine(image, start, end, (255, 255, 255), 2, tipLength=0.35)
        elif pts:
            cv2.circle(image, pts[0], 2, (255, 255, 255), -1)
        return image

    def _render_pointcloud_locked(self, points: list[tuple[float, float]]):
        import cv2
        import numpy as np

        width, height = 460, 320
        image = np.zeros((height, width, 3), dtype=np.uint8)
        origin = (width // 2, int(height * 0.74))

        def project(x: float, y: float, z: float) -> tuple[int, int]:
            scale = 34.0
            px = int(origin[0] + (x - y) * scale)
            py = int(origin[1] - (x + y) * scale * 0.46 - z * scale)
            return px, py

        cv2.line(image, origin, project(2.2, 0.0, 0.0), (40, 80, 255), 1)
        cv2.line(image, origin, project(0.0, 2.2, 0.0), (80, 220, 80), 1)
        cv2.line(image, origin, project(0.0, 0.0, 1.6), (255, 160, 60), 1)

        denoised_cells = self._denoise_cells(np.asarray(self._cells, dtype=np.int16))
        cells_step = max(3, self.size // 90)
        for gy in range(0, self.size, cells_step):
            row = denoised_cells[gy]
            for gx in range(0, self.size, cells_step):
                value = row[gx]
                if value < 0:
                    continue
                wx, wy = self._grid_to_world(gx, gy)
                if abs(wx) > 4.8 or abs(wy) > 4.8:
                    continue
                z = 0.05 if value == 0 else 0.42
                px, py = project(wx, wy, z)
                if 0 <= px < width and 0 <= py < height:
                    color = (54, 68, 78) if value == 0 else (240, 240, 255)
                    image[py, px] = color

        for gx, gy, stored_z, value in self._pointcloud_points[-12000:]:
            x, y = self._grid_to_world(gx, gy)
            if abs(x) > 4.8 or abs(y) > 4.8:
                continue
            z = float(stored_z)
            px, py = project(x, y, z)
            if 1 <= px < width - 1 and 1 <= py < height - 1:
                color = (245, 245, 255) if int(value) >= 50 else (64, 78, 88)
                cv2.circle(image, (px, py), 1, color, -1)

        robot_x, robot_y = self._grid_to_world(self._pose_x, self._pose_y)
        robot_px = project(robot_x, robot_y, 0.24)
        cv2.circle(image, project(0.0, 0.0, 0.04), 4, (80, 255, 120), -1)
        cv2.circle(image, robot_px, 5, (40, 60, 255), -1)
        cv2.putText(image, "3D Point Cloud", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 220, 240), 1, cv2.LINE_AA)
        cv2.putText(image, "X", project(2.35, 0.0, 0.0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 80, 255), 1, cv2.LINE_AA)
        cv2.putText(image, "Y", project(0.0, 2.35, 0.0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 80), 1, cv2.LINE_AA)
        cv2.putText(image, "Z", project(0.0, 0.0, 1.75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 60), 1, cv2.LINE_AA)
        return image


    def _astar(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
        return self._plan_grid(start, goal, "astar")

    def _plan_grid(self, start: tuple[int, int], goal: tuple[int, int], planner: str) -> list[tuple[int, int]]:
        inflation_costs = self._build_inflation_costs()

        def traversable(px: int, py: int) -> bool:
            return 0 <= px < self.size and 0 <= py < self.size and float(inflation_costs[py, px]) < 253.0

        def nearest_free(point: tuple[int, int]) -> tuple[int, int]:
            px, py = point
            px = max(0, min(self.size - 1, px))
            py = max(0, min(self.size - 1, py))
            if traversable(px, py):
                return px, py
            for radius in range(1, 18):
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        nx, ny = px + dx, py + dy
                        if traversable(nx, ny):
                            return nx, ny
            return px, py

        start = nearest_free(start)
        goal = nearest_free(goal)
        open_set: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                return self._reconstruct(came_from, current)
            for dx, dy in directions:
                nx, ny = current[0] + dx, current[1] + dy
                if not traversable(nx, ny):
                    continue
                step_cost = 1.4142 if dx and dy else 1.0
                inflation_penalty = float(inflation_costs[ny, nx]) / 252.0
                tentative = g_score[current] + step_cost * (1.0 + 6.0 * inflation_penalty)
                neighbor = (nx, ny)
                if tentative >= g_score.get(neighbor, float("inf")):
                    continue
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                heuristic = math.hypot(goal[0] - nx, goal[1] - ny) if planner == "astar" else 0.0
                priority = tentative + heuristic
                heapq.heappush(open_set, (priority, neighbor))
        return []

    def _build_inflation_costs(self):
        import cv2
        import numpy as np

        if self._inflation_costs is not None and not self._inflation_dirty:
            return self._inflation_costs

        lethal_cost = 254.0
        inscribed_cost = 253.0
        inflation_radius_m = 0.32
        inscribed_radius_m = 0.14
        cost_scaling_factor = 4.0

        cells = self._denoise_cells(np.asarray(self._cells, dtype=np.int16))
        obstacle = cells >= 50
        costs = np.zeros((self.size, self.size), dtype=np.float32)
        if not obstacle.any():
            self._inflation_costs = costs
            self._inflation_dirty = False
            return costs

        free_space = (~obstacle).astype(np.uint8)
        distance_cells = cv2.distanceTransform(free_space, cv2.DIST_L2, 5)
        distance_m = distance_cells * float(self.resolution)

        costs[obstacle] = lethal_cost
        inflated = (~obstacle) & (distance_m <= inflation_radius_m)
        inscribed = inflated & (distance_m <= inscribed_radius_m)
        costs[inscribed] = inscribed_cost

        gradient = inflated & (~inscribed)
        decay = np.exp(-cost_scaling_factor * (distance_m[gradient] - inscribed_radius_m))
        costs[gradient] = np.maximum(1.0, (inscribed_cost - 1.0) * decay)
        self._inflation_costs = costs
        self._inflation_dirty = False
        return costs

    @staticmethod
    def _reconstruct(came_from: dict[tuple[int, int], tuple[int, int]], current: tuple[int, int]) -> list[tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def _world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        gx = int(round(float(x) / self.resolution + self._origin_grid[0]))
        gy = int(round(float(y) / self.resolution + self._origin_grid[1]))
        return max(0, min(self.size - 1, gx)), max(0, min(self.size - 1, gy))

    def _grid_to_world(self, gx: float, gy: float) -> tuple[float, float]:
        return (
            (float(gx) - self._origin_grid[0]) * self.resolution,
            (float(gy) - self._origin_grid[1]) * self.resolution,
        )

    def _draw_start_origin(self, image) -> None:
        import cv2

        ox, oy = self._origin_grid
        point = (int(ox), int(self.size - 1 - oy))
        cv2.circle(image, point, 4, (80, 220, 80), -1)
        cv2.line(image, (point[0] - 8, point[1]), (point[0] + 8, point[1]), (80, 220, 80), 1)
        cv2.line(image, (point[0], point[1] - 8), (point[0], point[1] + 8), (80, 220, 80), 1)

    def _display_image(self, kind: str, image):
        if kind == "lidar":
            import numpy as np

            return np.fliplr(image).copy(), "mirror_x"
        if kind in {"map", "costmap", "coverage_path", "path_plan"}:
            import numpy as np

            return np.rot90(np.fliplr(image), 1).copy(), "mirror_x_then_rotate_ccw_90"
        return image, "none"

    def _data_url(self, image, quality: int = 88) -> str:
        import cv2

        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("本地地图图像编码失败")
        return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")

    def _event_from_image(self, kind: str, image, source: str) -> dict[str, Any]:
        display_image, display_transform = self._display_image(kind, image)
        return {
            "type": kind,
            "dataUrl": self._data_url(display_image),
            "width": int(display_image.shape[1]),
            "height": int(display_image.shape[0]),
            "source": source,
            "displayTransform": display_transform,
            "time": time.time(),
        }

    def _map_event_from_image(self, image) -> dict[str, Any]:
        event = self._event_from_image("map", image, "windows-local-slam")
        event.update(self.map_metadata(int(image.shape[1]), int(image.shape[0])))
        return event

    def map_metadata(self, image_width: int | None = None, image_height: int | None = None) -> dict[str, Any]:
        robot_world_x, robot_world_y = self._grid_to_world(self._pose_x, self._pose_y)
        return {
            "width": self.size,
            "height": self.size,
            "imageWidth": int(image_width or self.size),
            "imageHeight": int(image_height or self.size),
            "resolution": self.resolution,
            "originX": self.origin_x,
            "originY": self.origin_y,
            "startOriginGrid": [int(self._origin_grid[0]), int(self._origin_grid[1])],
            "startOriginWorld": [0.0, 0.0],
            "axisConvention": "start_origin_x_right_y_forward",
            "displayTransform": "mirror_x_then_rotate_ccw_90",
            "frameLockedToStart": True,
            "robotWorld": [round(robot_world_x, 3), round(robot_world_y, 3), round(self._pose_theta, 3)],
            "scanMatching": "odometry_seeded_correlative_lidar",
            "matchedScanCount": self._matched_scan_count,
            "scanMatchScore": round(float(self._scan_match_score), 4),
        }

    def _write_image(self, image, prefix: str) -> Path:
        import cv2

        session = ROBOT_RESULTS_ROOT / datetime.now().strftime("%Y%m%d")
        session.mkdir(parents=True, exist_ok=True)
        output = session / f"{prefix}_{datetime.now().strftime('%H%M%S')}.jpg"
        kind = "none"
        if prefix.startswith("slam_map_"):
            kind = "map"
        elif prefix.startswith("slam_coverage_path_"):
            kind = "coverage_path"
        elif prefix.startswith("path_plan_"):
            kind = "path_plan"
        display_image, _display_transform = self._display_image(kind, image)
        cv2.imwrite(str(output), display_image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return output


_local_slam = LocalSlamState()


def _queue_robot_event(event_type: str, message: str, **extra: Any) -> None:
    payload: dict[str, Any] = {"type": event_type, "message": message, "time": time.time()}
    payload.update(extra)
    with _state_lock:
        _robot_event_queue.append(payload)


def _drain_robot_events() -> list[dict[str, Any]]:
    with _state_lock:
        events = list(_robot_event_queue)
        _robot_event_queue.clear()
        return events


class AutoMapper:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._enabled = False
        self._points: list[tuple[float, float]] = []
        self._follow_side = "right"
        self._last_wall_error = 0.0
        self._last_progress_time = time.monotonic()
        self._last_known = 0
        self._last_log_time = 0.0
        self._recovery_until = 0.0
        self._recovery_linear = 0.0
        self._recovery_angular = 0.0
        self._last_motion_update = time.monotonic()
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def enable(self) -> None:
        with self._lock:
            self._enabled = True
            self._follow_side = "right"
            self._last_wall_error = 0.0
            self._last_progress_time = time.monotonic()
            self._last_known = 0
            self._recovery_until = 0.0
            self._recovery_linear = 0.0
            self._recovery_angular = 0.0
            self._last_motion_update = time.monotonic()
        _queue_robot_event("log", "自动建图已启动：PID 壁随 + 避障探索")

    def disable(self, reason: str = "自动建图已停止") -> None:
        was_enabled = False
        with self._lock:
            was_enabled = self._enabled
            self._enabled = False
            self._recovery_until = 0.0
            self._recovery_linear = 0.0
        if was_enabled:
            try:
                publish_drive(0.0, 0.0)
            except Exception:
                pass
            _queue_robot_event("log", reason)

    def update_scan(self, points: list[tuple[float, float]] | list[list[float]]) -> None:
        normalized: list[tuple[float, float]] = []
        for item in points:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            angle = float(item[0])
            distance = float(item[1])
            if math.isfinite(angle) and math.isfinite(distance) and LIDAR_MIN_DISTANCE_M < distance < LIDAR_MAX_OBSTACLE_DISTANCE_M:
                normalized.append((angle, distance))
        with self._lock:
            self._points = normalized[-720:]

    @staticmethod
    def _sector_min(points: list[tuple[float, float]], center_deg: float, half_window_deg: float) -> float:
        values: list[float] = []
        for angle, distance in points:
            if not math.isfinite(distance) or not (LIDAR_MIN_DISTANCE_M < distance < LIDAR_MAX_OBSTACLE_DISTANCE_M):
                continue
            angle_deg = math.degrees(angle)
            diff = ((angle_deg - center_deg + 180.0) % 360.0) - 180.0
            if abs(diff) <= half_window_deg:
                values.append(distance)
        return min(values) if values else float("inf")

    @staticmethod
    def _range_min(points: list[tuple[float, float]], max_distance: float) -> float:
        values = [
            distance
            for _angle, distance in points
            if math.isfinite(distance) and LIDAR_MIN_DISTANCE_M < distance <= max_distance and distance < LIDAR_MAX_OBSTACLE_DISTANCE_M
        ]
        return min(values) if values else float("inf")

    @staticmethod
    def _clamp(value: float, lower: float, upper: float) -> float:
        return max(lower, min(upper, value))

    def _run_loop(self) -> None:
        while True:
            time.sleep(0.12)
            with self._lock:
                enabled = self._enabled
                points = list(self._points)
                follow_side = self._follow_side
                last_wall_error = self._last_wall_error
                recovery_until = self._recovery_until
                recovery_angular = self._recovery_angular
                last_progress_time = self._last_progress_time
                last_known = self._last_known
                last_log_time = self._last_log_time
                last_motion_update = self._last_motion_update
                recovery_linear = self._recovery_linear
            if not enabled or not points:
                continue
            now = time.monotonic()
            known, ratio = _local_slam.coverage_stats()
            if known > last_known + 24:
                with self._lock:
                    self._last_known = known
                    self._last_progress_time = now
                last_progress_time = now
            front = self._sector_min(points, 0.0, 18.0)
            left = self._sector_min(points, 55.0, 22.0)
            right = self._sector_min(points, -55.0, 22.0)
            front_left = self._sector_min(points, 28.0, 16.0)
            front_right = self._sector_min(points, -28.0, 16.0)
            lidar_near = self._range_min(points, 1.00)
            front_cost = max(
                _local_slam.inflation_cost_ahead(0.0, 0.50),
                _local_slam.inflation_cost_ahead(0.0, 1.00),
            )
            left_cost = max(
                _local_slam.inflation_cost_ahead(35.0, 0.50),
                _local_slam.inflation_cost_ahead(35.0, 0.85),
            )
            right_cost = max(
                _local_slam.inflation_cost_ahead(-35.0, 0.50),
                _local_slam.inflation_cost_ahead(-35.0, 0.85),
            )

            linear = 0.0
            angular = 0.0
            phase = "EXPLORE"

            if recovery_until > now:
                linear = recovery_linear
                angular = recovery_angular
                phase = "RECOVERY"
            elif lidar_near < 1.00 or front < 1.00 or min(front_left, front_right) < 0.85 or front_cost >= 140.0 or min(left_cost, right_cost) >= 220.0:
                if left_cost < right_cost - 8.0:
                    turn = 1.0
                elif right_cost < left_cost - 8.0:
                    turn = -1.0
                else:
                    turn = 1.0 if left >= right else -1.0
                if lidar_near < 0.35 or front < 0.35 or front_cost >= 220.0:
                    linear = -0.05
                    angular = self._clamp(turn * 0.42, -0.42, 0.42)
                    phase = "BACKOFF AVOID"
                    with self._lock:
                        self._recovery_until = now + 0.25
                        self._recovery_linear = linear
                        self._recovery_angular = angular
                else:
                    nearest = min(front, lidar_near)
                    linear = 0.05 if nearest > 0.55 else 0.02
                    angular = self._clamp(turn * 0.36, -0.36, 0.36)
                    phase = "ARC AVOID"
                    with self._lock:
                        self._recovery_until = 0.0
                        self._recovery_linear = 0.0
                        self._recovery_angular = 0.0
            else:
                followed = right if follow_side == "right" else left
                sign = -1.0 if follow_side == "right" else 1.0
                desired = 0.56
                wall_error = desired - followed if math.isfinite(followed) else 0.0
                derivative = wall_error - last_wall_error
                if math.isfinite(followed) and followed < 0.24:
                    with self._lock:
                        self._follow_side = "left" if follow_side == "right" else "right"
                    follow_side = "left" if follow_side == "right" else "right"
                    sign = -1.0 if follow_side == "right" else 1.0
                open_bias = self._clamp((right - left) * 0.22 if math.isfinite(left) and math.isfinite(right) else 0.0, -0.22, 0.22)
                angular = self._clamp(sign * (1.15 * wall_error + 0.55 * derivative) + open_bias, -0.85, 0.85)
                linear = 0.16 if front > 0.95 else 0.12
                if front_cost > 90.0:
                    linear *= 0.55
                    angular += 0.24 if left_cost < right_cost else -0.24
                    angular = self._clamp(angular, -0.95, 0.95)
                if not math.isfinite(followed) or followed > 1.4:
                    angular += sign * 0.38
                    angular = self._clamp(angular, -0.95, 0.95)
                with self._lock:
                    self._last_wall_error = wall_error

            if now - last_progress_time > 8.0:
                turn = 0.92 if left >= right else -0.92
                linear = 0.0
                angular = turn
                phase = "SEEK FRONTIER"
                with self._lock:
                    self._recovery_until = now + 0.8
                    self._recovery_linear = 0.0
                    self._recovery_angular = turn
                    self._last_progress_time = now
                _queue_robot_event("log", f"建图覆盖增长变慢，切换探索方向 side={'left' if turn > 0 else 'right'}")

            try:
                publish_drive(linear, angular)
                dt = now - last_motion_update
                _local_slam.update_robot_motion(linear, angular, dt)
                with self._lock:
                    self._last_motion_update = now
            except Exception as exc:
                _queue_robot_event("error", f"自动建图控制发送失败：{exc}")
                continue

            if now - last_log_time > 1.5:
                _queue_robot_event(
                    "log",
                    f"自动建图 {phase} lin={linear:.2f} ang={angular:.2f} front={front:.2f} left={left:.2f} right={right:.2f} inflation={front_cost:.0f}/{left_cost:.0f}/{right_cost:.0f} coverage={ratio * 100.0:.1f}%",
                )
                with self._lock:
                    self._last_log_time = now


_auto_mapper = AutoMapper()


DRIVE_BRIDGE_SCRIPT = r'''
import json
import select
import time
import sys

import rclpy
from controller.mecanum import MecanumChassis
from geometry_msgs.msg import Twist
from ros_robot_controller.ros_robot_controller_sdk import Board
from ros_robot_controller_msgs.msg import MotorsState

CMD_TOPIC = "controller/cmd_vel"
MOTOR_TOPIC = "ros_robot_controller/set_motor"
STOP_FRAMES = 12
STOP_INTERVAL = 0.02
COMMAND_POLL_INTERVAL = 0.02
WATCHDOG_TIMEOUT = 0.18

rclpy.init(args=None)
node = rclpy.create_node("raicom_web_drive_bridge")
cmd_publisher = node.create_publisher(Twist, CMD_TOPIC, 10)
motor_publisher = node.create_publisher(MotorsState, MOTOR_TOPIC, 10)
chassis = MecanumChassis(wheelbase=0.1368, track_width=0.1446, wheel_diameter=0.065)
board = Board()
try:
    board.enable_reception()
except Exception:
    pass


def publish_twist(linear, angular):
    twist = Twist()
    twist.linear.x = float(linear)
    twist.angular.z = float(angular)
    cmd_publisher.publish(twist)
    rclpy.spin_once(node, timeout_sec=0.0)


def publish_motors(linear, angular):
    motors = chassis.set_velocity(float(linear), 0.0, float(angular))
    motor_values = [[int(item.id), float(item.rps)] for item in motors.data]
    board.set_motor_speed(motor_values)
    motor_publisher.publish(motors)
    rclpy.spin_once(node, timeout_sec=0.0)
    return motor_values

print("ready", flush=True)

try:
    active = False
    last_command_time = time.monotonic()
    while True:
        readable, _, _ = select.select([sys.stdin], [], [], COMMAND_POLL_INTERVAL)
        if not readable:
            if active and time.monotonic() - last_command_time > WATCHDOG_TIMEOUT:
                motor_values = []
                for _ in range(STOP_FRAMES):
                    publish_twist(0.0, 0.0)
                    motor_values = publish_motors(0.0, 0.0)
                    time.sleep(STOP_INTERVAL)
                active = False
                print(json.dumps({"cmdId": 0, "mode": "watchdog_stop", "linear": 0.0, "angular": 0.0, "controlPath": "mentorpi_board_sdk", "topic": CMD_TOPIC, "motorTopic": MOTOR_TOPIC, "motors": motor_values, "stopFrames": STOP_FRAMES}), flush=True)
            continue
        line = sys.stdin.readline()
        if not line:
            break
        try:
            payload = json.loads(line)
            cmd_id = int(payload.get("cmdId", 0))
            linear = max(-0.42, min(0.42, float(payload.get("linear", 0.0))))
            angular = max(-1.6, min(1.6, float(payload.get("angular", 0.0))))
        except Exception:
            continue
        last_command_time = time.monotonic()
        if abs(linear) < 1e-9 and abs(angular) < 1e-9:
            motor_values = []
            for _ in range(STOP_FRAMES):
                publish_twist(0.0, 0.0)
                motor_values = publish_motors(0.0, 0.0)
                time.sleep(STOP_INTERVAL)
            active = False
            print(json.dumps({"cmdId": cmd_id, "linear": 0.0, "angular": 0.0, "controlPath": "mentorpi_board_sdk", "topic": CMD_TOPIC, "motorTopic": MOTOR_TOPIC, "motors": motor_values, "stopFrames": STOP_FRAMES}), flush=True)
            continue
        publish_twist(linear, angular)
        motors = publish_motors(linear, angular)
        active = True
        try:
            rclpy.spin_once(node, timeout_sec=0.0)
        except Exception:
            pass
        print(json.dumps({"cmdId": cmd_id, "linear": linear, "angular": angular, "controlPath": "mentorpi_board_sdk", "topic": CMD_TOPIC, "motorTopic": MOTOR_TOPIC, "motors": motors}), flush=True)
finally:
    for _ in range(STOP_FRAMES):
        publish_twist(0.0, 0.0)
        publish_motors(0.0, 0.0)
        time.sleep(STOP_INTERVAL)
    try:
        board.port.flush()
    except Exception:
        pass
    node.destroy_node()
    rclpy.shutdown()
'''.strip()


HARD_STOP_SCRIPT = r'''
import time

import rclpy
from controller.mecanum import MecanumChassis
from geometry_msgs.msg import Twist
from ros_robot_controller.ros_robot_controller_sdk import Board
from ros_robot_controller_msgs.msg import MotorsState

CMD_TOPIC = "controller/cmd_vel"
MOTOR_TOPIC = "ros_robot_controller/set_motor"
STOP_FRAMES = 40
STOP_INTERVAL = 0.02

rclpy.init(args=None)
node = rclpy.create_node("raicom_web_hard_stop")
cmd_publisher = node.create_publisher(Twist, CMD_TOPIC, 10)
motor_publisher = node.create_publisher(MotorsState, MOTOR_TOPIC, 10)
chassis = MecanumChassis(wheelbase=0.1368, track_width=0.1446, wheel_diameter=0.065)
board = Board()
try:
    board.enable_reception()
except Exception:
    pass
twist = Twist()
motors = chassis.set_velocity(0.0, 0.0, 0.0)
motor_values = [[int(item.id), float(item.rps)] for item in motors.data]
for _ in range(STOP_FRAMES):
    cmd_publisher.publish(twist)
    board.set_motor_speed(motor_values)
    motor_publisher.publish(motors)
    rclpy.spin_once(node, timeout_sec=0.0)
    time.sleep(STOP_INTERVAL)
try:
    board.port.flush()
except Exception:
    pass
node.destroy_node()
rclpy.shutdown()
print("hard_stop_ok", flush=True)
'''.strip()


KILL_DRIVE_COMMAND = (
    "pkill -f '[r]aicom_web_drive_bridge' || true; "
    "pkill -f '[r]aicom_web_hard_stop' || true; "
    "true"
)


def _ssh_client():
    try:
        import paramiko
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("未安装 paramiko，无法访问小车 ROS 控制端。") from exc

    last_error: Exception | None = None
    for attempt in range(3):
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                hostname=SSH_HOST,
                port=int(SSH_PORT),
                username=SSH_USERNAME,
                password=SSH_PASSWORD,
                timeout=12,
                banner_timeout=12,
                auth_timeout=12,
            )
            return client
        except Exception as exc:
            last_error = exc
            try:
                client.close()
            except Exception:
                pass
            time.sleep(0.35 + attempt * 0.4)
    raise RuntimeError(
        f"SSH handshake failed for {SSH_USERNAME}@{SSH_HOST}:{SSH_PORT}; "
        f"TCP port is reachable but the SSH service closed before authentication. "
        f"last_error={last_error}"
    ) from last_error
    raise last_error or RuntimeError("SSH 连接失败")


def _ros_env(command: str) -> str:
    return (
        "source /home/ubuntu/ros2_ws/.typerc >/dev/null 2>&1 || true; "
        "source /opt/ros/humble/setup.bash >/dev/null 2>&1; "
        "source /home/ubuntu/ros2_ws/install/local_setup.bash >/dev/null 2>&1; "
        "source /home/ubuntu/third_party_ros2/third_party_ws/install/local_setup.bash >/dev/null 2>&1; "
        f"{command}"
    )


def _docker_exec(command: str) -> str:
    return "docker exec MentorPi bash -lc " + shlex.quote(_ros_env(command))


def _docker_exec_interactive(command: str) -> str:
    return "docker exec -i MentorPi bash -lc " + shlex.quote(_ros_env(command))


def _run_remote(command: str, timeout: float = 20) -> tuple[int, str, str]:
    client = _ssh_client()
    try:
        stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
        stdin.close()
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        return stdout.channel.recv_exit_status(), out, err
    finally:
        client.close()


def _prepare_container() -> None:
    code, _, error = _run_remote("docker start MentorPi >/dev/null 2>&1 || true", timeout=20)
    if code != 0:
        raise RuntimeError(error or "启动小车 ROS 容器失败")


def _ensure_remote_slam_stack_legacy_unused() -> dict[str, Any]:
    ensure_wifi_bridge_running(force=False)
    _wifi_control("release_board", timeout=1.0, allow_error=True)
    _wifi_control("scan_mode", {"serial": False}, timeout=1.0, allow_error=True)
    _prepare_container()
    command = _docker_exec(
        "pkill -f '[/]opt/ros/humble/bin/ros2 launch slam slam.launch.py' || true; "
        "pkill -f '[/]opt/ros/humble/lib/slam_toolbox/sync_slam_toolbox_node' || true; "
        "pkill -f '[/]home/ubuntu/third_party_ros2/third_party_ws/install/oradar_lidar/lib/oradar_lidar/oradar_scan' || true; "
        "pkill -f '[/]opt/ros/humble/bin/ros2 run tf2_ros static_transform_publisher.*base_footprint.*lidar_frame' || true; "
        "for cfg in /home/ubuntu/ros2_ws/src/slam/config/slam.yaml /home/ubuntu/ros2_ws/install/slam/share/slam/config/slam.yaml; do "
        "test -f \"$cfg\" && sed -i -E 's/^([[:space:]]*)transform_timeout:.*/\\1transform_timeout: 1.0/; "
        "s/^([[:space:]]*)queue_size:.*/\\1queue_size: 120/; "
        "s/^([[:space:]]*)tf_buffer_duration:.*/\\1tf_buffer_duration: 60./' \"$cfg\"; "
        "done; "
        "nohup ros2 run tf2_ros static_transform_publisher 0 0 0 0 0 0 base_footprint lidar_frame "
        ">/tmp/raicom_lidar_static_tf.log 2>&1 & "
        "(export need_compile=True MASTER=/ HOST=/; nohup ros2 launch slam slam.launch.py slam_method:=slam_toolbox "
        "use_lidar:=true use_depth_camera:=false enable_save:=true "
        "use_controller:=true use_odom_publisher:=true use_robot_controller:=true "
        "use_imu_filter:=true enable_odom:=true "
        ">/tmp/raicom_official_slam_toolbox.log 2>&1 &)"
    )
    code, out, error = _run_remote(command, timeout=10)
    if code != 0:
        raise RuntimeError(error or out or "启动 MentorPi 官方 slam_toolbox 失败")
    return {
        "ok": True,
        "mode": "mentorpi_official_slam_toolbox",
        "remoteRosSlam": True,
        "mapTopic": "/map",
        "scanTopic": "/scan_raw",
        "log": "/tmp/raicom_official_slam_toolbox.log",
    }


def _ensure_slam_stack_ssh_legacy() -> None:
    _prepare_container()
    command = _docker_exec(
        "pgrep -f '[/]opt/ros/humble/bin/ros2 launch slam slam.launch.py' >/dev/null "
        "|| (nohup ros2 launch slam slam.launch.py use_lidar:=true use_depth_camera:=true enable_save:=true "
        ">/tmp/raicom_slam_launch.log 2>&1 & sleep 4)"
    )
    code, _, error = _run_remote(command, timeout=20)
    if code != 0:
        raise RuntimeError(error or "启动 slam.launch.py 失败")


def _ensure_navigation_stack(planner: str = "astar", map_name: str = REMOTE_MAP_NAME) -> dict[str, Any]:
    global _navigation_planner
    planner_name = _normalize_planner(planner)
    result = _wifi_control("start_navigation", {"planner": planner_name, "mapName": map_name}, timeout=1.0)
    _navigation_planner = planner_name
    return result


def _ensure_navigation_stack_ssh_legacy(planner: str = "astar", map_name: str = REMOTE_MAP_NAME) -> dict[str, Any]:
    global _navigation_planner
    planner_name = _normalize_planner(planner)
    use_astar = "true" if planner_name == "astar" else "false"
    safe_name = "".join(ch for ch in map_name if ch.isalnum() or ch in {"_", "-"}) or "map_01"
    if safe_name == REMOTE_MAP_NAME:
        safe_name = "map_01"
    if _navigation_planner == planner_name:
        return {"ok": True, "mode": "mentorpi_nav2_reused", "planner": planner_name, "map": safe_name}
    _prepare_container()
    command = _docker_exec(
        "pkill -f '[/]opt/ros/humble/bin/ros2 launch navigation navigation.launch.py' || true; "
        f"nohup ros2 launch navigation navigation.launch.py map:={shlex.quote(safe_name)} "
        f"use_astar:={use_astar} controller_mode:=pid "
        ">/tmp/raicom_navigation_launch.log 2>&1 &"
    )
    code, _, error = _run_remote(command, timeout=8)
    if code != 0:
        raise RuntimeError(error or "start MentorPi navigation.launch.py failed")
    _navigation_planner = planner_name
    return {"ok": True, "mode": "mentorpi_nav2_started", "planner": planner_name, "map": safe_name, "useAstar": use_astar == "true"}


def _publish_native_goal_pose(x: float, y: float) -> dict[str, Any]:
    return _wifi_control("goal", {"x": float(x), "y": float(y)}, timeout=1.0)


def _publish_native_goal_pose_ssh_legacy(x: float, y: float) -> dict[str, Any]:
    command = _docker_exec(
        "ros2 topic pub -1 /goal_pose geometry_msgs/msg/PoseStamped "
        + shlex.quote(
            "{header: {frame_id: 'map'}, pose: {position: {x: "
            f"{float(x):.4f}, y: {float(y):.4f}, z: 0.0"
            "}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"
        )
    )
    code, out, error = _run_remote(command, timeout=5)
    return {"ok": code == 0, "mode": "mentorpi_goal_pose", "topic": "/goal_pose", "stdout": out.strip(), "error": error.strip()}


def _prepare_drive_mode() -> None:
    _prepare_container()
    _run_remote(_docker_exec("pkill -f 'ros2 service call /cmd_vel_mux' || true"), timeout=5)


def _engage_emergency_stop() -> None:
    _prepare_container()
    _run_remote(
        _docker_exec("timeout 2s ros2 service call /cmd_vel_mux/emergency_stop std_srvs/srv/SetBool '{data: true}' >/dev/null 2>&1 || true"),
        timeout=5,
    )


def remember_visual(kind: str, payload: dict[str, Any]) -> None:
    with _state_lock:
        _latest_visuals[kind] = dict(payload)


def latest_visual(kind: str) -> dict[str, Any] | None:
    with _state_lock:
        visual = _latest_visuals.get(kind)
        return dict(visual) if visual else None


def clear_visual(kind: str) -> None:
    with _state_lock:
        _latest_visuals.pop(kind, None)


def _close_drive_session_unlocked() -> None:
    global _drive_session
    session = _drive_session
    _drive_session = None
    if not session:
        return
    try:
        cmd_id = int(session.get("next_cmd_id") or 1)
        session["next_cmd_id"] = cmd_id + 1
        session["stdin"].write(json.dumps({"cmdId": cmd_id, "linear": 0.0, "angular": 0.0}, separators=(",", ":")) + "\n")
        session["stdin"].flush()
        _wait_for_ack(session, cmd_id, timeout_sec=0.2)
    except Exception:
        pass
    for handle in (session.get("stdin"), session.get("stdout"), session.get("stderr")):
        try:
            if handle is not None:
                handle.close()
        except Exception:
            pass
    try:
        session["client"].close()
    except Exception:
        pass


def _ensure_drive_session_unlocked() -> dict[str, Any]:
    global _drive_session
    if _drive_session is not None:
        channel = getattr(_drive_session.get("stdout"), "channel", None)
        if channel is not None and not channel.closed and not channel.exit_status_ready():
            return _drive_session
        _close_drive_session_unlocked()

    _prepare_container()
    _prepare_drive_mode()
    client = _ssh_client()
    try:
        command = _docker_exec_interactive(
            "pkill -f '[/]opt/ros/humble/bin/ros2 launch controller controller.launch.py' || true; "
            "pkill -f '[/]home/ubuntu/ros2_ws/install/controller/lib/controller/odom_publisher' || true; "
            "pkill -f '[/]home/ubuntu/ros2_ws/install/ros_robot_controller/lib/ros_robot_controller/ros_robot_controller' || true; "
            "python3 -u -c " + shlex.quote(DRIVE_BRIDGE_SCRIPT)
        )
        stdin, stdout, stderr = client.exec_command(command, timeout=12)
        stdout.channel.settimeout(20)
        ready = stdout.readline().strip()
        if ready != "ready":
            raise RuntimeError("小车控制桥启动失败")
        stdout.channel.settimeout(0.1)
        _drive_session = {
            "client": client,
            "stdin": stdin,
            "stdout": stdout,
            "stderr": stderr,
            "channel": stdin.channel,
            "last_ack": None,
            "ack_count": 0,
            "next_cmd_id": 1,
            "acks_by_id": {},
            "latest_client_seq": int(_drive_client_seq_floor),
        }
        reader = threading.Thread(target=_drain_drive_acks, args=(_drive_session,), daemon=True)
        _drive_session["reader"] = reader
        reader.start()
        return _drive_session
    except Exception:
        client.close()
        raise


ROBOT_STREAM_SCRIPT = r'''
import json
import math
import os
import sys
import time

try:
    import serial
except Exception:
    serial = None

TRANSIENT_SERIAL_ERROR = "device reports readiness to read but returned no data"
MIN_CONFIDENCE = 2
MIN_DISTANCE_M = 0.02


def emit(payload):
    payload["time"] = time.time()
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def read_ld19_packet(port):
    while True:
        try:
            head = port.read(1)
        except Exception as exc:
            if TRANSIENT_SERIAL_ERROR in str(exc):
                return b""
            raise
        if not head:
            return None
        if head == b"\x54":
            try:
                rest = port.read(46)
            except Exception as exc:
                if TRANSIENT_SERIAL_ERROR in str(exc):
                    return b""
                raise
            if len(rest) == 46 and rest[0] == 0x2C:
                return head + rest


def decode_ld19_packet(packet):
    if not packet or len(packet) != 47:
        return []
    start = int.from_bytes(packet[4:6], "little") / 100.0
    end = int.from_bytes(packet[42:44], "little") / 100.0
    span = end - start
    if span < -180.0:
        span += 360.0
    elif span > 180.0:
        span -= 360.0
    points = []
    for i in range(12):
        offset = 6 + i * 3
        distance_mm = int.from_bytes(packet[offset:offset + 2], "little")
        confidence = packet[offset + 2]
        if distance_mm <= int(MIN_DISTANCE_M * 1000.0) or confidence < MIN_CONFIDENCE:
            continue
        angle_deg = start + span * (i / 11.0)
        angle_rad = math.radians(angle_deg)
        points.append((angle_rad, distance_mm / 1000.0))
    return points


def lidar_serial_loop():
    if serial is None:
        emit({"type": "error", "message": "pyserial 不可用，无法直接读取 LD19 雷达"})
        return
    port_name = "/dev/ldlidar" if os.path.exists("/dev/ldlidar") else "/dev/ttyUSB0"
    while True:
        try:
            with serial.Serial(port_name, 230400, timeout=0.03) as port:
                emit({"type": "log", "message": f"LD19 串口雷达已连接：{port_name}"})
                points = []
                packet_batch = 0
                while True:
                    packet = read_ld19_packet(port)
                    if packet == b"":
                        continue
                    if packet is None:
                        continue
                    points.extend(decode_ld19_packet(packet))
                    packet_batch += 1
                    if len(points) > 360:
                        points = points[-360:]
                    if packet_batch >= 2 and points:
                        emit({"type": "scan", "points": points, "source": "ld19-serial"})
                        packet_batch = 0
        except Exception as exc:
            emit({"type": "error", "message": f"LD19 串口读取失败：{exc}"})


emit({"type": "log", "message": "雷达串口采集已启动，本地 Windows 执行建图与路径规划"})
lidar_serial_loop()
'''.strip()


def stream_robot_events() -> Iterator[dict[str, Any]]:
    ensure_wifi_bridge_running()
    yield {"type": "log", "message": "MS200 雷达链路已连接，实时 SLAM 图像流已关闭，批量采集结束后本地建图"}
    last_scan_error_log = 0.0
    while True:
        try:
            scan = _wifi_control("scan", timeout=2.0, allow_error=True)
            points = scan.get("points") if isinstance(scan, dict) else []
            if not isinstance(points, list) or not points:
                yield {"type": "heartbeat", "message": "waiting MS200 radar topics"}
                for queued in _drain_robot_events():
                    yield queued
                continue
            distances = _remember_robot_distances(points, phase="MS200_WIFI_LIDAR_STREAM")
            lidar_event = _local_slam.lidar_event(points)
            remember_visual("lidar", lidar_event)
            _append_mapping_frame(points, scan if isinstance(scan, dict) else {})
            with _state_lock:
                _latest_robot_distances.update(
                    {
                        "ms200NearestM": distances.get("ms200NearestM"),
                        "pointCount": distances.get("pointCount", 0),
                        "phase": "MS200_WIFI_LIDAR_STREAM",
                        "time": time.time(),
                    }
                )
            yield {
                "type": "sensor_distances",
                "ms200NearestM": distances.get("ms200NearestM"),
                "pointCount": distances.get("pointCount", 0),
                "phase": "MS200_WIFI_LIDAR_STREAM",
                "time": time.time(),
            }
            yield lidar_event
            yield {
                "type": "robot_status",
                "pointCount": len(points),
                "phase": scan.get("phase") if isinstance(scan, dict) else "MS200_WIFI_LIDAR_STREAM",
                "autonomyEnabled": scan.get("autonomyEnabled") if isinstance(scan, dict) else None,
                "scanAgeMs": scan.get("scanAgeMs") if isinstance(scan, dict) else None,
            }
            for queued in _drain_robot_events():
                yield queued
        except GeneratorExit:
            raise
        except Exception as exc:
            now = time.perf_counter()
            if now - last_scan_error_log >= 3.0:
                last_scan_error_log = now
                yield {"type": "error", "message": f"MS200 WiFi 扫描失败：{exc}"}
            for queued in _drain_robot_events():
                yield queued


def _mapping_keys_to_command(keys: Any = None, direction: str | None = None) -> tuple[float, float, str]:
    key_set: set[str] = set()
    if isinstance(keys, list):
        key_set = {str(item).strip().lower() for item in keys}
    elif isinstance(keys, str):
        key_set = {item.strip().lower() for item in keys.split(",") if item.strip()}
    direction_value = str(direction or "").strip().lower()
    aliases = {
        "forward": "w",
        "backward": "s",
        "left": "a",
        "right": "d",
        "w": "w",
        "s": "s",
        "a": "a",
        "d": "d",
    }
    if direction_value in aliases:
        key_set.add(aliases[direction_value])
    linear_axis = (1 if "w" in key_set else 0) - (1 if "s" in key_set else 0)
    angular_axis = (1 if "a" in key_set else 0) - (1 if "d" in key_set else 0)
    limits = get_speed_limits()
    turn = get_turn_calibration()
    linear = float(limits.get("linear") or DEFAULT_LINEAR_LIMIT) * linear_axis
    angular = float(turn.get("turnAngular") or _turn_calibration["turnAngular"]) * angular_axis
    if linear_axis > 0 and angular_axis == 0:
        name = "forward"
    elif linear_axis < 0 and angular_axis == 0:
        name = "backward"
    elif linear_axis == 0 and angular_axis > 0:
        name = "left"
    elif linear_axis == 0 and angular_axis < 0:
        name = "right"
    elif linear_axis == 0 and angular_axis == 0:
        name = "stop"
    else:
        name = "combined"
    return linear, angular, name


def publish_manual_drive(
    keys: Any = None,
    direction: str | None = None,
    client_seq: int | None = None,
    validate: bool = False,
) -> dict[str, Any]:
    command = _mapping_keys_to_command(keys, direction)
    if len(command) == 2:
        linear, angular = command
        name = str(direction or "drive")
    else:
        linear, angular, name = command
    if abs(linear) < 1e-9 and abs(angular) < 1e-9:
        return stop_robot(client_seq)
    payload = {
        "linear": linear,
        "angular": angular,
        "direction": name,
        "clientSeq": client_seq,
        "validate": bool(validate),
    }
    try:
        result = _wifi_control("manual_drive", payload, timeout=8.5 if validate else 0.8, allow_error=True)
    except Exception:
        ensure_wifi_bridge_running(force=True)
        result = _wifi_control("manual_drive", payload, timeout=8.5 if validate else 1.2, allow_error=True)
    result.setdefault("ok", True)
    result.setdefault("linear", linear)
    result.setdefault("angular", angular)
    result.setdefault("mode", "wifi_mapping_drive")
    result.setdefault("clientSeq", client_seq)
    result.setdefault("speedLimits", get_speed_limits())
    result.setdefault("turnCalibration", get_turn_calibration())
    return result


def publish_drive(linear: float, angular: float, client_seq: int | None = None) -> dict[str, Any]:
    linear, angular = _apply_speed_limits(float(linear), float(angular))
    payload = {"linear": linear, "angular": angular, "clientSeq": client_seq}
    try:
        result = _wifi_control("drive", payload, timeout=0.8)
    except Exception:
        ensure_wifi_bridge_running(force=True)
        result = _wifi_control("drive", payload, timeout=1.2)
    result.setdefault("ok", True)
    result.setdefault("linear", linear)
    result.setdefault("angular", angular)
    result.setdefault("mode", "wifi_drive" if abs(linear) > 1e-9 or abs(angular) > 1e-9 else "wifi_quick_stop")
    result.setdefault("clientSeq", client_seq)
    result.setdefault("speedLimits", get_speed_limits())
    return result


def publish_drive_ssh_legacy(linear: float, angular: float, client_seq: int | None = None) -> dict[str, Any]:
    global _drive_client_seq_floor
    linear = max(-0.42, min(0.42, float(linear)))
    angular = max(-1.6, min(1.6, float(angular)))
    cmd_id = 0
    hard_stop_fallback = False
    session: dict[str, Any] | None = None
    with _drive_lock:
        try:
            session = _ensure_drive_session_unlocked()
            latest_client_seq = int(session.get("latest_client_seq") or _drive_client_seq_floor)
            if client_seq is not None:
                client_seq = int(client_seq)
                if client_seq < latest_client_seq or client_seq < _drive_client_seq_floor:
                    return {
                        "ok": True,
                        "linear": linear,
                        "angular": angular,
                        "mode": "stale_drive_ignored",
                        "clientSeq": client_seq,
                        "stale": True,
                        "ackCount": int(session.get("ack_count") or 0),
                        "lastAck": session.get("last_ack"),
                    }
                session["latest_client_seq"] = client_seq
                _drive_client_seq_floor = max(_drive_client_seq_floor, client_seq)
            cmd_id = int(session.get("next_cmd_id") or 1)
            session["next_cmd_id"] = cmd_id + 1
            line = json.dumps({"cmdId": cmd_id, "linear": linear, "angular": angular}, separators=(",", ":")) + "\n"
            session["stdin"].write(line)
            session["stdin"].flush()
        except Exception:
            _close_drive_session_unlocked()
            if abs(linear) < 1e-9 and abs(angular) < 1e-9:
                hard_stop_fallback = True
            else:
                session = _ensure_drive_session_unlocked()
                if client_seq is not None:
                    session["latest_client_seq"] = max(int(session.get("latest_client_seq") or 0), int(client_seq))
                    _drive_client_seq_floor = max(_drive_client_seq_floor, int(client_seq))
                cmd_id = int(session.get("next_cmd_id") or 1)
                session["next_cmd_id"] = cmd_id + 1
                line = json.dumps({"cmdId": cmd_id, "linear": linear, "angular": angular}, separators=(",", ":")) + "\n"
                session["stdin"].write(line)
                session["stdin"].flush()
    if hard_stop_fallback:
        return hard_stop_robot(client_seq)
    mode = "quick_stop" if abs(linear) < 1e-9 and abs(angular) < 1e-9 else "drive"
    last_ack = session.get("last_ack") if session else None
    return {
        "ok": True,
        "linear": linear,
        "angular": angular,
        "mode": mode,
        "cmdId": cmd_id,
        "clientSeq": client_seq,
        "queued": True,
        "ackCount": int(session.get("ack_count") or 0) if session else 0,
        "lastAck": last_ack,
    }


def warmup_drive() -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = _wifi_control("warmup", timeout=0.5)
    except Exception:
        ensure_wifi_bridge_running()
        result = _wifi_control("warmup", timeout=0.5)
    result.setdefault("ok", True)
    result.setdefault("mode", "wifi_warmup")
    result["ready"] = True
    result["elapsedMs"] = round((time.perf_counter() - started) * 1000, 1)
    return result


def robot_self_test() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def run_check(name: str, func) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            payload = func()
            item = {
                "name": name,
                "ok": bool(payload.get("ok", True)) if isinstance(payload, dict) else True,
                "elapsedMs": round((time.perf_counter() - started) * 1000, 1),
                "payload": payload if isinstance(payload, dict) else {"value": payload},
            }
        except Exception as exc:
            item = {
                "name": name,
                "ok": False,
                "elapsedMs": round((time.perf_counter() - started) * 1000, 1),
                "error": str(exc),
            }
        checks.append(item)
        return item

    def health_probe() -> dict[str, Any]:
        started = time.perf_counter()
        result = ensure_wifi_bridge_running()
        result["healthMs"] = round((time.perf_counter() - started) * 1000, 1)
        return result

    run_check("wifi_bridge", health_probe)
    latency_samples: list[float] = []

    def latency_probe() -> dict[str, Any]:
        for _ in range(3):
            started = time.perf_counter()
            _wifi_control("ping", timeout=0.3)
            latency_samples.append((time.perf_counter() - started) * 1000)
        return {
            "ok": True,
            "samplesMs": [round(value, 1) for value in latency_samples],
            "avgMs": round(sum(latency_samples) / max(1, len(latency_samples)), 1),
            "maxMs": round(max(latency_samples), 1) if latency_samples else None,
        }

    run_check("control_latency", latency_probe)
    run_check("chassis_control", lambda: _wifi_control("chassis_self_test", timeout=8.0, allow_error=True))
    scan_points: list[Any] = []
    def lidar_probe() -> dict[str, Any]:
        scan: dict[str, Any] = {}
        points: Any = None
        deadline = time.perf_counter() + 1.2
        while time.perf_counter() < deadline:
            scan = _wifi_control("scan", timeout=0.8, allow_error=True)
            points = scan.get("points") if isinstance(scan, dict) else None
            if isinstance(points, list) and points:
                break
        if isinstance(points, list) and points:
            scan_points[:] = points
            _remember_robot_distances(points, phase="MS200_SELF_TEST")
            lidar_event, map_event, costmap_event, pointcloud_event, coverage_event = _local_slam.update(points)
            remember_visual("lidar", lidar_event)
            remember_visual("map", map_event)
            remember_visual("costmap", costmap_event)
            remember_visual("pointcloud", pointcloud_event)
            remember_visual("coverage_path", coverage_event)
        return {
            "ok": bool(isinstance(points, list) and points),
            "mode": scan.get("mode") if isinstance(scan, dict) else "wifi_lidar_scan",
            "pointCount": len(points) if isinstance(points, list) else 0,
            "phase": scan.get("phase") if isinstance(scan, dict) else None,
            "error": scan.get("error") if isinstance(scan, dict) else None,
        }

    run_check("lidar_device", lidar_probe)
    now = time.time()
    lidar = latest_visual("lidar")
    slam_map = latest_visual("map")
    pointcloud = latest_visual("pointcloud")
    coverage_path = latest_visual("coverage_path")
    checks.append(
        {
            "name": "lidar_stream",
            "ok": bool(lidar and now - float(lidar.get("time") or 0) < 5.0),
            "elapsedMs": 0.0,
            "ageSec": round(now - float(lidar.get("time") or 0), 2) if lidar else None,
            "payload": {"source": lidar.get("source")} if isinstance(lidar, dict) else {},
        }
    )
    checks.append(
        {
            "name": "slam_map",
            "ok": bool(slam_map),
            "elapsedMs": 0.0,
            "ageSec": round(now - float(slam_map.get("time") or 0), 2) if slam_map else None,
            "payload": {"source": slam_map.get("source")} if isinstance(slam_map, dict) else {},
        }
    )
    checks.append(
        {
            "name": "pointcloud_stream",
            "ok": bool(pointcloud),
            "elapsedMs": 0.0,
            "ageSec": round(now - float(pointcloud.get("time") or 0), 2) if pointcloud else None,
            "payload": {"source": pointcloud.get("source")} if isinstance(pointcloud, dict) else {},
        }
    )
    checks.append(
        {
            "name": "coverage_path_stream",
            "ok": bool(coverage_path),
            "elapsedMs": 0.0,
            "ageSec": round(now - float(coverage_path.get("time") or 0), 2) if coverage_path else None,
            "payload": {"source": coverage_path.get("source")} if isinstance(coverage_path, dict) else {},
        }
    )
    ok = all(bool(item.get("ok")) for item in checks)
    return {
        "ok": ok,
        "mode": "wifi_robot_self_test",
        "checks": checks,
        "latencyAvgMs": round(sum(latency_samples) / max(1, len(latency_samples)), 1) if latency_samples else None,
        "latencyMaxMs": round(max(latency_samples), 1) if latency_samples else None,
        "time": time.time(),
    }


def wifi_control_latency(samples: int = 1) -> dict[str, Any]:
    ensure_wifi_bridge_running()
    count = max(1, min(8, int(samples or 1)))
    values: list[float] = []
    for _ in range(count):
        started = time.perf_counter()
        _wifi_control("ping", timeout=0.35)
        values.append((time.perf_counter() - started) * 1000)
    return {
        "ok": True,
        "mode": "wifi_control_latency",
        "samplesMs": [round(value, 1) for value in values],
        "latencyMs": round(values[-1], 1),
        "latencyAvgMs": round(sum(values) / len(values), 1),
        "latencyMaxMs": round(max(values), 1),
        "time": time.time(),
    }


def robot_sensor_distances() -> dict[str, Any]:
    scan_error: str | None = None
    try:
        scan = _wifi_control("scan", timeout=0.55, allow_error=True)
        points = scan.get("points") if isinstance(scan, dict) else None
        if isinstance(points, list):
            distances = _remember_robot_distances(points, phase="MS200_WIFI_SCAN")
            return {
                "ok": True,
                "mode": "robot_sensor_distances",
                "ms200NearestM": distances.get("ms200NearestM"),
                "pointCount": distances.get("pointCount", 0),
                "phase": distances.get("phase"),
                "time": distances.get("time"),
                "source": "wifi_bridge_scan",
            }
    except Exception as exc:
        scan_error = str(exc)
        _request_wifi_bridge_start()
    with _state_lock:
        cached = dict(_latest_robot_distances)
    return {
        "ok": True,
        "mode": "robot_sensor_distances",
        "ms200NearestM": cached.get("ms200NearestM"),
        "pointCount": cached.get("pointCount", 0),
        "phase": cached.get("phase"),
        "error": cached.get("error") or scan_error,
        "time": cached.get("time"),
        "source": "cached_pending_wifi_bridge",
    }


def _reset_mapping_session(active: bool) -> None:
    with _state_lock:
        _mapping_session["active"] = bool(active)
        _mapping_session["frames"] = []
        _mapping_session["lastFrameTime"] = 0.0
        _mapping_session["startedAt"] = time.time() if active else 0.0


def _append_mapping_frame(points: list[Any], scan: dict[str, Any]) -> None:
    with _state_lock:
        if not bool(_mapping_session.get("active")):
            return
        frame_time = float(scan.get("scanTime") or time.time())
        last_frame_time = float(_mapping_session.get("lastFrameTime") or 0.0)
        if frame_time <= last_frame_time or frame_time - last_frame_time < 0.08:
            return
        motor_status = scan.get("motorStatus") if isinstance(scan.get("motorStatus"), dict) else {}
        frames = _mapping_session.setdefault("frames", [])
        if not isinstance(frames, list):
            frames = []
            _mapping_session["frames"] = frames
        frames.append(
            {
                "time": frame_time,
                "points": list(points[-720:]),
                "motorStatus": dict(motor_status),
            }
        )
        if len(frames) > 2400:
            del frames[: len(frames) - 2400]
        _mapping_session["lastFrameTime"] = frame_time


def start_slam_mapping() -> dict[str, Any]:
    _auto_mapper.disable("SLAM mapping now uses keyboard-sourced drive commands")
    _local_slam.reset()
    clear_visual("map")
    clear_visual("lidar")
    clear_visual("costmap")
    clear_visual("pointcloud")
    clear_visual("coverage_path")
    try:
        ensure_wifi_bridge_running(force=False)
        _wifi_control("scan_mode", {"serial": True}, timeout=1.0, allow_error=True)
        stop = _wifi_control("stop", timeout=1.0, allow_error=True)
    except Exception:
        ensure_wifi_bridge_running(force=True)
        _wifi_control("scan_mode", {"serial": True}, timeout=1.0, allow_error=True)
        stop = _wifi_control("stop", timeout=1.0, allow_error=True)
    _reset_mapping_session(active=True)
    map_event = _local_slam.snapshot()
    coverage_event = _local_slam.coverage_snapshot()
    remember_visual("map", map_event)
    remember_visual("coverage_path", coverage_event)
    return {
        "ok": True,
        "mode": "windows_local_slam_mapping_started",
        "map": map_event,
        "coveragePath": coverage_event,
        "stop": stop,
        "time": time.time(),
    }


def finish_slam_mapping() -> dict[str, Any]:
    stop = stop_robot()
    with _state_lock:
        frames = list(_mapping_session.get("frames") or [])
        started_at = float(_mapping_session.get("startedAt") or 0.0)
        _mapping_session["active"] = False
        _mapping_session["lastFrameTime"] = 0.0
        _mapping_session["startedAt"] = 0.0
        _mapping_session["frames"] = []
    if not frames:
        try:
            scan = _wifi_control("scan", timeout=1.0, allow_error=True)
            points = scan.get("points") if isinstance(scan, dict) else []
            if isinstance(points, list) and points:
                frames.append(
                    {
                        "time": float(scan.get("scanTime") or time.time()) if isinstance(scan, dict) else time.time(),
                        "points": points,
                        "motorStatus": scan.get("motorStatus") if isinstance(scan, dict) else {},
                    }
                )
        except Exception:
            pass
    if not isinstance(frames, list) or not frames:
        return {
            "ok": False,
            "mode": "windows_local_slam_mapping_empty",
            "frameCount": 0,
            "stop": stop,
            "error": "empty scan batch",
        }
    _local_slam.reset()
    last_time: float | None = None
    ingested = 0
    point_count = 0
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        frame_time = float(frame.get("time") or 0.0)
        points = frame.get("points")
        motor_status = frame.get("motorStatus")
        if isinstance(motor_status, dict) and last_time is not None and frame_time > last_time:
            try:
                _local_slam.update_robot_motion(
                    float(motor_status.get("linear") or 0.0),
                    float(motor_status.get("angular") or 0.0),
                    frame_time - last_time,
                )
            except Exception:
                pass
        if isinstance(points, list) and points:
            _local_slam.ingest(points)
            ingested += 1
            point_count += len(points)
            _remember_robot_distances(points, phase="MS200_BATCH")
        if frame_time:
            last_time = frame_time
    lidar_event, map_event, costmap_event, pointcloud_event, coverage_event = _local_slam.render_events()
    remember_visual("lidar", lidar_event)
    remember_visual("map", map_event)
    remember_visual("costmap", costmap_event)
    remember_visual("pointcloud", pointcloud_event)
    remember_visual("coverage_path", coverage_event)
    return {
        "ok": ingested > 0,
        "mode": "windows_local_slam_mapping_finished",
        "durationSec": round(time.time() - started_at, 3) if started_at else None,
        "frameCount": len(frames),
        "ingestedFrames": ingested,
        "pointCount": point_count,
        "map": map_event,
        "lidar": lidar_event,
        "costmap": costmap_event,
        "pointcloud": pointcloud_event,
        "coveragePath": coverage_event,
        "stop": stop,
    }

def module_feedback_beep() -> dict[str, Any]:
    try:
        result = _wifi_control("beep", timeout=0.45, allow_error=True)
    except Exception as exc:
        return {"ok": False, "mode": "wifi_buzzer_feedback", "error": str(exc)}
    result.setdefault("ok", True)
    result.setdefault("mode", "wifi_buzzer_feedback")
    return result


def _wait_for_ack(session: dict[str, Any], cmd_id: int, timeout_sec: float = 0.35) -> dict[str, Any] | None:
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        ack = session.get("acks_by_id", {}).get(cmd_id)
        if ack is not None:
            return ack
        time.sleep(0.01)
    return session.get("acks_by_id", {}).get(cmd_id)


def hard_stop_robot(client_seq: int | None = None) -> dict[str, Any]:
    payload = {"clientSeq": client_seq}
    try:
        result = _wifi_control("hard_stop", payload, timeout=1.5)
    except Exception:
        ensure_wifi_bridge_running(force=True)
        result = _wifi_control("hard_stop", payload, timeout=2.0)
    result.setdefault("ok", True)
    result.setdefault("linear", 0.0)
    result.setdefault("angular", 0.0)
    result.setdefault("mode", "wifi_hard_stop")
    result.setdefault("clientSeq", client_seq)
    return result


def hard_stop_robot_ssh_legacy(client_seq: int | None = None) -> dict[str, Any]:
    global _drive_client_seq_floor
    with _drive_lock:
        if client_seq is not None:
            _drive_client_seq_floor = max(_drive_client_seq_floor, int(client_seq))
        _close_drive_session_unlocked()
        _prepare_container()
        _engage_emergency_stop()
        kill_code, _, kill_error = _run_remote(_docker_exec(KILL_DRIVE_COMMAND), timeout=10)
        if kill_code != 0:
            raise RuntimeError(kill_error or "清理小车控制进程失败")
        code, out, error = _run_remote(_docker_exec("python3 -u -c " + shlex.quote(HARD_STOP_SCRIPT)), timeout=20)
        if code != 0:
            raise RuntimeError(error or out or "强制停止失败")
    return {
        "ok": True,
        "linear": 0.0,
        "angular": 0.0,
        "mode": "hard_stop",
        "clientSeq": client_seq,
        "stopFrames": 40,
        "stopDurationMs": 800,
    }


def stop_robot(client_seq: int | None = None) -> dict[str, Any]:
    payload = {"clientSeq": client_seq}
    try:
        result = _wifi_control("stop", payload, timeout=1.2)
    except Exception:
        ensure_wifi_bridge_running(force=True)
        result = _wifi_control("stop", payload, timeout=1.8)
    result.setdefault("ok", True)
    result.setdefault("linear", 0.0)
    result.setdefault("angular", 0.0)
    result.setdefault("mode", "wifi_quick_stop")
    result.setdefault("clientSeq", client_seq)
    return result


def stop_robot_ssh_legacy(client_seq: int | None = None) -> dict[str, Any]:
    global _drive_client_seq_floor
    session: dict[str, Any] | None = None
    cmd_id = 0
    with _drive_lock:
        session = _ensure_drive_session_unlocked()
        if client_seq is not None:
            client_seq = int(client_seq)
            latest_client_seq = int(session.get("latest_client_seq") or _drive_client_seq_floor)
            session["latest_client_seq"] = max(latest_client_seq, client_seq)
            _drive_client_seq_floor = max(_drive_client_seq_floor, client_seq)
        cmd_id = int(session.get("next_cmd_id") or 1)
        session["next_cmd_id"] = cmd_id + 1
        line = json.dumps({"cmdId": cmd_id, "linear": 0.0, "angular": 0.0}, separators=(",", ":")) + "\n"
        session["stdin"].write(line)
        session["stdin"].flush()
    ack = _wait_for_ack(session, cmd_id) if session else None
    if not isinstance(ack, dict) or abs(float(ack.get("linear", 1.0))) > 1e-9 or abs(float(ack.get("angular", 1.0))) > 1e-9:
        return hard_stop_robot(client_seq)
    return {
        "ok": True,
        "linear": 0.0,
        "angular": 0.0,
        "mode": "quick_stop",
        "cmdId": cmd_id,
        "clientSeq": client_seq,
        "ackCount": int(session.get("ack_count") or 0) if session else 0,
        "lastAck": ack,
    }


def _ensure_slam_stack() -> dict[str, Any]:
    """Use the bridge's MS200 serial stream; keep SLAM computation local."""
    ensure_wifi_bridge_running(force=False)
    try:
        _wifi_control("release_board", timeout=1.0, allow_error=True)
    except Exception:
        pass
    _prepare_container()
    command = (
        "source /home/ubuntu/ros2_ws/.typerc >/dev/null 2>&1 || true; "
        "source /opt/ros/humble/setup.bash >/dev/null 2>&1; "
        "source /home/ubuntu/ros2_ws/install/local_setup.bash >/dev/null 2>&1; "
        "source /home/ubuntu/third_party_ros2/third_party_ws/install/local_setup.bash >/dev/null 2>&1; "
        "pkill -f '[r]os2 launch slam' || true; "
        "pkill -f '[s]ync_slam_toolbox_node' || true; "
        "pkill -f '[r]tabmap' || true; "
        "pkill -f '[o]radar_scan' || true; "
        "pkill -f '[l]dlidar_stl_ros2_node' || true; "
        "true"
    )
    code, stdout, stderr = _run_remote(_docker_exec(command), timeout=20)
    if code != 0:
        raise RuntimeError(stderr or stdout or "failed to release MS200 serial stack")
    scan_mode = _wifi_control("scan_mode", {"serial": True}, timeout=1.0, allow_error=True)
    return {
        "ok": True,
        "mode": "mentorpi_ms200_serial_stream_windows_slam",
        "remoteRosSlam": False,
        "windowsLocalSlam": True,
        "scanSource": "MS200 bridge serial",
        "scanMode": scan_mode,
        "mapSource": "windows-local-slam",
        "costmapSource": "windows-local-costmap-inflation",
    }


def clear_slam() -> dict[str, Any]:
    _auto_mapper.disable("自动建图已清空")
    _local_slam.reset()
    clear_visual("map")
    clear_visual("lidar")
    clear_visual("pointcloud")
    clear_visual("coverage_path")
    map_event = _local_slam.snapshot()
    coverage_event = _local_slam.coverage_snapshot()
    remember_visual("map", map_event)
    remember_visual("coverage_path", coverage_event)
    return {"ok": True, "mode": "local_windows_slam_cleared", "map": map_event, "coveragePath": coverage_event}


def save_current_map(map_name: str = REMOTE_MAP_NAME) -> dict[str, Any]:
    safe_name = "".join(ch for ch in map_name if ch.isalnum() or ch in {"_", "-"}) or REMOTE_MAP_NAME
    local_path = _local_slam.save_map(f"slam_map_{safe_name}")
    pointcloud_path = _local_slam.save_pointcloud(f"slam_pointcloud_{safe_name}")
    coverage_path = _local_slam.save_coverage_path(f"slam_coverage_path_{safe_name}")
    return {
        "ok": True,
        "mode": "local_windows_slam",
        "localImage": str(local_path),
        "pointcloudImage": str(pointcloud_path),
        "coveragePathImage": str(coverage_path),
        "mapMeta": _local_slam.map_metadata(),
    }


def send_goal(
    x: float,
    y: float,
    pixel_x: float | None = None,
    pixel_y: float | None = None,
    planner: str = "astar",
) -> dict[str, Any]:
    local_path, path_points, planner_name, path_world = _local_slam.plan_to_world(
        float(x),
        float(y),
        pixel_x=pixel_x,
        pixel_y=pixel_y,
        planner=planner,
    )
    return {
        "ok": True,
        "mode": f"mentorpi_nav2_{planner_name}_plan",
        "planner": planner_name,
        "x": float(x),
        "y": float(y),
        "pathPoints": path_points,
        "pathWorld": path_world,
        "localImage": str(local_path),
    }


def navigate_to_goal(
    x: float,
    y: float,
    pixel_x: float | None = None,
    pixel_y: float | None = None,
    planner: str = "astar",
) -> dict[str, Any]:
    plan = send_goal(x, y, pixel_x=pixel_x, pixel_y=pixel_y, planner=planner)
    native_navigation: dict[str, Any] | None = None
    local_follow: dict[str, Any] | None = None
    try:
        limits = get_speed_limits()
        local_follow = _wifi_control(
            "follow_path",
            {
                "points": plan.get("pathWorld") or [],
                "linearLimit": float(limits.get("linear") or DEFAULT_LINEAR_LIMIT),
                "angularLimit": float(limits.get("angular") or DEFAULT_ANGULAR_LIMIT),
            },
            timeout=1.0,
            allow_error=True,
        )
    except Exception as exc:
        local_follow = {"ok": False, "mode": "wifi_local_path_follow_error", "error": str(exc)}
    path_points = int(plan.get("pathPoints") or 0)
    distance_m = path_points * _local_slam.resolution
    limits = get_speed_limits()
    linear_limit = max(0.04, float(limits.get("linear") or DEFAULT_LINEAR_LIMIT))
    move_seconds = min(3.0, max(0.0, distance_m / linear_limit))
    plan.update(
        {
            "mode": f"mentorpi_nav2_{plan.get('planner', 'astar')}_goal_sent",
            "distanceM": round(distance_m, 3),
            "moveSeconds": round(move_seconds, 3),
            "speedLimits": limits,
            "nativeNavigation": native_navigation,
            "localFollow": local_follow,
            "drive": None,
            "stop": None,
        }
    )
    return plan


def save_latest_visual(kind: str, prefix: str, pixel_x: float | None = None, pixel_y: float | None = None) -> Path | None:
    visual = latest_visual(kind)
    if not visual or not visual.get("dataUrl"):
        return None
    data_url = str(visual["dataUrl"])
    if "," not in data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    session = ROBOT_RESULTS_ROOT / datetime.now().strftime("%Y%m%d")
    session.mkdir(parents=True, exist_ok=True)
    output = session / f"{prefix}_{datetime.now().strftime('%H%M%S')}.jpg"
    if pixel_x is None or pixel_y is None:
        output.write_bytes(raw)
        return output
    try:
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            output.write_bytes(raw)
            return output
        px = int(max(0, min(image.shape[1] - 1, float(pixel_x))))
        py = int(max(0, min(image.shape[0] - 1, float(pixel_y))))
        start = (image.shape[1] // 2, image.shape[0] - 18)
        cv2.line(image, start, (px, py), (0, 140, 255), 3)
        cv2.circle(image, (px, py), 8, (0, 0, 255), -1)
        cv2.imwrite(str(output), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return output
    except Exception:
        output.write_bytes(raw)
        return output
