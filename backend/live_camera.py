from __future__ import annotations

import json
import shlex
import shutil
import struct
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.config import SSH_HOST, SSH_PASSWORD, SSH_PORT, SSH_USERNAME


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "best.pt"
RESULTS_ROOT = BASE_DIR / "results"
LIVE_CACHE_DIR = RESULTS_ROOT / "_live_camera_cache"
EDGE_LIVE_RESULTS_ROOT = "/home/pi/RAICOM/live_results"
SNAPSHOT_UPLOAD_TARGET = 20
IMAGE_EXT = ".jpg"
ROS_RGB_TOPIC = "/aurora/rgb/image_raw"
REMOTE_AURORA_STREAM_VERSION = "self-contained-camera-launcher-v6"
_ros_camera_started = False
REMOTE_CAPTURE_COMMAND = r"""
if command -v libcamera-jpeg >/dev/null 2>&1; then
  libcamera-jpeg -n -t 1 --width 1280 --height 720 -o -
elif command -v rpicam-jpeg >/dev/null 2>&1; then
  rpicam-jpeg -n -t 1 --width 1280 --height 720 -o -
elif command -v fswebcam >/dev/null 2>&1; then
  fswebcam --no-banner -r 1280x720 -
else
  echo "未找到 libcamera-jpeg/rpicam-jpeg/fswebcam 摄像头抓图命令" >&2
  exit 127
fi
""".strip()

ROS_CAPTURE_PY = r"""
import sys
import time

import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import Image

topic = "/aurora/rgb/image_raw"
deadline = time.time() + 6.0
frame = {}

def convert(msg):
    enc = (msg.encoding or "").lower()
    if not msg.data or msg.width == 0 or msg.height == 0:
        raise RuntimeError("empty ROS image")
    if enc in ("rgb8", "bgr8", "8uc3", "bgr888", "rgb888"):
        channels = 3
    elif enc in ("bgra8", "rgba8"):
        channels = 4
    else:
        raise RuntimeError(f"unsupported ROS image encoding: {msg.encoding}")
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    row_bytes = int(msg.step)
    expected = int(msg.height) * row_bytes
    if arr.size < expected:
        raise RuntimeError("ROS image buffer is shorter than expected")
    image = arr[:expected].reshape((int(msg.height), row_bytes // channels, channels))[:, : int(msg.width), :]
    if channels == 4:
        image = image[:, :, :3]
    if enc in ("rgb8", "rgb888", "rgba8"):
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return encoded.tobytes()

def callback(msg):
    if not frame:
        frame["data"] = convert(msg)
        frame["meta"] = f"{msg.width}x{msg.height} {msg.encoding}"

rclpy.init()
node = rclpy.create_node("raicom_rgb_snapshot")
node.create_subscription(Image, topic, callback, 10)
try:
    while time.time() < deadline and not frame:
        rclpy.spin_once(node, timeout_sec=0.2)
finally:
    node.destroy_node()
    rclpy.shutdown()

if not frame:
    print(f"no ROS image received from {topic}", file=sys.stderr)
    raise SystemExit(2)
print(frame["meta"], file=sys.stderr)
sys.stdout.buffer.write(frame["data"])
""".strip()

AURORA_RGB_CAPTURE_CPP = r'''
#include <arpa/inet.h>
#include <unistd.h>

#include <iostream>
#include <memory>
#include <vector>

#include "deptrum/device.h"
#include "deptrum/stream.h"
#include "deptrum/aurora900_series.h"
#include "opencv2/opencv.hpp"

using namespace deptrum;
using namespace deptrum::stream;

bool write_all(int fd, const uint8_t* data, size_t size) {
  while (size > 0) {
    ssize_t written = write(fd, data, size);
    if (written <= 0) {
      return false;
    }
    data += written;
    size -= static_cast<size_t>(written);
  }
  return true;
}

int main() {
  int frame_fd = dup(STDOUT_FILENO);
  if (frame_fd < 0) {
    return 1;
  }
  freopen("/home/ubuntu/.raicom_camera/raicom_aurora_rgb_stream.log", "a", stdout);
  setvbuf(stdout, nullptr, _IONBF, 0);

  DeviceManager::GetInstance()->RegisterDeviceConnectedCallback();

  std::vector<DeviceInformation> devices;
  int ret = DeviceManager::GetInstance()->GetDeviceList(devices);
  if (ret != 0 || devices.empty()) {
    std::cerr << "no aurora device, ret=" << ret << std::endl;
    return 2;
  }

  auto device = DeviceManager::GetInstance()->CreateDevice(devices[0]);
  if (!device) {
    std::cerr << "create device failed" << std::endl;
    return 3;
  }
  ret = device->Open();
  if (ret != 0) {
    std::cerr << "open device failed, ret=" << ret << std::endl;
    return 4;
  }

  std::vector<std::tuple<FrameMode, FrameMode, FrameMode>> modes;
  ret = device->GetSupportedFrameMode(modes);
  if (ret != 0 || modes.empty()) {
    std::cerr << "get modes failed, ret=" << ret << std::endl;
    return 5;
  }
  int mode_index = modes.size() > 2 ? 2 : int(modes.size() - 1);
  ret = device->SetMode(std::get<0>(modes[mode_index]),
                        std::get<1>(modes[mode_index]),
                        std::get<2>(modes[mode_index]));
  if (ret != 0) {
    std::cerr << "set mode failed, ret=" << ret << std::endl;
    return 6;
  }

  const std::string name = device->GetDeviceName();
  if (name == "Aurora930" || name == "Aurora932" || name == "Aurora936") {
    auto aurora = std::dynamic_pointer_cast<Aurora900>(device);
    if (aurora) {
      aurora->SetIrFps(15);
      aurora->SwitchAlignedMode(false);
    }
  }

  Stream* stream = nullptr;
  ret = device->CreateStream(stream, {StreamType::kRgb});
  if (ret != 0 || stream == nullptr) {
    std::cerr << "create rgb stream failed, ret=" << ret << std::endl;
    return 7;
  }
  ret = stream->Start();
  if (ret != 0) {
    std::cerr << "start rgb stream failed, ret=" << ret << std::endl;
    device->DestroyStream(stream);
    return 8;
  }

  StreamFrames frames;
  while (true) {
    ret = stream->GetFrames(frames, 1500);
    if (ret != 0) {
      std::cerr << "get frames ret=" << ret << std::endl;
      continue;
    }
    std::shared_ptr<deptrum::stream::StreamFrame> latest_rgb_frame = nullptr;
    for (int i = frames.count - 1; i >= 0; --i) {
      auto candidate = frames.frame_ptr[i];
      if (candidate && candidate->data && candidate->size > 0 &&
          candidate->frame_type == FrameType::kRgbFrame) {
        latest_rgb_frame = candidate;
        break;
      }
    }
    if (!latest_rgb_frame) {
      continue;
    }
    auto frame = latest_rgb_frame;
      cv::Mat bgr;
      if (frame->rows * frame->cols * 3 / 2 == frame->size) {
        cv::Mat yuv(frame->rows * 3 / 2, frame->cols, CV_8UC1, frame->data.get());
        cv::cvtColor(yuv, bgr, cv::COLOR_YUV2BGR_NV12);
      } else if (frame->rows * frame->cols * 3 == frame->size) {
        bgr = cv::Mat(frame->rows, frame->cols, CV_8UC3, frame->data.get()).clone();
      } else {
        std::cerr << "unexpected rgb size rows=" << frame->rows
                  << " cols=" << frame->cols << " size=" << frame->size << std::endl;
        continue;
      }
      std::vector<uchar> encoded;
      if (!cv::imencode(".jpg", bgr, encoded, {cv::IMWRITE_JPEG_QUALITY, 82})) {
        std::cerr << "encode jpeg failed" << std::endl;
        stream->Stop();
        device->DestroyStream(stream);
        return 9;
      }
      uint32_t frame_size = htonl(static_cast<uint32_t>(encoded.size()));
      if (!write_all(frame_fd, reinterpret_cast<uint8_t*>(&frame_size), sizeof(frame_size)) ||
          !write_all(frame_fd, encoded.data(), encoded.size())) {
        stream->Stop();
        device->DestroyStream(stream);
        return 0;
      }
  }

  stream->Stop();
  device->DestroyStream(stream);
  std::cerr << "no rgb frame received" << std::endl;
  return 10;
}
'''.strip()


def _aurora_launcher_script() -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
version={shlex.quote(REMOTE_AURORA_STREAM_VERSION)}
work_dir=/home/ubuntu/.raicom_camera
source_path=$work_dir/raicom_aurora_rgb_capture.cpp
binary_path=$work_dir/raicom_aurora_rgb_stream
version_path=$work_dir/raicom_aurora_rgb_stream.version
base=/home/ubuntu/third_party_ros2/third_party_ws/src/deptrum-ros-driver-aurora930/ext/deptrum-stream-aurora900-linux-aarch64-v1.1.22-18.04

mkdir -p "$work_dir"
cat > "$source_path" <<'RAICOM_AURORA_CAPTURE_CPP'
{AURORA_RGB_CAPTURE_CPP}
RAICOM_AURORA_CAPTURE_CPP

if [ ! -x "$binary_path" ] || [ "$(cat "$version_path" 2>/dev/null || true)" != "$version" ]; then
  cd "$work_dir"
  g++ -std=c++14 "$source_path" -o "$binary_path" \\
    -I"$base/include" -I"$base/samples/src" \\
    -Wl,-rpath,"$base/samples/bin" \\
    $(pkg-config --cflags --libs opencv4) \\
    "$base/samples/bin/libdeptrum_stream_aurora900.so.1.1.22" -lpthread -ldl \\
    >> "$work_dir/raicom_aurora_launcher.log" 2>&1
  printf '%s' "$version" > "$version_path"
fi

if [ "${{1:-}}" = "--prepare" ]; then
  exit 0
fi

exec "$binary_path"
"""

_model: Any | None = None
_model_warmed = False
_state_lock = threading.Lock()
_camera_capture_lock = threading.Lock()
_snapshot_upload_lock = threading.Lock()
_snapshot_upload_started: set[str] = set()
_latest: dict[str, Any] | None = None
_active_run_dir: Path | None = None
_remote_run_dir: str | None = None
_aurora_capture_ready = False
_aurora_stream_client: Any | None = None
_aurora_stream_stdout: Any | None = None
_aurora_stream_stderr: Any | None = None


def _load_model() -> Any:
    global _model
    if _model is None:
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("未安装 ultralytics，无法在本机执行模型推理。") from exc
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"未找到本机模型文件：{MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
    return _model


def warmup_model() -> None:
    global _model_warmed
    model = _load_model()
    if _model_warmed:
        return
    try:
        import numpy as np

        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        model(dummy, imgsz=640, task="detect", verbose=False)
    except Exception:
        pass
    _model_warmed = True


def _ssh_client():
    try:
        import paramiko
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("未安装 paramiko，无法通过 SSH 访问树莓派摄像头。") from exc

    last_error: Exception | None = None
    for _ in range(3):
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                hostname=SSH_HOST,
                port=int(SSH_PORT),
                username=SSH_USERNAME,
                password=SSH_PASSWORD,
                timeout=15,
                banner_timeout=15,
                auth_timeout=15,
            )
            return client
        except Exception as exc:
            last_error = exc
            try:
                client.close()
            except Exception:
                pass
    raise RuntimeError(f"无法连接树莓派 SSH：{last_error}") from last_error


def _run_remote(client: Any, command: str, timeout: float = 12) -> tuple[int, bytes, str]:
    transport = client.get_transport()
    if transport is None or not transport.is_active():
        raise RuntimeError("SSH transport is not active")
    channel = transport.open_session(timeout=timeout)
    channel.settimeout(timeout)
    channel.exec_command(command)
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    deadline = time.monotonic() + timeout
    while True:
        while channel.recv_ready():
            out_chunks.append(channel.recv(65536))
        while channel.recv_stderr_ready():
            err_chunks.append(channel.recv_stderr(65536))
        if channel.exit_status_ready():
            break
        if time.monotonic() > deadline:
            channel.close()
            raise TimeoutError(f"remote command timed out after {timeout}s: {command[:160]}")
    while channel.recv_ready():
        out_chunks.append(channel.recv(65536))
    while channel.recv_stderr_ready():
        err_chunks.append(channel.recv_stderr(65536))
    code = channel.recv_exit_status()
    error = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
    return code, b"".join(out_chunks), error


def _ensure_ros_camera_started(client: Any) -> None:
    global _ros_camera_started
    if _ros_camera_started:
        return
    command = r"""
docker start MentorPi >/dev/null 2>&1 || true
docker exec -d MentorPi bash -lc '
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///etc/cyclonedds/config.xml
source /opt/ros/humble/setup.bash
source /home/ubuntu/third_party_ros2/third_party_ws/install/setup.bash
source /home/ubuntu/ros2_ws/install/setup.bash
if ! pgrep -x aurora930_node >/dev/null 2>&1; then
  nohup ros2 launch deptrum-ros-driver-aurora930 aurora930_launch.py rgb_enable:=true ir_enable:=false depth_enable:=false point_cloud_enable:=false rgbd_enable:=false resolution_mode_index:=2 stream_sdk_log_enable:=true >/tmp/aurora930_launch.log 2>&1 &
fi
'
""".strip()
    code, _, error = _run_remote(client, command, timeout=10)
    if code != 0:
        raise RuntimeError(error or "启动 MentorPi/Aurora 摄像头容器失败")
    _ros_camera_started = True


def _ensure_aurora_capture_binary(client: Any) -> None:
    global _aurora_capture_ready

    def upload_launcher() -> None:
        sftp = client.open_sftp()
        try:
            with sftp.file("/tmp/raicom_start_aurora_rgb_stream.sh", "w") as remote:
                remote.write(_aurora_launcher_script())
        finally:
            sftp.close()

    def deploy_once() -> tuple[int, str]:
        commands = [
            ("docker start MentorPi >/dev/null 2>&1 || true", 20),
            ("docker cp /tmp/raicom_start_aurora_rgb_stream.sh MentorPi:/tmp/raicom_start_aurora_rgb_stream.sh", 20),
        ]
        last_code = 0
        last_error = ""
        for command, timeout in commands:
            last_code, _, last_error = _run_remote(client, command, timeout=timeout)
            if last_code != 0:
                return last_code, last_error
        return last_code, last_error

    upload_launcher()
    try:
        code, error = deploy_once()
    except TimeoutError as exc:
        code, error = 124, str(exc)
    if code == 126 or "stopped state" in (error or "").lower():
        _close_aurora_stream()
        _run_remote(client, "docker restart MentorPi >/dev/null", timeout=60)
        upload_launcher()
        code, error = deploy_once()
    elif code == 124:
        _close_aurora_stream()
        _run_remote(client, "docker restart MentorPi >/dev/null", timeout=60)
        upload_launcher()
        code, error = deploy_once()
    if code != 0:
        _aurora_capture_ready = False
        raise RuntimeError(error or f"Aurora SDK 启动脚本部署失败，退出码 {code}")
    _aurora_capture_ready = True


def _close_aurora_stream() -> None:
    global _aurora_stream_client, _aurora_stream_stdout, _aurora_stream_stderr
    for handle in (_aurora_stream_stdout, _aurora_stream_stderr):
        try:
            if handle is not None:
                handle.close()
        except Exception:
            pass
    try:
        if _aurora_stream_client is not None:
            _aurora_stream_client.close()
    except Exception:
        pass
    _aurora_stream_client = None
    _aurora_stream_stdout = None
    _aurora_stream_stderr = None


def close_camera_stream() -> None:
    with _camera_capture_lock:
        _close_aurora_stream()


def _restart_camera_container_unlocked() -> None:
    _close_aurora_stream()
    client = _ssh_client()
    try:
        _run_remote(client, "docker restart MentorPi >/dev/null", timeout=60)
    finally:
        client.close()


def restart_camera_container() -> None:
    with _camera_capture_lock:
        _restart_camera_container_unlocked()


def _read_exact(stream: Any, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    channel = getattr(stream, "channel", None)
    while remaining > 0:
        chunk = channel.recv(remaining) if channel is not None else stream.read(remaining)
        if not chunk:
            raise RuntimeError("Aurora RGB stream closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _ensure_aurora_stream_locked() -> Any:
    global _aurora_capture_ready, _aurora_stream_client, _aurora_stream_stdout, _aurora_stream_stderr
    if _aurora_stream_client is not None and _aurora_stream_stdout is not None:
        channel = _aurora_stream_stdout.channel
        if not channel.closed and not channel.exit_status_ready():
            return _aurora_stream_stdout
        _close_aurora_stream()

    client = _ssh_client()
    try:
        _ensure_aurora_capture_binary(client)
        stdin, stdout, stderr = client.exec_command(
            "docker exec MentorPi bash -lc 'bash /tmp/raicom_start_aurora_rgb_stream.sh'",
            timeout=12,
        )
        stdin.close()
        stdout.channel.settimeout(12)
        _aurora_stream_client = client
        _aurora_stream_stdout = stdout
        _aurora_stream_stderr = stderr
        return stdout
    except Exception:
        _aurora_capture_ready = False
        client.close()
        raise


def prepare_live_runtime() -> None:
    warmup_model()
    prepare_camera_runtime()


def prepare_camera_runtime() -> None:
    client = _ssh_client()
    try:
        _ensure_aurora_capture_binary(client)
    finally:
        client.close()


def _fetch_ros_camera_jpeg(client: Any) -> bytes:
    _ensure_ros_camera_started(client)
    inner = (
        "export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; "
        "export CYCLONEDDS_URI=file:///etc/cyclonedds/config.xml; "
        "source /opt/ros/humble/setup.bash; "
        "source /home/ubuntu/third_party_ros2/third_party_ws/install/setup.bash; "
        "source /home/ubuntu/ros2_ws/install/setup.bash; "
        f"python3 -c {shlex.quote(ROS_CAPTURE_PY)}"
    )
    command = "docker exec MentorPi bash -lc " + shlex.quote(inner)
    code, data, error = _run_remote(client, command, timeout=12)
    if code != 0 or not data.startswith(b"\xff\xd8"):
        raise RuntimeError(error or f"未从 ROS 话题 {ROS_RGB_TOPIC} 收到有效 JPEG")
    return data


def _fetch_aurora_sdk_jpeg() -> bytes:
    def read_frame(stdout: Any) -> bytes:
        frame_size = struct.unpack("!I", _read_exact(stdout, 4))[0]
        if frame_size <= 0 or frame_size > 5_000_000:
            raise RuntimeError(f"Aurora RGB stream returned invalid frame size: {frame_size}")
        data = _read_exact(stdout, frame_size)
        if not data.startswith(b"\xff\xd8"):
            raise RuntimeError("Aurora RGB stream returned non-JPEG frame")
        return data

    last_error: Exception | None = None
    for _ in range(3):
        try:
            stdout = _ensure_aurora_stream_locked()
            data = read_frame(stdout)
            channel = getattr(stdout, "channel", None)
            drained = 0
            while channel is not None and channel.recv_ready() and drained < 32:
                data = read_frame(stdout)
                drained += 1
            return data
        except Exception as exc:
            last_error = exc
            _close_aurora_stream()
            text = str(exc).lower()
            if "1667329646" in text or "stopped state" in text or "cannot exec" in text:
                _restart_camera_container_unlocked()
    raise RuntimeError(str(last_error) if last_error else "Aurora RGB stream failed")


def _fetch_remote_jpeg() -> bytes:
    with _camera_capture_lock:
        try:
            return _fetch_aurora_sdk_jpeg()
        except Exception as exc:
            _close_aurora_stream()
            raise RuntimeError(f"Aurora SDK 抓帧失败：{exc}") from exc


def _remote_run_path(run_dir: Path) -> str:
    return f"{EDGE_LIVE_RESULTS_ROOT}/{run_dir.name}"


def _remote_join(*parts: str) -> str:
    cleaned = [part.strip("/") for part in parts if part]
    if not cleaned:
        return ""
    prefix = "/" if str(parts[0]).startswith("/") else ""
    return prefix + "/".join(cleaned)


def _remote_snapshot_paths(run_dir: Path, record: dict[str, Any], source_path: Path, annotated_path: Path) -> dict[str, str]:
    remote_run = _remote_run_path(run_dir)
    return {
        "remote_source_path": _remote_join(remote_run, "snapshots/original", source_path.name),
        "remote_annotated_path": _remote_join(remote_run, "snapshots/annotated", annotated_path.name),
        "remote_prediction_path": _remote_join(remote_run, "predictions", f"{record['image_id']}.json"),
        "remote_summary_path": _remote_join(remote_run, "predictions", "summary.json"),
    }


def _upload_snapshot_files(run_dir: Path, record: dict[str, Any], source_path: Path, annotated_path: Path) -> None:
    remote_paths = _remote_snapshot_paths(run_dir, record, source_path, annotated_path)
    remote_run = _remote_run_path(run_dir)

    client = _ssh_client()
    try:
        mkdir_cmd = "mkdir -p " + " ".join(
            shlex.quote(path)
            for path in [
                _remote_join(remote_run, "snapshots/original"),
                _remote_join(remote_run, "snapshots/annotated"),
                _remote_join(remote_run, "predictions"),
            ]
        )
        code, _, error = _run_remote(client, mkdir_cmd, timeout=8)
        if code != 0:
            raise RuntimeError(error or "创建树莓派结果目录失败")
        sftp = client.open_sftp()
        try:
            sftp.put(str(source_path), remote_paths["remote_source_path"])
            sftp.put(str(annotated_path), remote_paths["remote_annotated_path"])
            local_prediction = run_dir / "predictions" / f"{record['image_id']}.json"
            local_summary = run_dir / "predictions" / "summary.json"
            if local_prediction.is_file():
                sftp.put(str(local_prediction), remote_paths["remote_prediction_path"])
            if local_summary.is_file():
                sftp.put(str(local_summary), remote_paths["remote_summary_path"])
        finally:
            sftp.close()
    finally:
        client.close()


def _upload_snapshot_batch(run_dir: Path, records: list[dict[str, Any]]) -> None:
    remote_run = _remote_run_path(run_dir)
    client = _ssh_client()
    try:
        mkdir_cmd = "mkdir -p " + " ".join(
            shlex.quote(path)
            for path in [
                _remote_join(remote_run, "snapshots/original"),
                _remote_join(remote_run, "snapshots/annotated"),
                _remote_join(remote_run, "predictions"),
            ]
        )
        code, _, error = _run_remote(client, mkdir_cmd, timeout=12)
        if code != 0:
            raise RuntimeError(error or "创建树莓派结果目录失败")

        sftp = client.open_sftp()
        try:
            for record in records:
                source_path = Path(str(record.get("source_path") or ""))
                annotated_path = Path(str((record.get("outputs") or {}).get("annotated") or ""))
                if not source_path.is_file() or not annotated_path.is_file():
                    continue
                remote_paths = _remote_snapshot_paths(run_dir, record, source_path, annotated_path)
                sftp.put(str(source_path), remote_paths["remote_source_path"])
                sftp.put(str(annotated_path), remote_paths["remote_annotated_path"])
                local_prediction = run_dir / "predictions" / f"{record['image_id']}.json"
                if local_prediction.is_file():
                    sftp.put(str(local_prediction), remote_paths["remote_prediction_path"])
            local_summary = run_dir / "predictions" / "summary.json"
            if local_summary.is_file():
                sftp.put(str(local_summary), _remote_join(remote_run, "predictions", "summary.json"))
        finally:
            sftp.close()
    finally:
        client.close()


def _schedule_snapshot_batch_upload(run_dir: Path, records: list[dict[str, Any]]) -> bool:
    run_key = str(run_dir.resolve())
    with _snapshot_upload_lock:
        if run_key in _snapshot_upload_started:
            return False
        _snapshot_upload_started.add(run_key)

    def worker() -> None:
        try:
            _upload_snapshot_batch(run_dir, records)
            print(f"RAICOM snapshot upload: {len(records)} frames uploaded to {_remote_run_path(run_dir)}")
        except Exception as exc:
            with _snapshot_upload_lock:
                _snapshot_upload_started.discard(run_key)
            print(f"RAICOM snapshot upload: failed ({exc})")

    threading.Thread(target=worker, daemon=True).start()
    return True


def ensure_snapshot_batch_uploaded(run_dir: Path, limit: int = SNAPSHOT_UPLOAD_TARGET) -> dict[str, Any]:
    records = _load_summary(run_dir)
    if len(records) < limit:
        return {
            "ready": False,
            "scheduled": False,
            "record_count": len(records),
            "target_count": limit,
            "remote_run": _remote_run_path(run_dir),
            "reason": "not_enough_records",
        }
    batch = [dict(item) for item in records[:limit]]
    scheduled = _schedule_snapshot_batch_upload(run_dir, batch)
    return {
        "ready": True,
        "scheduled": scheduled,
        "record_count": len(records),
        "target_count": limit,
        "remote_run": _remote_run_path(run_dir),
        "reason": "scheduled" if scheduled else "already_scheduled",
    }


def _class_counts(result: Any, class_names: dict[int, str] | list[str]) -> dict[str, int]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "cls", None) is None:
        return {}
    indices = [int(value) for value in boxes.cls.tolist()]
    counts = Counter(indices)
    output: dict[str, int] = {}
    for class_idx, count in counts.items():
        if isinstance(class_names, dict):
            label = str(class_names.get(class_idx, class_idx))
        else:
            label = str(class_names[class_idx]) if 0 <= class_idx < len(class_names) else str(class_idx)
        output[label] = int(count)
    return output


def _infer_frame(jpeg_bytes: bytes, source_path: Path, annotated_path: Path) -> dict[str, Any]:
    try:
        import cv2
        import numpy as np
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("未安装 opencv-python/numpy，无法解码摄像头图像。") from exc

    image = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("摄像头图像解码失败")

    model = _load_model()
    start = time.perf_counter()
    results = model(image, imgsz=640, task="detect", verbose=False)
    elapsed_sec = round(time.perf_counter() - start, 4)
    result = results[0]
    plotted = result.plot()
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(jpeg_bytes)
    cv2.imwrite(str(annotated_path), plotted, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

    box_count = len(result.boxes) if getattr(result, "boxes", None) is not None else 0
    mask_count = len(result.masks) if getattr(result, "masks", None) is not None else 0
    return {
        "elapsed_sec": elapsed_sec,
        "box_count": int(box_count),
        "mask_count": int(mask_count),
        "class_counts": _class_counts(result, model.names),
    }


def _active_live_run() -> Path:
    global _active_run_dir
    if _active_run_dir is None:
        _active_run_dir = RESULTS_ROOT / datetime.now().strftime("live_%Y%m%d_%H%M%S")
        (_active_run_dir / "snapshots" / "original").mkdir(parents=True, exist_ok=True)
        (_active_run_dir / "snapshots" / "annotated").mkdir(parents=True, exist_ok=True)
        (_active_run_dir / "predictions").mkdir(parents=True, exist_ok=True)
    return _active_run_dir


def latest_frame() -> dict[str, Any] | None:
    with _state_lock:
        return dict(_latest) if _latest else None


def reset_live_run() -> Path:
    global _active_run_dir, _remote_run_dir
    with _state_lock:
        _active_run_dir = RESULTS_ROOT / datetime.now().strftime("live_%Y%m%d_%H%M%S")
        (_active_run_dir / "snapshots" / "original").mkdir(parents=True, exist_ok=True)
        (_active_run_dir / "snapshots" / "annotated").mkdir(parents=True, exist_ok=True)
        (_active_run_dir / "predictions").mkdir(parents=True, exist_ok=True)
        _remote_run_dir = _remote_run_path(_active_run_dir)
        return _active_run_dir


def capture_and_infer_once(index: int) -> dict[str, Any]:
    source_frame = capture_source_once(index)
    return infer_source_frame(index, bytes(source_frame["_jpeg_bytes"]))


def capture_source_once(index: int) -> dict[str, Any]:
    source_path = LIVE_CACHE_DIR / "latest_source.jpg"
    jpeg_bytes = _fetch_remote_jpeg()
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(jpeg_bytes)
    return {
        "type": "source",
        "index": index,
        "total": 0,
        "source_path": str(source_path),
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "_jpeg_bytes": jpeg_bytes,
    }


def infer_source_frame(index: int, jpeg_bytes: bytes) -> dict[str, Any]:
    source_path = LIVE_CACHE_DIR / f"infer_source_{index:06d}.jpg"
    annotated_path = LIVE_CACHE_DIR / f"infer_annotated_{index:06d}.jpg"
    stats = _infer_frame(jpeg_bytes, source_path, annotated_path)
    latest_source_path = LIVE_CACHE_DIR / "latest_infer_source.jpg"
    latest_annotated_path = LIVE_CACHE_DIR / "latest_annotated.jpg"
    shutil.copy2(source_path, latest_source_path)
    shutil.copy2(annotated_path, latest_annotated_path)
    frame = {
        "type": "frame",
        "index": index,
        "total": 0,
        "source_path": str(source_path),
        "annotated_path": str(annotated_path),
        "latest_source_path": str(latest_source_path),
        "latest_annotated_path": str(latest_annotated_path),
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        **stats,
    }
    with _state_lock:
        global _latest
        _latest = dict(frame)
    return frame


def capture_preview_once(index: int) -> dict[str, Any]:
    source_path = LIVE_CACHE_DIR / "latest_source.jpg"
    jpeg_bytes = _fetch_remote_jpeg()
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(jpeg_bytes)
    frame = {
        "type": "preview",
        "index": index,
        "total": 0,
        "source_path": str(source_path),
        "captured_at": datetime.now().isoformat(timespec="seconds"),
    }
    return frame


def cached_preview_once(index: int) -> dict[str, Any] | None:
    source_path = LIVE_CACHE_DIR / "latest_source.jpg"
    if not source_path.is_file():
        return None
    return {
        "type": "preview",
        "index": index,
        "total": 0,
        "source_path": str(source_path),
        "captured_at": datetime.fromtimestamp(source_path.stat().st_mtime).isoformat(timespec="seconds"),
        "cached": True,
    }


def append_snapshot() -> dict[str, Any]:
    with _state_lock:
        frame = dict(_latest) if _latest else None
        run_dir = _active_live_run()
    if frame is None:
        raise RuntimeError("当前还没有可保存的实时推理帧")

    existing = _load_summary(run_dir)
    seq = len(existing) + 1
    image_id = f"snapshot_{seq:04d}"
    source_target = run_dir / "snapshots" / "original" / f"{image_id}{IMAGE_EXT}"
    annotated_target = run_dir / "snapshots" / "annotated" / f"{image_id}{IMAGE_EXT}"
    shutil.copy2(Path(frame["source_path"]), source_target)
    shutil.copy2(Path(frame["annotated_path"]), annotated_target)
    record = {
        "image_id": image_id,
        "source_path": str(source_target),
        "elapsed_sec": float(frame.get("elapsed_sec") or 0),
        "box_count": int(frame.get("box_count") or 0),
        "mask_count": int(frame.get("mask_count") or 0),
        "class_counts": frame.get("class_counts") if isinstance(frame.get("class_counts"), dict) else {},
        "captured_at": frame.get("captured_at"),
        "outputs": {"annotated": str(annotated_target)},
    }
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    (predictions_dir / f"{image_id}.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    existing.append(record)
    _write_summary(run_dir, existing)
    record.update(_remote_snapshot_paths(run_dir, record, source_target, annotated_target))
    (predictions_dir / f"{image_id}.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    existing[-1] = record
    _write_summary(run_dir, existing)
    upload = ensure_snapshot_batch_uploaded(run_dir)
    return {"run_dir": str(run_dir), "record": record, "record_count": len(existing), "upload": upload}


def _load_summary(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "predictions" / "summary.json"
    if not path.is_file():
        return []
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, list) else []


def _write_summary(run_dir: Path, records: list[dict[str, Any]]) -> None:
    path = run_dir / "predictions" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
