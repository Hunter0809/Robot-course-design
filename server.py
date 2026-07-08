from __future__ import annotations

import sys
import threading


def bootstrap_edge_camera() -> None:
    try:
        from backend.live_camera import capture_preview_once, restart_camera_container

        try:
            restart_camera_container()
            frame = capture_preview_once(1)
        except Exception:
            restart_camera_container()
            frame = capture_preview_once(1)
        print(f"RAICOM edge camera: Aurora SDK frame ready ({frame.get('source_path')})")
    except Exception:
        print("RAICOM edge camera: waiting for Aurora camera runtime")


def bootstrap_robot_control() -> None:
    try:
        from backend.robot_control import ensure_wifi_bridge_running, warmup_drive

        ensure_wifi_bridge_running(force=True)
        result = warmup_drive()
        print(f"RAICOM robot control: bridge ready ({result.get('elapsedMs')} ms)")
    except Exception as exc:
        print(f"RAICOM robot control: waiting for MentorPi control bridge ({exc})")


def main() -> None:
    from backend.api_server import main as api_main

    if len(sys.argv) == 1:
        sys.argv.append("8000")
    threading.Thread(target=bootstrap_edge_camera, daemon=True).start()
    threading.Thread(target=bootstrap_robot_control, daemon=True).start()
    api_main()


if __name__ == "__main__":
    main()
