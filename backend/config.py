from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_ROOT = BASE_DIR / "results"
EVAL_DIR = BASE_DIR / "evaluation" / "val_results"
EVAL_METRICS_PATH = EVAL_DIR / "val_metrics.json"
TRAIN_REPORT_DIR = BASE_DIR / "runs" / "detect" / "train-7"
REVIEW_FILENAME = "expert_review.json"

SSH_HOST = os.environ.get("RAICOM_PI_HOST", "10.203.240.27")
SSH_PORT = int(os.environ.get("RAICOM_PI_SSH_PORT", "22"))
SSH_USERNAME = os.environ.get("RAICOM_PI_USER", "pi")
SSH_PASSWORD = os.environ.get("RAICOM_PI_PASSWORD", "raspberrypi")
SSH_DEVICE_NAME = "Raspberrypi5"
WIFI_CONTROL_HOST = os.environ.get("RAICOM_PI_CONTROL_HOST", SSH_HOST)
WIFI_CONTROL_PORT = int(os.environ.get("RAICOM_PI_CONTROL_PORT", "8765"))
WIFI_CONTROL_URL = f"http://{WIFI_CONTROL_HOST}:{WIFI_CONTROL_PORT}"

EDGE_PROJECT_ROOT = "/home/pi/raicom"
EDGE_MODEL_PATH = f"{EDGE_PROJECT_ROOT}/models/best_ncnn_model"
EDGE_INPUT_DIR = f"{EDGE_PROJECT_ROOT}/runtime/input"
EDGE_RESULTS_ROOT = f"{EDGE_PROJECT_ROOT}/runtime/results"
EDGE_METRICS_PATH = f"{EDGE_PROJECT_ROOT}/evaluation/val_metrics.json"
EDGE_TRAIN_REPORT_DIR = f"{EDGE_PROJECT_ROOT}/runs/detect/train-7"

PASS = "correct"
FAIL = "incorrect"
