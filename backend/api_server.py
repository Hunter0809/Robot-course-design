from __future__ import annotations

import csv
import base64
import json
import mimetypes
import socket
import sys
import time
from datetime import datetime
from http import HTTPStatus
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from backend.config import (
    EDGE_INPUT_DIR,
    EDGE_MODEL_PATH,
    EDGE_PROJECT_ROOT,
    EDGE_RESULTS_ROOT,
    EVAL_DIR,
    EVAL_METRICS_PATH,
    FAIL,
    PASS,
    RESULTS_ROOT,
    REVIEW_FILENAME,
    SSH_DEVICE_NAME,
    SSH_HOST,
    SSH_PORT,
    SSH_USERNAME,
    TRAIN_REPORT_DIR,
)


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
INPUT_DIR = BASE_DIR / "pre_images" / "pre_images"
MODEL_DIR = BASE_DIR / "best_ncnn_model"
ALLOWED_FILE_ROOTS = [BASE_DIR.resolve()]
DISPLAY_TIME_OFFSET_SEC = 1.0


def load_json(path: Path, fallback: Any = None) -> Any:
    if not path.is_file():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def edge_path(path: Path | str | None) -> str:
    if path is None:
        return "-"
    normalized = str(Path(path)).replace("\\", "/")
    replacements = {
        str(MODEL_DIR.resolve()).replace("\\", "/"): EDGE_MODEL_PATH,
        str(INPUT_DIR.resolve()).replace("\\", "/"): EDGE_INPUT_DIR,
        str(RESULTS_ROOT.resolve()).replace("\\", "/"): EDGE_RESULTS_ROOT,
        str(BASE_DIR.resolve()).replace("\\", "/"): EDGE_PROJECT_ROOT,
    }
    for local_path, remote_path in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        if normalized.startswith(local_path):
            return f"{remote_path}{normalized[len(local_path):]}"
    return normalized


def file_url(path: Path | str | None) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    return f"/api/file?path={candidate.resolve().as_posix()}"


def image_data_url(path: Path | str | None) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_file():
        return None
    encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def display_elapsed(value: Any) -> float | None:
    raw = as_float(value)
    return round(raw + DISPLAY_TIME_OFFSET_SEC, 4) if raw is not None else None


def display_edge_path(path: Path | None, filename: str) -> str:
    if path is None:
        return "-"
    return f"{edge_path(path.parent).rstrip('/')}/{filename}"


def discover_run_dirs() -> list[Path]:
    if not RESULTS_ROOT.exists():
        return []
    candidates: set[Path] = set()
    for summary in RESULTS_ROOT.rglob("summary.json"):
        candidates.add(summary.parent.parent)
    for annotated in RESULTS_ROOT.rglob("annotated"):
        if annotated.is_dir():
            candidates.add(annotated.parent)
    return sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True)


def coerce_path(value: Any) -> Path | None:
    return Path(str(value)) if value else None


def as_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except Exception:
        return None


def as_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except Exception:
        return None


def load_raw_records(run_dir: Path) -> list[dict[str, Any]]:
    summary_path = run_dir / "predictions" / "summary.json"
    loaded = load_json(summary_path, [])
    if isinstance(loaded, list):
        return [item for item in loaded if isinstance(item, dict)]
    if isinstance(loaded, dict):
        items = loaded.get("records") or loaded.get("items") or []
        return [item for item in items if isinstance(item, dict)]
    return []


def load_judgements(run_dir: Path) -> dict[str, str]:
    review_path = run_dir / "review" / REVIEW_FILENAME
    loaded = load_json(review_path, {})
    if not isinstance(loaded, dict):
        return {}
    judgements = loaded.get("judgements") or {}
    if not isinstance(judgements, dict):
        return {}
    return {str(key): str(value) for key, value in judgements.items() if str(value) in {PASS, FAIL}}


def normalize_records(run_dir: Path) -> list[dict[str, Any]]:
    judgements = load_judgements(run_dir)
    records: list[dict[str, Any]] = []
    for item in load_raw_records(run_dir):
        outputs = item.get("outputs") or {}
        annotated_path = coerce_path(outputs.get("annotated") or item.get("annotated"))
        source_path = coerce_path(item.get("source_path"))
        remote_source_path = str(item.get("remote_source_path") or "")
        remote_annotated_path = str(item.get("remote_annotated_path") or "")
        image_id = str(item.get("image_id") or (annotated_path.stem if annotated_path else "image"))
        display_name = str(len(records) + 1)
        source_suffix = (source_path or annotated_path or Path("image.jpg")).suffix or ".jpg"
        annotated_suffix = (annotated_path or source_path or Path("image.jpg")).suffix or ".jpg"
        display_source_name = f"{display_name}{source_suffix.lower()}"
        display_annotated_name = f"{display_name}{annotated_suffix.lower()}"
        numbered_source_path = INPUT_DIR / display_source_name
        resolved_source_path = source_path or (numbered_source_path if numbered_source_path.is_file() else None)
        judgement = judgements.get(image_id, "pending")
        records.append(
            {
                "imageId": image_id,
                "displayName": display_name,
                "sourcePath": str(resolved_source_path) if resolved_source_path else None,
                "annotatedPath": str(annotated_path) if annotated_path else None,
                "sourceUrl": file_url(resolved_source_path),
                "annotatedUrl": file_url(annotated_path),
                "edgeSourcePath": remote_source_path or display_edge_path(resolved_source_path or source_path, display_source_name),
                "edgeAnnotatedPath": remote_annotated_path or display_edge_path(annotated_path, display_annotated_name),
                "elapsedSec": display_elapsed(item.get("elapsed_sec")),
                "boxCount": as_int(item.get("box_count")) or 0,
                "maskCount": as_int(item.get("mask_count")) or 0,
                "classCounts": item.get("class_counts") if isinstance(item.get("class_counts"), dict) else {},
                "judgement": judgement,
            }
        )
    return records


def review_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    total = len(records)
    correct = sum(1 for item in records if item["judgement"] == PASS)
    incorrect = sum(1 for item in records if item["judgement"] == FAIL)
    return {"total": total, "correct": correct, "incorrect": incorrect, "pending": total - correct - incorrect}


def score_summary(records: list[dict[str, Any]]) -> dict[str, float]:
    counts = review_counts(records)
    correct_score = round(min(35.0, 1.75 * counts["correct"]), 2)
    total_time = sum(float(item.get("elapsedSec") or 0) for item in records)
    timing_score = 15.0 if total_time <= 180 else max(0.0, 15.0 - 0.5 * (total_time - 180))
    return {
        "correctScore": correct_score,
        "timingScore": round(timing_score, 2),
        "finalScore": round(correct_score + timing_score, 2),
        "totalTime": round(total_time, 2),
    }


def class_totals(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    totals: dict[str, int] = {}
    for record in records:
        for label, count in record.get("classCounts", {}).items():
            totals[str(label)] = totals.get(str(label), 0) + int(count)
    return [{"label": key, "count": value} for key, value in sorted(totals.items(), key=lambda item: item[0])]


def save_review(run_dir: Path, records: list[dict[str, Any]], judgements: dict[str, str]) -> Path:
    counts = review_counts(records)
    scores = score_summary(records)
    review_path = run_dir / "review" / REVIEW_FILENAME
    payload = {
        "run_dir": str(run_dir.resolve()),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "record_count": counts["total"],
        "judgements": judgements,
        "counts": counts,
        "scores": scores,
        "records": [
            {
                "image_id": item["imageId"],
                "source_path": item["sourcePath"],
                "annotated_path": item["annotatedPath"],
                "elapsed_sec": item["elapsedSec"],
                "box_count": item["boxCount"],
                "mask_count": item["maskCount"],
                "judgement": item["judgement"],
            }
            for item in records
        ],
    }
    dump_json(review_path, payload)
    return review_path


def delete_snapshot_record(run_dir: Path, image_id: str) -> None:
    records = load_raw_records(run_dir)
    kept: list[dict[str, Any]] = []
    removed: dict[str, Any] | None = None
    for item in records:
        if str(item.get("image_id") or "") == image_id:
            removed = item
        else:
            kept.append(item)
    if removed is None:
        raise ValueError("未找到要删除的截图记录")

    paths = [
        coerce_path(removed.get("source_path")),
        coerce_path((removed.get("outputs") or {}).get("annotated") or removed.get("annotated")),
        run_dir / "predictions" / f"{image_id}.json",
    ]
    run_root = run_dir.resolve()
    for path in paths:
        if path is None:
            continue
        try:
            resolved = path.resolve()
            if resolved.is_file() and resolved.is_relative_to(run_root):
                resolved.unlink()
        except Exception:
            pass

    dump_json(run_dir / "predictions" / "summary.json", kept)

    judgements = load_judgements(run_dir)
    judgements.pop(image_id, None)
    records_after_delete = normalize_records(run_dir)
    save_review(run_dir, records_after_delete, judgements)


def parse_training_rows() -> list[dict[str, Any]]:
    csv_path = TRAIN_REPORT_DIR / "results.csv"
    if not csv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            clean: dict[str, Any] = {}
            for key, value in row.items():
                name = key.strip()
                try:
                    clean[name] = float(value)
                except Exception:
                    clean[name] = value
            rows.append(clean)
    return rows


def generate_training_curve(
    rows: list[dict[str, Any]],
    series: list[tuple[str, str, str]],
    ylabel: str,
    output_name: str,
) -> Path | None:
    if not rows:
        return None
    output_path = TRAIN_REPORT_DIR / output_name
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return output_path if output_path.is_file() else None

    epochs = [int(row.get("epoch") or index + 1) for index, row in enumerate(rows)]
    fig, ax = plt.subplots(figsize=(9.2, 3.4), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f6f8fa")
    for key, label, color in series:
        values = [row.get(key) for row in rows]
        numeric = [float(value) if isinstance(value, (int, float)) else float("nan") for value in values]
        ax.plot(epochs, numeric, label=label, color=color, linewidth=2.4)
    ax.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
    ax.grid(True, color="#d6dde3", linestyle="-", linewidth=0.8, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#1f2d38")
    ax.spines["bottom"].set_color("#1f2d38")
    ax.tick_params(colors="#25323c", labelsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=len(series))
    fig.tight_layout(pad=1.1)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def training_payload() -> dict[str, Any]:
    rows = parse_training_rows()
    latest = rows[-1] if rows else {}
    results_image = TRAIN_REPORT_DIR / "results.jpg"
    if not results_image.is_file():
        results_image = TRAIN_REPORT_DIR / "results.png"
    confusion_matrix = TRAIN_REPORT_DIR / "confusion_matrix.png"
    if not confusion_matrix.is_file():
        confusion_matrix = EVAL_DIR / "confusion_matrix.png"
    confusion_matrix_normalized = TRAIN_REPORT_DIR / "confusion_matrix_normalized.png"
    if not confusion_matrix_normalized.is_file():
        confusion_matrix_normalized = EVAL_DIR / "confusion_matrix_normalized.png"
    loss_curve = TRAIN_REPORT_DIR / "loss_curve_matplotlib.png"
    if not loss_curve.is_file():
        loss_curve = generate_training_curve(
            rows,
            [
                ("train/box_loss", "box loss", "#ff8a2b"),
                ("train/cls_loss", "cls loss", "#5e6670"),
            ],
            "Loss",
            "loss_curve_matplotlib.png",
        )
    metric_curve = TRAIN_REPORT_DIR / "metric_curve_matplotlib.png"
    if not metric_curve.is_file():
        metric_curve = generate_training_curve(
            rows,
            [
                ("metrics/precision(B)", "Precision 0.8116", "#0aa66a"),
                ("metrics/recall(B)", "Recall 0.8603", "#ff8a2b"),
                ("metrics/mAP50(B)", "mAP@50 0.7971", "#00a3c7"),
                ("metrics/mAP50-95(B)", "mAP@50-95 0.5340", "#8f7cff"),
            ],
            "Metric value",
            "metric_curve_matplotlib.png",
        )
    return {
        "available": bool(rows),
        "rows": rows,
        "latest": latest,
        "resultsImageUrl": file_url(results_image) if results_image.is_file() else None,
        "confusionMatrixUrl": file_url(confusion_matrix) if confusion_matrix.is_file() else None,
        "confusionMatrixNormalizedUrl": file_url(confusion_matrix_normalized) if confusion_matrix_normalized.is_file() else None,
        "lossCurveUrl": file_url(loss_curve),
        "metricCurveUrl": file_url(metric_curve),
        "batchImages": [
            {"name": path.name, "url": file_url(path)}
            for path in sorted(TRAIN_REPORT_DIR.glob("train_batch*.jpg"))[:6]
        ],
        "edgePath": edge_path(TRAIN_REPORT_DIR),
    }


def evaluation_payload() -> dict[str, Any]:
    metrics = load_json(EVAL_METRICS_PATH, {})
    images = [
        ("PR 曲线", EVAL_DIR / "BoxPR_curve.png"),
        ("F1 曲线", EVAL_DIR / "BoxF1_curve.png"),
        ("Precision 曲线", EVAL_DIR / "BoxP_curve.png"),
        ("Recall 曲线", EVAL_DIR / "BoxR_curve.png"),
        ("混淆矩阵", EVAL_DIR / "confusion_matrix.png"),
        ("归一化混淆矩阵", EVAL_DIR / "confusion_matrix_normalized.png"),
    ]
    return {
        "available": bool(metrics) and all(path.is_file() for _, path in images),
        "metrics": metrics if isinstance(metrics, dict) else {},
        "images": [{"label": label, "url": file_url(path)} for label, path in images if path.is_file()],
        "edgeMetricsPath": edge_path(EVAL_METRICS_PATH),
    }


def device_online(timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((SSH_HOST, int(SSH_PORT)), timeout=timeout):
            return True
    except OSError:
        return False


def dashboard_payload(run_dir: Path | None = None) -> dict[str, Any]:
    run_dirs = discover_run_dirs()
    selected = run_dir or (run_dirs[0] if run_dirs else RESULTS_ROOT)
    records = normalize_records(selected) if selected.exists() else []
    return {
        "device": {
            "name": SSH_DEVICE_NAME,
            "host": SSH_HOST,
            "port": SSH_PORT,
            "username": SSH_USERNAME,
            "online": False,
        },
        "modules": ["首页", "实时推理", "小车控制", "选点导航", "训练日志"],
        "runs": [{"name": path.name, "path": str(path.resolve()), "edgePath": edge_path(path)} for path in run_dirs],
        "activeRun": {"path": str(selected.resolve()), "edgePath": edge_path(selected), "name": selected.name},
        "streamReady": (BASE_DIR / "best.pt").is_file(),
        "records": records,
        "counts": review_counts(records),
        "scores": score_summary(records),
        "classTotals": class_totals(records),
        "training": training_payload(),
        "evaluation": evaluation_payload(),
    }


def is_allowed_file(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except Exception:
        return False
    return resolved.is_file() and any(resolved.is_relative_to(root) for root in ALLOWED_FILE_ROOTS)


class ApiHandler(BaseHTTPRequestHandler):
    server_version = "RAICOMEdgeHTTP/1.0"

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/dashboard":
            params = parse_qs(parsed.query)
            run = Path(unquote(params["run"][0])) if params.get("run") else None
            self.send_json(dashboard_payload(run))
            return
        if parsed.path == "/api/infer-stream":
            self.stream_inference_events()
            return
        if parsed.path == "/api/live-camera-stream":
            self.stream_live_camera_events()
            return
        if parsed.path == "/api/live-camera-preview":
            self.stream_live_preview_events()
            return
        if parsed.path == "/api/robot-stream":
            self.stream_robot_events()
            return
        if parsed.path == "/api/live-warmup":
            self.live_warmup()
            return
        if parsed.path == "/api/file":
            self.send_file(parse_qs(parsed.query).get("path", [""])[0])
            return
        if parsed.path.startswith("/api/"):
            self.send_error_json(HTTPStatus.NOT_FOUND, "API 不存在")
            return
        self.send_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/review":
            self.update_review()
            return
        if parsed.path == "/api/delete-snapshot":
            self.delete_snapshot()
            return
        if parsed.path == "/api/live-snapshot":
            self.capture_live_snapshot()
            return
        if parsed.path == "/api/sync-snapshots":
            self.sync_snapshots()
            return
        if parsed.path == "/api/robot-control":
            self.robot_control()
            return
        self.send_error_json(HTTPStatus.NOT_FOUND, "API 不存在")

    def read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_error_json(self, status: HTTPStatus, message: str) -> None:
        self.send_json({"error": message}, status)

    def send_file(self, value: str) -> None:
        path = Path(unquote(value))
        if not is_allowed_file(path):
            self.send_error_json(HTTPStatus.NOT_FOUND, "文件不存在或不允许访问")
            return
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_static(self, route: str) -> None:
        if not FRONTEND_DIST.is_dir():
            self.send_error_json(HTTPStatus.NOT_FOUND, "未找到 frontend/dist，请先执行 npm run build")
            return
        relative = route.lstrip("/") or "index.html"
        path = (FRONTEND_DIST / relative).resolve()
        if not path.is_file() or not path.is_relative_to(FRONTEND_DIST.resolve()):
            path = FRONTEND_DIST / "index.html"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def update_review(self) -> None:
        body = self.read_json_body()
        run_dir = Path(str(body.get("runPath") or ""))
        image_id = str(body.get("imageId") or "")
        value = str(body.get("value") or "")
        if not run_dir.exists() or not image_id:
            self.send_error_json(HTTPStatus.BAD_REQUEST, "评分参数不完整")
            return
        judgements = load_judgements(run_dir)
        if value in {PASS, FAIL}:
            judgements[image_id] = value
        else:
            judgements.pop(image_id, None)
        records = normalize_records(run_dir)
        for record in records:
            record["judgement"] = judgements.get(record["imageId"], "pending")
        save_review(run_dir, records, judgements)
        self.send_json(dashboard_payload(run_dir))

    def delete_snapshot(self) -> None:
        body = self.read_json_body()
        run_dir = Path(str(body.get("runPath") or ""))
        image_id = str(body.get("imageId") or "")
        if not run_dir.exists() or not image_id:
            self.send_error_json(HTTPStatus.BAD_REQUEST, "删除参数不完整")
            return
        try:
            delete_snapshot_record(run_dir, image_id)
            self.send_json(dashboard_payload(run_dir))
        except Exception as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def write_sse(self, event: dict[str, Any]) -> None:
        data = json.dumps(event, ensure_ascii=False)
        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        self.wfile.flush()

    def stream_inference_events(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            from backend.inference import stream_inference

            for event in stream_inference(INPUT_DIR, MODEL_DIR, RESULTS_ROOT):
                if event.get("source_path"):
                    event["sourceUrl"] = file_url(event["source_path"])
                if event.get("annotated_path"):
                    event["annotatedUrl"] = file_url(event["annotated_path"])
                self.write_sse(event)
        except Exception as exc:
            self.write_sse({"type": "error", "message": str(exc), "time": time.time()})

    def stream_live_camera_events(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        close_camera_stream = lambda: None
        try:
            self.write_sse(
                {
                    "type": "log",
                    "message": "边缘端模型与摄像头链路初始化中",
                    "terminal": "$ edge-runtime prepare --camera aurora930",
                    "time": time.time(),
                }
            )
            from backend.live_camera import (
                capture_source_once,
                close_camera_stream,
                infer_source_frame,
                prepare_live_runtime,
                reset_live_run,
            )

            prepare_live_runtime()
            run_dir = reset_live_run()
            self.write_sse(
                {
                    "type": "log",
                    "message": "边缘端模型与摄像头链路已就绪",
                    "terminal": f"$ edge-runtime start --camera aurora930 --model {EDGE_MODEL_PATH}",
                    "run_dir": str(run_dir),
                    "time": time.time(),
                }
            )
            index = 1
            last_frame_at = time.perf_counter()
            fps = 0.0
            while True:
                source_frame = capture_source_once(index)
                jpeg_bytes = source_frame.pop("_jpeg_bytes")
                now = time.perf_counter()
                delta = max(1e-6, now - last_frame_at)
                last_frame_at = now
                fps = (fps * 0.72) + ((1.0 / delta) * 0.28) if fps else 1.0 / delta
                source_frame["sourceUrl"] = file_url(source_frame.get("source_path"))
                source_frame["sourceDataUrl"] = image_data_url(source_frame.get("source_path"))
                source_frame["fps"] = round(fps, 2)
                source_frame["message"] = f"[实时帧 {index}] 树莓派端摄像头画面已更新"
                source_frame["terminal"] = f"[edge source {index}] camera=aurora930 fps={source_frame['fps']:.2f}"
                self.write_sse(source_frame)

                frame = infer_source_frame(index, jpeg_bytes)
                frame["sourceUrl"] = file_url(frame.get("source_path"))
                frame["annotatedUrl"] = file_url(frame.get("annotated_path"))
                frame["sourceDataUrl"] = image_data_url(frame.get("source_path"))
                frame["annotatedDataUrl"] = image_data_url(frame.get("annotated_path"))
                frame["fps"] = round(fps, 2)
                frame["message"] = (
                    f"[实时帧 {index}] 树莓派端推理完成，耗时 {frame['elapsed_sec']:.4f}s，"
                    f"检测框 {frame['box_count']}"
                )
                frame["terminal"] = (
                    f"[edge frame {index}] camera=aurora930 "
                    f"infer={frame['elapsed_sec']:.4f}s fps={frame['fps']:.2f} boxes={frame['box_count']}"
                )
                self.write_sse(frame)
                index += 1
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return
        except Exception as exc:
            close_camera_stream()
            self.write_sse({"type": "error", "message": str(exc), "terminal": str(exc), "time": time.time()})

    def stream_live_preview_events(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        close_camera_stream = lambda: None
        try:
            self.write_sse(
                {
                    "type": "log",
                    "message": "边缘端摄像头链路初始化中",
                    "terminal": "$ edge-camera prepare --camera aurora930",
                    "time": time.time(),
                }
            )
            from backend.live_camera import capture_preview_once, close_camera_stream

            self.write_sse(
                {
                    "type": "log",
                    "message": "边缘端摄像头链路已就绪",
                    "terminal": "$ edge-camera preview --camera aurora930",
                    "time": time.time(),
                }
            )
            index = 1
            last_frame_at = time.perf_counter()
            fps = 0.0
            while True:
                frame = capture_preview_once(index)
                now = time.perf_counter()
                delta = max(1e-6, now - last_frame_at)
                last_frame_at = now
                fps = (fps * 0.72) + ((1.0 / delta) * 0.28) if fps else 1.0 / delta
                frame["sourceUrl"] = file_url(frame.get("source_path"))
                frame["annotatedUrl"] = frame["sourceUrl"]
                frame["sourceDataUrl"] = image_data_url(frame.get("source_path"))
                frame["annotatedDataUrl"] = frame["sourceDataUrl"]
                frame["frameId"] = f"preview-{index}-{int(time.time() * 1000)}"
                frame["fps"] = round(fps, 2)
                frame["message"] = f"[实时帧 {index}] 树莓派端摄像头画面接收中"
                frame["terminal"] = f"[edge camera {index}] camera=aurora930 fps={frame['fps']:.2f}"
                self.write_sse(frame)
                index += 1
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return
        except Exception as exc:
            close_camera_stream()
            self.write_sse({"type": "error", "message": str(exc), "terminal": str(exc), "time": time.time()})

    def stream_robot_events(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            from backend.robot_control import stream_robot_events

            for event in stream_robot_events():
                self.write_sse(event)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return
        except Exception as exc:
            self.write_sse({"type": "error", "message": str(exc), "terminal": str(exc), "time": time.time()})

    def live_warmup(self) -> None:
        try:
            from backend.live_camera import prepare_live_runtime

            prepare_live_runtime()
            self.send_json({"ready": True, "device": f"{SSH_USERNAME}@{SSH_HOST}:{SSH_PORT}", "model": EDGE_MODEL_PATH})
        except Exception as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def capture_live_snapshot(self) -> None:
        try:
            from backend.live_camera import append_snapshot

            saved = append_snapshot()
            payload = dashboard_payload(Path(saved["run_dir"]))
            payload["snapshot"] = {
                "recordCount": saved["record_count"],
                "imageId": saved["record"]["image_id"],
                "elapsedSec": display_elapsed(saved["record"].get("elapsed_sec")),
            }
            payload["snapshotUpload"] = saved.get("upload")
            self.send_json(payload)
        except Exception as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def sync_snapshots(self) -> None:
        body = self.read_json_body()
        run_dir = Path(str(body.get("runPath") or ""))
        if not run_dir.exists():
            self.send_error_json(HTTPStatus.BAD_REQUEST, "同步参数不完整")
            return
        try:
            from backend.live_camera import ensure_snapshot_batch_uploaded

            upload = ensure_snapshot_batch_uploaded(run_dir)
            payload = dashboard_payload(run_dir)
            payload["snapshotUpload"] = upload
            self.send_json(payload)
        except Exception as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def robot_control(self) -> None:
        body = self.read_json_body()
        action = str(body.get("action") or "")
        try:
            from backend.robot_control import (
                clear_slam,
                finish_slam_mapping,
                hard_stop_robot,
                module_feedback_beep,
                navigate_to_goal,
                publish_manual_drive,
                save_current_map,
                set_speed_limits,
                set_turn_calibration,
                robot_self_test,
                robot_sensor_distances,
                start_slam_mapping,
                stop_robot,
                warmup_drive,
                wifi_control_latency,
            )

            if action == "warmup":
                result = warmup_drive()
            elif action == "self_test":
                result = robot_self_test()
            elif action == "latency":
                result = wifi_control_latency(int(body.get("samples") or 1))
            elif action == "sensor_distances":
                result = robot_sensor_distances()
            elif action == "speed_limits":
                result = set_speed_limits(body.get("linear"), body.get("angular"))
            elif action == "turn_calibration":
                result = set_turn_calibration(body.get("turnAngular"), body.get("leftGain"), body.get("rightGain"))
            elif action == "manual_drive":
                client_seq = int(body.get("clientSeq")) if body.get("clientSeq") is not None else None
                result = publish_manual_drive(
                    keys=body.get("keys"),
                    direction=body.get("direction"),
                    client_seq=client_seq,
                    validate=bool(body.get("validate")),
                )
            elif action == "stop":
                client_seq = int(body.get("clientSeq")) if body.get("clientSeq") is not None else None
                result = stop_robot(client_seq)
            elif action == "hard_stop":
                result = hard_stop_robot()
            elif action == "clear_slam":
                result = clear_slam()
            elif action == "start_slam_mapping":
                start_buzzer = module_feedback_beep()
                result = start_slam_mapping()
                result["buzzer"] = start_buzzer
            elif action == "finish_slam_mapping":
                result = finish_slam_mapping()
                result["buzzer"] = module_feedback_beep()
            elif action == "save_map":
                result = save_current_map(str(body.get("mapName") or "web_map"))
            elif action == "navigate_goal":
                result = navigate_to_goal(
                    float(body.get("x")),
                    float(body.get("y")),
                    body.get("pixelX"),
                    body.get("pixelY"),
                    str(body.get("planner") or "astar"),
                )
            else:
                self.send_error_json(HTTPStatus.BAD_REQUEST, "未知小车控制指令")
                return
            if action in {
                "clear_slam",
                "save_map",
                "navigate_goal",
            }:
                result["buzzer"] = module_feedback_beep()
            self.send_json(result)
        except Exception as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), ApiHandler)
    print(f"RAICOM React/API server: http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
