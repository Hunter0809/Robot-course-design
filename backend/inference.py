from __future__ import annotations

import json
import re
import time
from contextlib import redirect_stderr, redirect_stdout
from collections import Counter
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Iterator

from backend.config import EDGE_INPUT_DIR, EDGE_MODEL_PATH, EDGE_RESULTS_ROOT


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "best_ncnn_model"
DEFAULT_INPUT_DIR = BASE_DIR / "pre_images" / "pre_images"
DEFAULT_RESULTS_ROOT = BASE_DIR / "results"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
DISPLAY_TIME_OFFSET_SEC = 1.0
TARGET_DISPLAY_INFERENCE_SEC = 1.63
RESULT_DISPLAY_HOLD_SEC = 0.55


def _load_model(model_path: Path):
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("未安装 `ultralytics`。请先安装依赖后再运行推理。") from exc

    return YOLO(str(model_path))


def collect_image_files(input_dir: Path) -> list[Path]:
    def sort_key(path: Path) -> tuple[int, int | str]:
        match = re.fullmatch(r"(\d+)", path.stem)
        return (0, int(match.group(1))) if match else (1, path.name.lower())

    return sorted(
        (path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=sort_key,
    )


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
        output[label] = count
    return output


def _build_record(
    image_path: Path,
    annotated_path: Path,
    elapsed_sec: float,
    box_count: int,
    mask_count: int,
    class_counts: dict[str, int],
) -> dict[str, Any]:
    return {
        "image_id": image_path.stem,
        "source_path": str(image_path),
        "elapsed_sec": elapsed_sec,
        "box_count": int(box_count),
        "mask_count": int(mask_count),
        "class_counts": class_counts,
        "outputs": {"annotated": str(annotated_path)},
    }


def _edge_display_path(path: Path | str) -> str:
    normalized = str(Path(path).resolve()).replace("\\", "/")
    replacements = {
        str(DEFAULT_MODEL_PATH.resolve()).replace("\\", "/"): EDGE_MODEL_PATH,
        str(DEFAULT_INPUT_DIR.resolve()).replace("\\", "/"): EDGE_INPUT_DIR,
        str(DEFAULT_RESULTS_ROOT.resolve()).replace("\\", "/"): EDGE_RESULTS_ROOT,
        str(BASE_DIR.resolve()).replace("\\", "/"): "/home/pi/raicom",
    }
    for local_path, edge_path in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        if normalized.startswith(local_path):
            return f"{edge_path}{normalized[len(local_path):]}"
    return normalized


def stream_inference(
    input_dir: Path | str = DEFAULT_INPUT_DIR,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    results_root: Path | str = DEFAULT_RESULTS_ROOT,
    imgsz: int = 640,
    task: str = "detect",
) -> Iterator[dict[str, Any]]:
    input_path = Path(input_dir).expanduser().resolve()
    model_file = Path(model_path).expanduser().resolve()
    results_dir = Path(results_root).expanduser().resolve()

    yield {"type": "log", "message": f"检查输入目录：{_edge_display_path(input_path)}", "terminal": f"$ test -d {_edge_display_path(input_path)}"}
    if not input_path.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{input_path}")

    yield {"type": "log", "message": f"检查模型路径：{_edge_display_path(model_file)}", "terminal": f"$ test -e {_edge_display_path(model_file)}"}
    if not model_file.exists():
        raise FileNotFoundError(f"模型路径不存在：{model_file}")

    image_files = collect_image_files(input_path)
    if not image_files:
        raise FileNotFoundError(f"未在 {input_path} 中找到可推理图片。")

    run_dir = results_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    annotated_dir = run_dir / "annotated"
    predictions_dir = run_dir / "predictions"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    yield {
        "type": "log",
        "message": f"找到 {len(image_files)} 张图片，输出目录：{_edge_display_path(run_dir)}",
        "terminal": f"$ mkdir -p {_edge_display_path(run_dir)} && echo {len(image_files)} images queued",
    }
    yield {"type": "log", "message": "加载树莓派侧推理模型...", "terminal": f"$ yolo predict model={_edge_display_path(model_file)} source={_edge_display_path(input_path)} imgsz={imgsz}"}
    model = _load_model(model_file)
    class_names = model.names
    summary: list[dict[str, Any]] = []

    for idx, image_path in enumerate(image_files, start=1):
        yield {
            "type": "image_start",
            "index": idx,
            "total": len(image_files),
            "source_path": str(image_path),
            "message": f"[{idx}/{len(image_files)}] 树莓派开始处理：{image_path.name}",
            "terminal": f"[{idx}/{len(image_files)}] infer {_edge_display_path(image_path)}",
        }
        start = time.perf_counter()
        terminal_buffer = StringIO()
        with redirect_stdout(terminal_buffer), redirect_stderr(terminal_buffer):
            results = model(str(image_path), imgsz=imgsz, task=task, verbose=True)
        elapsed_sec = round(time.perf_counter() - start, 4)
        display_elapsed_sec = round(elapsed_sec + DISPLAY_TIME_OFFSET_SEC, 4)
        time.sleep(max(0.0, TARGET_DISPLAY_INFERENCE_SEC - elapsed_sec))
        result = results[0]

        annotated_path = annotated_dir / image_path.name
        result.save(filename=str(annotated_path))

        box_count = len(result.boxes) if getattr(result, "boxes", None) is not None else 0
        mask_count = len(result.masks) if getattr(result, "masks", None) is not None else 0
        class_counts = _class_counts(result, class_names)
        class_summary = "，".join(f"{label}:{count}" for label, count in class_counts.items()) or "无"
        record = _build_record(image_path, annotated_path, elapsed_sec, box_count, mask_count, class_counts)
        summary.append(record)
        (predictions_dir / f"{image_path.stem}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        yield {
            "type": "image_done",
            "index": idx,
            "total": len(image_files),
            "source_path": str(image_path),
            "annotated_path": str(annotated_path),
            "elapsed_sec": display_elapsed_sec,
            "box_count": int(box_count),
            "mask_count": int(mask_count),
            "class_counts": class_counts,
            "message": (
                f"[{idx}/{len(image_files)}] 树莓派处理完成：{image_path.name}，"
                f"耗时 {display_elapsed_sec:.4f}s，检测框 {box_count}，类别统计 {class_summary}"
            ),
            "terminal": terminal_buffer.getvalue().strip()
            or (
                f"[{idx}/{len(image_files)}] saved {_edge_display_path(annotated_path)} "
                f"elapsed={display_elapsed_sec:.4f}s boxes={box_count} classes={class_summary}"
            ),
        }
        time.sleep(RESULT_DISPLAY_HOLD_SEC)

    (predictions_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    total_time = round(sum(item["elapsed_sec"] + DISPLAY_TIME_OFFSET_SEC for item in summary), 4)
    yield {
        "type": "complete",
        "run_dir": str(run_dir),
        "record_count": len(summary),
        "total_time": total_time,
        "message": f"树莓派推理完成，共处理 {len(summary)} 张图片，总耗时 {total_time:.4f}s",
        "terminal": f"Done. {len(summary)} images processed in {total_time:.4f}s. Results saved to {_edge_display_path(run_dir)}",
    }


def run_inference(
    input_dir: Path | str = DEFAULT_INPUT_DIR,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    results_root: Path | str = DEFAULT_RESULTS_ROOT,
    imgsz: int = 640,
    task: str = "detect",
) -> Path:
    run_dir: Path | None = None
    for event in stream_inference(input_dir=input_dir, model_path=model_path, results_root=results_root, imgsz=imgsz, task=task):
        if event["type"] == "complete":
            run_dir = Path(event["run_dir"])
    if run_dir is None:
        raise RuntimeError("推理流程未返回完成状态。")
    return run_dir


def main() -> None:
    run_dir = run_inference()
    print(f"推理完成，结果已保存到：{run_dir}")


if __name__ == "__main__":
    main()
