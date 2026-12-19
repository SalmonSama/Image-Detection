from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import load_model, process_video  # noqa: E402

MODELS_DIR = ROOT / "models"
EXPERIMENTS_PATH = ROOT / "artifacts" / "experiments.json"


def _resolve_model(model_key: str) -> tuple[str, bool, bool]:
    if model_key == "best_pt":
        return str(MODELS_DIR / "best.pt"), False, False
    if model_key == "best_onnx":
        return str(MODELS_DIR / "best.onnx"), True, False
    if model_key == "yolo26s_coco":
        return str(ROOT / "yolo26s.pt"), False, True
    if model_key == "yolo26n_coco":
        return str(ROOT / "yolo26n.pt"), False, True
    return str(MODELS_DIR / "best.pt"), False, False


def _get_onnx_imgsz() -> int:
    if EXPERIMENTS_PATH.exists():
        try:
            data = json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8"))
            return int(data.get("export", {}).get("onnx_imgsz", 640))
        except Exception:
            pass
    return 640


def _write_json(path: Path, payload: dict) -> None:
    import time

    text = json.dumps(payload, ensure_ascii=False)
    tmp = path.with_suffix(".tmp")
    for attempt in range(20):
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
            return
        except (PermissionError, OSError):
            time.sleep(0.04)
    # Fallback: write directly so final done/error status is never lost on Windows
    try:
        path.write_text(text, encoding="utf-8")
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--csv-output", required=True)
    ap.add_argument("--status-json", required=True)
    ap.add_argument("--video-url", required=True)
    ap.add_argument("--csv-url", required=True)
    ap.add_argument("--model", default="best_pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--tiled", action="store_true")
    ap.add_argument("--crowd-alert", type=int, default=5)
    ap.add_argument("--box-thickness", type=int, default=2)
    ap.add_argument("--show-labels", type=int, default=1)
    ap.add_argument("--show-conf", type=int, default=1)
    ap.add_argument("--source-name", default="")
    args = ap.parse_args()

    status_path = Path(args.status_json)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(
        status_path,
        {"state": "running", "pct": 0.02, "message": "Loading YOLO26 model...", "frame": 0, "total_frames": 0},
    )

    try:
        model_path, is_onnx, filter_person = _resolve_model(args.model)
        imgsz = _get_onnx_imgsz() if is_onnx else args.imgsz
        model = load_model(model_path)

        summary = process_video(
            model=model,
            input_video_path=args.input,
            output_mp4_path=args.output,
            conf=args.conf,
            iou=args.iou,
            imgsz=imgsz,
            frame_stride=args.stride,
            filter_person_only=filter_person,
            tiled=bool(args.tiled),
            box_thickness=args.box_thickness,
            show_labels=bool(args.show_labels),
            show_conf=bool(args.show_conf),
            progress_file=status_path,
        )

        # Write frame count CSV
        csv_path = Path(args.csv_output)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["frame", "time_sec", "count", "avg_conf"])
            writer.writeheader()
            writer.writerows(summary["frame_counts"])

        _write_json(
            status_path,
            {
                "state": "done",
                "pct": 1.0,
                "message": "Done!",
                "source_name": args.source_name or Path(args.input).name,
                "model_key": args.model,
                "imgsz_used": imgsz,
                "crowd_alert": args.crowd_alert,
                "video_url": args.video_url,
                "csv_url": args.csv_url,
                **summary,
            },
        )
    except Exception as exc:
        _write_json(
            status_path,
            {
                "state": "error",
                "pct": 0.0,
                "message": str(exc),
                "trace": traceback.format_exc()[-1000:],
            },
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
