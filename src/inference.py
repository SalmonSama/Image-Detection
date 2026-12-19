from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

# SUT / BOI-STEM++ inspired colors (RGB)
PRED_BOX_COLOR_RGB = (249, 115, 22)   # Orange #F97316
PRED_BADGE_BG_RGB = (234, 88, 12)     # Deep Orange #EA580C
PRED_ALT_BG_RGB = (124, 58, 237)      # Violet #7C3AED
GT_BOX_COLOR_RGB = (16, 185, 129)     # Emerald #10B981
WHITE_RGB = (255, 255, 255)


def load_model(model_path: str) -> YOLO:
    """Load a YOLO .pt or .onnx detection model."""
    return YOLO(str(model_path), task="detect")


def _draw_label_badge(
    img_rgb: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    bg_rgb: tuple[int, int, int],
    text_rgb: tuple[int, int, int] = WHITE_RGB,
    font_scale: float = 0.5,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 5, 4
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2
    h, w = img_rgb.shape[:2]
    top_y = y1 - box_h
    if top_y < 0:
        top_y = y1
    bot_y = min(h, top_y + box_h)
    right_x = min(w, x1 + box_w)
    cv2.rectangle(img_rgb, (max(0, x1), top_y), (right_x, bot_y), bg_rgb, -1)
    cv2.putText(
        img_rgb,
        text,
        (max(0, x1) + pad_x, bot_y - baseline - pad_y),
        font,
        font_scale,
        text_rgb,
        thickness,
        cv2.LINE_AA,
    )


def draw_detections(
    image_rgb: np.ndarray,
    detections: list[dict],
    box_thickness: int = 2,
    show_labels: bool = True,
    show_conf: bool = True,
) -> np.ndarray:
    """Draw styled bounding boxes and labels onto an RGB image copy."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    font_scale = max(0.42, min(0.72, w / 900.0))
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        badge_color = PRED_BADGE_BG_RGB if i % 2 == 0 else PRED_ALT_BG_RGB
        cv2.rectangle(canvas, (x1, y1), (x2, y2), badge_color, box_thickness)
        if show_labels:
            if show_conf:
                label = f"#{det['id']} {det['class_name']} {det['confidence'] * 100:.0f}%"
            else:
                label = f"#{det['id']} {det['class_name']}"
            _draw_label_badge(canvas, label, x1, y1, badge_color, font_scale=font_scale)
    return canvas


def predict_image(
    model: YOLO,
    image_rgb: np.ndarray,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 416,
    filter_person_only: bool = False,
    box_thickness: int = 2,
    show_labels: bool = True,
    show_conf: bool = True,
) -> tuple[np.ndarray, list[dict], float]:
    """Run object detection on an RGB numpy image.

    Returns (annotated_rgb, detections_list, inference_ms).
    """
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    results = model.predict(
        source=image_bgr,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device="cpu",
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    h, w = image_rgb.shape[:2]
    img_area = float(max(1, w * h))
    res = results[0]
    names = res.names or {}
    boxes = res.boxes

    detections: list[dict] = []
    if boxes is not None and len(boxes) > 0:
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        order = np.argsort(-conf_arr)
        det_idx = 1
        for k in order:
            cls_id = int(cls_arr[k])
            cls_name = str(names.get(cls_id, cls_id))
            if filter_person_only and cls_name.lower() != "person":
                continue
            x1, y1, x2, y2 = [float(v) for v in xyxy_arr[k]]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            area_pct = (bw * bh) / img_area * 100.0
            detections.append(
                {
                    "id": det_idx,
                    "class_id": cls_id,
                    "class_name": "Person" if cls_name.lower() == "person" else cls_name,
                    "confidence": round(float(conf_arr[k]), 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "width_px": round(bw, 1),
                    "height_px": round(bh, 1),
                    "area_pct": round(area_pct, 2),
                }
            )
            det_idx += 1

    annotated_rgb = draw_detections(
        image_rgb,
        detections,
        box_thickness=box_thickness,
        show_labels=show_labels,
        show_conf=show_conf,
    )
    return annotated_rgb, detections, round(elapsed_ms, 2)


def _nms_detections(detections: list[dict], iou_thresh: float = 0.45) -> list[dict]:
    """Class-agnostic greedy NMS over merged tiled + full-frame detections."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: list[dict] = []
    for cand in ordered:
        keep = True
        for prev in kept:
            if _box_iou(cand["bbox"], prev["bbox"]) >= iou_thresh:
                keep = False
                break
        if keep:
            kept.append(cand)
    for i, d in enumerate(kept, start=1):
        d["id"] = i
    return kept


def predict_image_tiled(
    model: YOLO,
    image_rgb: np.ndarray,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    filter_person_only: bool = False,
    box_thickness: int = 2,
    show_labels: bool = True,
    show_conf: bool = True,
    overlap: float = 0.20,
) -> tuple[np.ndarray, list[dict], float]:
    """High-recall CCTV detection: full-frame + 2x2 overlapping tiles merged via NMS."""
    h, w = image_rgb.shape[:2]
    img_area = float(max(1, w * h))
    t0 = time.perf_counter()

    def _run_crop(crop_rgb: np.ndarray, ox: int, oy: int) -> list[dict]:
        crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        res = model.predict(
            source=crop_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device="cpu",
            verbose=False,
        )[0]
        names = res.names or {}
        boxes = res.boxes
        out: list[dict] = []
        if boxes is None or len(boxes) == 0:
            return out
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        for k in range(len(xyxy_arr)):
            cls_id = int(cls_arr[k])
            cls_name = str(names.get(cls_id, cls_id))
            if filter_person_only and cls_name.lower() != "person":
                continue
            x1 = max(0.0, float(xyxy_arr[k][0]) + ox)
            y1 = max(0.0, float(xyxy_arr[k][1]) + oy)
            x2 = min(float(w), float(xyxy_arr[k][2]) + ox)
            y2 = min(float(h), float(xyxy_arr[k][3]) + oy)
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw < 2.0 or bh < 2.0:
                continue
            out.append(
                {
                    "id": 0,
                    "class_id": cls_id,
                    "class_name": "Person" if cls_name.lower() == "person" else cls_name,
                    "confidence": round(float(conf_arr[k]), 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "width_px": round(bw, 1),
                    "height_px": round(bh, 1),
                    "area_pct": round((bw * bh) / img_area * 100.0, 2),
                }
            )
        return out

    merged: list[dict] = []
    # Full frame pass for large/medium people
    merged.extend(_run_crop(image_rgb, 0, 0))

    # 2x2 overlapping tiles for small/seated/distant people
    if w >= 600 and h >= 400:
        tile_w = int(round(w * (0.5 + overlap / 2.0)))
        tile_h = int(round(h * (0.5 + overlap / 2.0)))
        xs = [0, max(0, w - tile_w)]
        ys = [0, max(0, h - tile_h)]
        for oy in ys:
            for ox in xs:
                crop = image_rgb[oy : oy + tile_h, ox : ox + tile_w]
                merged.extend(_run_crop(crop, ox, oy))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    detections = _nms_detections(merged, iou_thresh=iou)
    annotated_rgb = draw_detections(
        image_rgb,
        detections,
        box_thickness=box_thickness,
        show_labels=show_labels,
        show_conf=show_conf,
    )
    return annotated_rgb, detections, round(elapsed_ms, 2)


def inspect_video_metadata(video_path: str | Path) -> dict:
    """Inspect basic video metadata via OpenCV."""
    p = Path(video_path)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {
            "filename": p.name,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "total_frames": 0,
            "duration_sec": 0.0,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0,
        }
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    dur = round(total / fps, 1) if fps > 0 else 0.0
    return {
        "filename": p.name,
        "width": w,
        "height": h,
        "fps": round(fps, 1),
        "total_frames": total,
        "duration_sec": dur,
        "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0,
    }


def load_yolo_ground_truth(label_path: Path, img_w: int, img_h: int) -> list[list[float]]:
    """Parse YOLO normalized xywh labels into pixel xyxy boxes."""
    if not label_path.exists():
        return []
    boxes: list[list[float]] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        _, xc, yc, bw, bh = parts[:5]
        xc_f, yc_f, bw_f, bh_f = float(xc), float(yc), float(bw), float(bh)
        x1 = max(0.0, (xc_f - bw_f / 2.0) * img_w)
        y1 = max(0.0, (yc_f - bh_f / 2.0) * img_h)
        x2 = min(float(img_w), (xc_f + bw_f / 2.0) * img_w)
        y2 = min(float(img_h), (yc_f + bh_f / 2.0) * img_h)
        boxes.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
    return boxes


def draw_ground_truth(
    image_rgb: np.ndarray,
    gt_boxes: list[list[float]],
    box_thickness: int = 2,
    show_labels: bool = True,
) -> np.ndarray:
    """Draw emerald Ground Truth bounding boxes on an RGB image copy."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    font_scale = max(0.42, min(0.7, w / 900.0))
    for i, box in enumerate(gt_boxes, start=1):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), GT_BOX_COLOR_RGB, box_thickness)
        if show_labels:
            _draw_label_badge(canvas, f"GT #{i}", x1, y1, GT_BOX_COLOR_RGB, font_scale=font_scale)
    return canvas


def _box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_image_match_stats(
    pred_boxes: list[list[float]],
    gt_boxes: list[list[float]],
    iou_thresh: float = 0.5,
) -> dict:
    """Greedy 1-to-1 IoU matching for per-image TP / FP / FN / P / R / F1."""
    matched_gt: set[int] = set()
    tp = 0
    for pb in pred_boxes:
        best_iou = 0.0
        best_j = -1
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            val = _box_iou(pb, gb)
            if val >= iou_thresh and val > best_iou:
                best_iou = val
                best_j = j
        if best_j >= 0:
            matched_gt.add(best_j)
            tp += 1

    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(gt_boxes) == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if len(pred_boxes) == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _transcode_to_h264(raw_path: Path, output_mp4_path: Path) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(raw_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not output_mp4_path.exists():
        raise RuntimeError(f"FFmpeg H.264 transcode failed: {proc.stderr[-600:]}")


def create_demo_video_from_images(
    image_paths: list[Path],
    output_mp4_path: Path,
    fps: float = 2.0,
    frames_per_image: int = 3,
    target_size: tuple[int, int] = (416, 416),
) -> Path:
    """Create a browser-playable H.264 demo MP4 from a list of dataset images."""
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_path = Path(tmp) / "raw_demo.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_path), fourcc, fps, target_size)
        for p in image_paths:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            resized = cv2.resize(bgr, target_size)
            for _ in range(frames_per_image):
                writer.write(resized)
        writer.release()
        _transcode_to_h264(raw_path, output_mp4_path)
    return output_mp4_path


def process_video(
    model: YOLO,
    input_video_path: str | Path,
    output_mp4_path: str | Path,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    frame_stride: int = 1,
    filter_person_only: bool = False,
    tiled: bool = False,
    box_thickness: int = 2,
    show_labels: bool = True,
    show_conf: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
    progress_file: str | Path | None = None,
) -> dict:
    """Run frame-by-frame detection on a video and export H.264 MP4."""
    import json as _json

    input_path = Path(input_video_path)
    output_path = Path(output_mp4_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pfile = Path(progress_file) if progress_file else None
    last_emit_ts = 0.0

    def _safe_write_progress(path: Path, payload: dict) -> None:
        text = _json.dumps(payload, ensure_ascii=False)
        tmp_p = path.with_suffix(".tmp")
        for attempt in range(8):
            try:
                tmp_p.write_text(text, encoding="utf-8")
                tmp_p.replace(path)
                return
            except (PermissionError, OSError):
                time.sleep(0.025 * (attempt + 1))
        # Swallow transient lock errors on intermediate progress ticks
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass

    def _emit_progress(pct: float, msg: str, frame: int = 0, total: int = 0) -> None:
        nonlocal last_emit_ts
        if progress_cb:
            progress_cb(pct, msg)
        if pfile:
            now = time.perf_counter()
            if pct < 0.95 and (now - last_emit_ts) < 0.25:
                return
            last_emit_ts = now
            _safe_write_progress(
                pfile,
                {
                    "state": "running",
                    "pct": round(float(pct), 4),
                    "message": msg,
                    "frame": frame,
                    "total_frames": total,
                },
            )

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(frame_stride))
    detector = predict_image_tiled if tiled else predict_image

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        raw_out = Path(tmp) / "raw_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out), fourcc, fps, (width, height))
        try:
            frame_idx = 0
            processed_frames = 0
            latencies: list[float] = []
            frame_counts: list[dict] = []
            last_detections: list[dict] = []

            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                if frame_idx % stride == 0:
                    annotated_rgb, dets, infer_ms = detector(
                        model=model,
                        image_rgb=frame_rgb,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        filter_person_only=filter_person_only,
                        box_thickness=box_thickness,
                        show_labels=show_labels,
                        show_conf=show_conf,
                    )
                    last_detections = dets
                    latencies.append(infer_ms)
                    processed_frames += 1
                else:
                    annotated_rgb = draw_detections(
                        frame_rgb,
                        last_detections,
                        box_thickness=box_thickness,
                        show_labels=show_labels,
                        show_conf=show_conf,
                    )

                # Overlay subtle HUD badge
                count = len(last_detections)
                avg_c = float(np.mean([d["confidence"] for d in last_detections])) if count else 0.0
                mode_tag = " | CCTV Tiled" if tiled else ""
                hud = f"People: {count} | Frame: {frame_idx + 1}{mode_tag}"
                _draw_label_badge(annotated_rgb, hud, 10, 34, (30, 27, 75), font_scale=0.58, thickness=1)

                writer.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
                frame_counts.append(
                    {
                        "frame": frame_idx + 1,
                        "time_sec": round(frame_idx / fps, 2),
                        "count": count,
                        "avg_conf": round(avg_c, 4),
                    }
                )
                frame_idx += 1
                if total_frames > 0 and (frame_idx % max(1, stride) == 0 or frame_idx == total_frames):
                    _emit_progress(
                        min(0.92, frame_idx / total_frames),
                        f"Processing frame {frame_idx}/{total_frames}...",
                        frame_idx,
                        total_frames,
                    )
        finally:
            cap.release()
            writer.release()

        _emit_progress(0.95, "Encoding browser-compatible H.264 MP4...", frame_idx, total_frames)
        _transcode_to_h264(raw_out, output_path)
        _emit_progress(1.0, "Done!", frame_idx, total_frames)

    counts = [r["count"] for r in frame_counts]
    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    return {
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "total_frames": frame_idx,
        "processed_frames": processed_frames,
        "frame_stride": stride,
        "tiled": bool(tiled),
        "peak_people": int(max(counts)) if counts else 0,
        "avg_people": round(float(np.mean(counts)), 2) if counts else 0.0,
        "avg_latency_ms": round(avg_lat, 2),
        "effective_fps": round(1000.0 / avg_lat, 2) if avg_lat > 0 else 0.0,
        "frame_counts": frame_counts,
        "output_path": str(output_path),
    }
