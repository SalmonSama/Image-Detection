from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    compute_image_match_stats,
    draw_ground_truth,
    load_model,
    load_yolo_ground_truth,
    predict_image,
    predict_image_tiled,
)

MODELS_DIR = ROOT / "models"
DATASET_DIR = ROOT / "dataset" / "People-1"
EXPERIMENTS_PATH = ROOT / "artifacts" / "experiments.json"

_MODEL_CACHE: dict[tuple[str, float], object] = {}


def _resolve_model(model_key: str) -> tuple[str, bool, bool]:
    """Return (path_or_name, is_onnx, filter_person_only)."""
    if model_key == "best_pt":
        return str(MODELS_DIR / "best.pt"), False, False
    if model_key == "best_fast":
        fast_p = MODELS_DIR / "best_fast.pt"
        if fast_p.exists():
            return str(fast_p), False, False
        return str(MODELS_DIR / "best.pt"), False, False
    if model_key == "best_onnx":
        return str(MODELS_DIR / "best.onnx"), True, False
    if model_key == "yolo26s_coco":
        return str(ROOT / "yolo26s.pt"), False, True
    if model_key == "yolo26n_coco":
        return str(ROOT / "yolo26n.pt"), False, True
    p = Path(model_key)
    if p.exists():
        return str(p), p.suffix.lower() == ".onnx", False
    return str(MODELS_DIR / "best.pt"), False, False


def _get_onnx_imgsz() -> int:
    if EXPERIMENTS_PATH.exists():
        try:
            data = json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8"))
            return int(data.get("export", {}).get("onnx_imgsz", 640))
        except Exception:
            pass
    return 640


def _get_model(path_str: str):
    p = Path(path_str)
    mtime = p.stat().st_mtime if p.exists() else 0.0
    key = (path_str, mtime)
    if key not in _MODEL_CACHE:
        for k in [k for k in _MODEL_CACHE if k[0] == path_str]:
            del _MODEL_CACHE[k]
        _MODEL_CACHE[key] = load_model(path_str)
    return _MODEL_CACHE[key]


def _rgb_to_b64_png(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_bgr_from_req(req: dict) -> np.ndarray | None:
    b64 = req.get("image_b64")
    if b64:
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    image_path = req.get("image_path")
    if image_path:
        p = Path(image_path)
        if p.exists():
            arr = np.frombuffer(p.read_bytes(), dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return None


def _run_predict(req: dict) -> dict:
    model_key = str(req.get("model_key", "best_pt"))
    path_str, is_onnx, filter_person = _resolve_model(model_key)
    conf = float(req.get("conf", 0.25))
    iou = float(req.get("iou", 0.45))
    req_imgsz = int(req.get("imgsz", 640))
    imgsz = _get_onnx_imgsz() if is_onnx else req_imgsz
    tiled = bool(req.get("tiled", False))
    box_thickness = int(req.get("box_thickness", 2))
    show_labels = bool(req.get("show_labels", True))
    show_conf = bool(req.get("show_conf", True))
    crowd_alert = int(req.get("crowd_alert", 5))
    return_image = bool(req.get("return_image", True))

    img_bgr = _decode_bgr_from_req(req)
    if img_bgr is None:
        return {"ok": False, "error": "Failed to decode image"}

    h, w = img_bgr.shape[:2]
    img_area = float(max(1, w * h))
    model = _get_model(path_str)

    # Fast in-memory JSON-only path for smooth 60/144 FPS canvas overlay
    if not return_image and not tiled:
        t0 = time.perf_counter()
        res = model.predict(
            source=img_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device="cpu",
            verbose=False,
        )[0]
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        names = res.names or {}
        boxes = res.boxes
        dets: list[dict] = []
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            order = np.argsort(-conf_arr)
            det_idx = 1
            for k in order:
                cls_id = int(cls_arr[k])
                cls_name = str(names.get(cls_id, cls_id))
                if filter_person and cls_name.lower() != "person":
                    continue
                x1, y1, x2, y2 = [float(v) for v in xyxy_arr[k]]
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                dets.append(
                    {
                        "id": det_idx,
                        "class_id": cls_id,
                        "class_name": "Person" if cls_name.lower() == "person" else cls_name,
                        "confidence": round(float(conf_arr[k]), 4),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "bbox_norm": [
                            round(max(0.0, min(1.0, x1 / w)), 4),
                            round(max(0.0, min(1.0, y1 / h)), 4),
                            round(max(0.0, min(1.0, x2 / w)), 4),
                            round(max(0.0, min(1.0, y2 / h)), 4),
                        ],
                        "width_px": round(bw, 1),
                        "height_px": round(bh, 1),
                        "area_pct": round((bw * bh) / img_area * 100.0, 2),
                    }
                )
                det_idx += 1
        avg_conf = float(np.mean([d["confidence"] for d in dets])) if dets else 0.0
        return {
            "ok": True,
            "model_key": model_key,
            "model_path": Path(path_str).name,
            "imgsz_used": imgsz,
            "tiled": False,
            "count": len(dets),
            "avg_conf": round(avg_conf, 4),
            "inference_ms": infer_ms,
            "crowd_alert": len(dets) >= crowd_alert,
            "detections": dets,
            "width": int(w),
            "height": int(h),
            "annotated_b64": None,
        }

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    fn = predict_image_tiled if tiled else predict_image
    annotated_rgb, dets, infer_ms = fn(
        model=model,
        image_rgb=img_rgb,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        filter_person_only=filter_person,
        box_thickness=box_thickness,
        show_labels=show_labels,
        show_conf=show_conf,
    )
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        d["bbox_norm"] = [
            round(max(0.0, min(1.0, x1 / w)), 4),
            round(max(0.0, min(1.0, y1 / h)), 4),
            round(max(0.0, min(1.0, x2 / w)), 4),
            round(max(0.0, min(1.0, y2 / h)), 4),
        ]

    output_path = req.get("output_path")
    if return_image and output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(annotated_rgb).save(output_path, format="PNG")

    avg_conf = float(np.mean([d["confidence"] for d in dets])) if dets else 0.0
    return {
        "ok": True,
        "model_key": model_key,
        "model_path": Path(path_str).name,
        "imgsz_used": imgsz,
        "tiled": tiled,
        "count": len(dets),
        "avg_conf": round(avg_conf, 4),
        "inference_ms": infer_ms,
        "crowd_alert": len(dets) >= crowd_alert,
        "detections": dets,
        "width": int(w),
        "height": int(h),
        "annotated_b64": _rgb_to_b64_png(annotated_rgb) if return_image else None,
    }


def _run_compare_test(req: dict) -> dict:
    filename = str(req["filename"])
    if "/" in filename or "\\" in filename or ".." in filename:
        return {"ok": False, "error": "Invalid filename"}
    img_path = DATASET_DIR / "test" / "images" / filename
    if not img_path.exists():
        return {"ok": False, "error": f"Test image not found: {filename}"}
    lbl_path = DATASET_DIR / "test" / "labels" / f"{img_path.stem}.txt"

    img_rgb = np.array(Image.open(img_path).convert("RGB"))
    h, w = img_rgb.shape[:2]
    box_thickness = int(req.get("box_thickness", 2))
    show_labels = bool(req.get("show_labels", True))
    show_conf = bool(req.get("show_conf", True))
    gt_boxes = load_yolo_ground_truth(lbl_path, w, h)
    gt_canvas = draw_ground_truth(img_rgb, gt_boxes, box_thickness=box_thickness, show_labels=show_labels)

    model_key = str(req.get("model_key", "best_pt"))
    path_str, is_onnx, filter_person = _resolve_model(model_key)
    conf = float(req.get("conf", 0.25))
    iou = float(req.get("iou", 0.45))
    req_imgsz = int(req.get("imgsz", 640))
    imgsz = _get_onnx_imgsz() if is_onnx else req_imgsz
    tiled = bool(req.get("tiled", False))
    model = _get_model(path_str)

    fn = predict_image_tiled if tiled else predict_image
    pred_canvas, dets, infer_ms = fn(
        model=model,
        image_rgb=img_rgb,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        filter_person_only=filter_person,
        box_thickness=box_thickness,
        show_labels=show_labels,
        show_conf=show_conf,
    )
    match = compute_image_match_stats([d["bbox"] for d in dets], gt_boxes, iou_thresh=0.5)
    return {
        "ok": True,
        "filename": filename,
        "gt_count": len(gt_boxes),
        "pred_count": len(dets),
        "inference_ms": infer_ms,
        "imgsz_used": imgsz,
        "match": match,
        "detections": dets,
        "gt_b64": _rgb_to_b64_png(gt_canvas),
        "pred_b64": _rgb_to_b64_png(pred_canvas),
    }


def _run_benchmark(_req: dict) -> dict:
    test_imgs = sorted((DATASET_DIR / "test" / "images").glob("*.jpg"))
    pt_path = MODELS_DIR / "best.pt"
    onnx_path = MODELS_DIR / "best.onnx"
    if not test_imgs or not pt_path.exists() or not onnx_path.exists():
        return {"ok": False, "error": "Missing test images or models/best.pt / models/best.onnx"}

    imgsz = _get_onnx_imgsz()
    sample_rgb = np.array(Image.open(test_imgs[0]).convert("RGB"))
    pt_model = _get_model(str(pt_path))
    onnx_model = _get_model(str(onnx_path))

    predict_image(pt_model, sample_rgb, imgsz=imgsz)
    predict_image(onnx_model, sample_rgb, imgsz=imgsz)

    pt_times = [predict_image(pt_model, sample_rgb, imgsz=imgsz)[2] for _ in range(5)]
    onnx_times = [predict_image(onnx_model, sample_rgb, imgsz=imgsz)[2] for _ in range(5)]

    return {
        "ok": True,
        "imgsz": imgsz,
        "sample_image": test_imgs[0].name,
        "results": [
            {
                "format": "PyTorch (.pt)",
                "avg_ms": round(float(np.mean(pt_times)), 2),
                "min_ms": round(float(min(pt_times)), 2),
                "max_ms": round(float(max(pt_times)), 2),
                "size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
            },
            {
                "format": "ONNX (.onnx)",
                "avg_ms": round(float(np.mean(onnx_times)), 2),
                "min_ms": round(float(min(onnx_times)), 2),
                "max_ms": round(float(max(onnx_times)), 2),
                "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
            },
        ],
    }


def main() -> None:
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    def reply(obj: dict, req_id=None) -> None:
        if req_id is not None:
            obj["req_id"] = req_id
        real_stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        real_stdout.flush()

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req_id = None
        try:
            req = json.loads(raw)
            req_id = req.get("req_id")
            op = req.get("op")
            if op == "ping":
                reply({"ok": True, "op": "ping"}, req_id)
            elif op == "predict_image":
                reply(_run_predict(req), req_id)
            elif op == "compare_test":
                reply(_run_compare_test(req), req_id)
            elif op == "benchmark":
                reply(_run_benchmark(req), req_id)
            else:
                reply({"ok": False, "error": f"Unknown op: {op}"}, req_id)
        except Exception as exc:
            reply({"ok": False, "error": str(exc)}, req_id)


if __name__ == "__main__":
    main()
