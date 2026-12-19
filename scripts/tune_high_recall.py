from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "dataset" / "People-1" / "data.yaml"
RUNS_PROJECT = ROOT / "runs" / "people_tuning"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
BEST_RUN_DIR = ARTIFACTS_DIR / "best_run"
BEST_TEST_VAL_DIR = ARTIFACTS_DIR / "best_test_val"
EXPERIMENTS_PATH = ARTIFACTS_DIR / "experiments.json"
VIDEO_DIR = ROOT / "video"

PLOT_FILES = [
    "BoxF1_curve.png",
    "BoxF1_curve.svg",
    "BoxP_curve.png",
    "BoxP_curve.svg",
    "BoxR_curve.png",
    "BoxR_curve.svg",
    "BoxPR_curve.png",
    "BoxPR_curve.svg",
    "confusion_matrix.png",
    "confusion_matrix.svg",
    "confusion_matrix_normalized.png",
    "confusion_matrix_normalized.svg",
    "results.png",
    "results.svg",
    "labels.jpg",
    "val_batch0_pred.jpg",
    "val_batch1_pred.jpg",
    "val_batch0_labels.jpg",
    "results.csv",
    "args.yaml",
]

NEW_EXPERIMENTS = [
    {
        "name": "exp4_yolo26n_640_frozen",
        "label": "Exp 4: YOLO26n 640 (Frozen Backbone)",
        "description": "Transfer-learning YOLO26n at 640px with freeze=10, strong scale/brightness aug for small & low-light people.",
        "base_model": "yolo26n.pt",
        "imgsz": 640,
        "epochs": 10,
        "batch": 16,
        "freeze": 10,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "cos_lr": True,
        "scale": 0.6,
        "mosaic": 1.0,
        "fliplr": 0.5,
        "hsv_v": 0.5,
    },
    {
        "name": "exp5_yolo26s_640_frozen",
        "label": "Exp 5: YOLO26s 640 (High-Recall)",
        "description": "Larger YOLO26s backbone frozen (freeze=10) fine-tuned at 640px with cosine LR for maximum person recall on CCTV.",
        "base_model": "yolo26s.pt",
        "imgsz": 640,
        "epochs": 10,
        "batch": 16,
        "freeze": 10,
        "optimizer": "AdamW",
        "lr0": 0.0008,
        "cos_lr": True,
        "scale": 0.6,
        "mosaic": 1.0,
        "fliplr": 0.5,
        "hsv_v": 0.5,
    },
]


def safe_f1(p: float, r: float) -> float:
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def extract_metrics(val_res) -> dict:
    p = float(val_res.box.mp)
    r = float(val_res.box.mr)
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)
    f1 = safe_f1(p, r)
    speed = val_res.speed or {}
    infer_ms = float(speed.get("inference", 0.0))
    pre_ms = float(speed.get("preprocess", 0.0))
    post_ms = float(speed.get("postprocess", 0.0))
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "preprocess_ms": round(pre_ms, 2),
        "inference_ms": round(infer_ms, 2),
        "postprocess_ms": round(post_ms, 2),
        "total_ms": round(pre_ms + infer_ms + post_ms, 2),
    }


def benchmark_project_videos(model: YOLO, imgsz: int = 640, conf: float = 0.25) -> tuple[dict, float]:
    per_video: dict[str, float] = {}
    all_counts: list[int] = []
    if not VIDEO_DIR.exists():
        return per_video, 0.0
    for vp in sorted(VIDEO_DIR.glob("*.mp4")):
        cap = cv2.VideoCapture(str(vp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n <= 0:
            cap.release()
            continue
        idxs = sorted({0, n // 4, n // 2, (3 * n) // 4})
        counts: list[int] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            res = model.predict(frame, conf=conf, imgsz=imgsz, device="cpu", verbose=False)[0]
            c = len(res.boxes) if res.boxes is not None else 0
            counts.append(c)
            all_counts.append(c)
        cap.release()
        if counts:
            per_video[vp.name] = round(float(np.mean(counts)), 2)
    overall = round(float(np.mean(all_counts)), 2) if all_counts else 0.0
    return per_video, overall


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Missing {DATA_YAML}")

    existing_experiments: list[dict] = []
    if EXPERIMENTS_PATH.exists():
        with open(EXPERIMENTS_PATH, encoding="utf-8") as f:
            prev = json.load(f)
        new_names = {e["name"] for e in NEW_EXPERIMENTS}
        existing_experiments = [r for r in prev.get("experiments", []) if r.get("name") not in new_names]
        # Ensure previous experiments record base_model
        for r in existing_experiments:
            r.setdefault("base_model", "yolo26n.pt")
            r.setdefault("freeze", 0)

    results = list(existing_experiments)

    for idx, exp in enumerate(NEW_EXPERIMENTS):
        print(f"\n{'=' * 72}")
        print(f"[NEW {idx + 1}/{len(NEW_EXPERIMENTS)}] {exp['name']} ({exp['label']})")
        print(f"{'=' * 72}")

        t0 = time.perf_counter()
        model = YOLO(exp["base_model"])
        model.train(
            data=str(DATA_YAML),
            imgsz=exp["imgsz"],
            epochs=exp["epochs"],
            batch=exp["batch"],
            freeze=exp["freeze"],
            optimizer=exp["optimizer"],
            lr0=exp["lr0"],
            cos_lr=exp["cos_lr"],
            scale=exp["scale"],
            mosaic=exp["mosaic"],
            fliplr=exp["fliplr"],
            hsv_v=exp["hsv_v"],
            device="cpu",
            workers=0,
            cache="ram",
            project=str(RUNS_PROJECT),
            name=exp["name"],
            exist_ok=True,
            plots=True,
            seed=42,
            verbose=False,
        )
        train_sec = round(time.perf_counter() - t0, 2)

        run_dir = RUNS_PROJECT / exp["name"]
        best_weights = run_dir / "weights" / "best.pt"
        if not best_weights.exists():
            best_weights = run_dir / "weights" / "last.pt"

        eval_model = YOLO(str(best_weights))
        val_res = eval_model.val(
            data=str(DATA_YAML),
            split="val",
            imgsz=exp["imgsz"],
            device="cpu",
            workers=0,
            plots=False,
            verbose=False,
        )
        test_res = eval_model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=exp["imgsz"],
            device="cpu",
            workers=0,
            plots=False,
            verbose=False,
        )
        val_metrics = extract_metrics(val_res)
        test_metrics = extract_metrics(test_res)
        per_video, vid_avg = benchmark_project_videos(eval_model, imgsz=exp["imgsz"], conf=0.25)

        record = {
            **exp,
            "run_dir": str(run_dir),
            "best_weights": str(best_weights),
            "train_duration_sec": train_sec,
            "avg_sec_per_epoch": round(train_sec / exp["epochs"], 2),
            "val": val_metrics,
            "test": test_metrics,
            "video_detections_by_file": per_video,
            "video_avg_detections": vid_avg,
        }
        results.append(record)
        print(
            f"Done {exp['name']} in {train_sec:.1f}s ({record['avg_sec_per_epoch']:.1f}s/ep) | "
            f"VAL mAP50={val_metrics['map50']:.4f} R={val_metrics['recall']:.4f} P={val_metrics['precision']:.4f} F1={val_metrics['f1']:.4f} | "
            f"TEST mAP50={test_metrics['map50']:.4f} R={test_metrics['recall']:.4f} | "
            f"VIDEO avg={vid_avg:.2f} {per_video}"
        )

    # Also backfill video check on older exp1-exp3 if missing? Keep fast: only evaluate new ones + select winner by val.map50 -> val.recall -> val.map50_95
    winner = max(
        results,
        key=lambda r: (r["val"]["map50"], r["val"]["recall"], r["val"]["map50_95"]),
    )
    print(f"\n{'*' * 72}")
    print(
        f"WINNER: {winner['name']} (base={winner.get('base_model', 'yolo26n.pt')}, imgsz={winner['imgsz']}, "
        f"VAL mAP50={winner['val']['map50']:.4f}, R={winner['val']['recall']:.4f}, mAP50-95={winner['val']['map50_95']:.4f})"
    )
    print(f"{'*' * 72}")

    # Copy winning weights -> models/best.pt
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest_pt = MODELS_DIR / "best.pt"
    shutil.copy2(winner["best_weights"], dest_pt)
    pt_size_mb = round(dest_pt.stat().st_size / (1024 * 1024), 2)

    # Export simplified ONNX at winner imgsz
    print(f"\nExporting {dest_pt} to ONNX (imgsz={winner['imgsz']}, simplify=True)...")
    export_model = YOLO(str(dest_pt))
    exported_path = Path(
        export_model.export(format="onnx", imgsz=winner["imgsz"], simplify=True, device="cpu")
    )
    dest_onnx = MODELS_DIR / "best.onnx"
    if exported_path.resolve() != dest_onnx.resolve():
        shutil.copy2(exported_path, dest_onnx)
    onnx_size_mb = round(dest_onnx.stat().st_size / (1024 * 1024), 2)
    print(f"Exported ONNX: {dest_onnx} ({onnx_size_mb:.2f} MB)")

    # Copy winning run plots into artifacts/best_run/
    if BEST_RUN_DIR.exists():
        shutil.rmtree(BEST_RUN_DIR)
    BEST_RUN_DIR.mkdir(parents=True, exist_ok=True)
    winner_run_dir = Path(winner["run_dir"])
    copied_plots = []
    for fname in PLOT_FILES:
        src = winner_run_dir / fname
        if src.exists():
            shutil.copy2(src, BEST_RUN_DIR / fname)
            copied_plots.append(fname)
    print(f"Copied {len(copied_plots)} artifacts to {BEST_RUN_DIR}")

    # Regenerate Test Set evaluation plots
    if BEST_TEST_VAL_DIR.exists():
        shutil.rmtree(BEST_TEST_VAL_DIR)
    print("\nRunning final Test Set evaluation with plots=True...")
    test_plot_model = YOLO(str(dest_pt))
    final_test_res = test_plot_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=winner["imgsz"],
        device="cpu",
        workers=0,
        plots=True,
        project=str(ARTIFACTS_DIR),
        name="best_test_val",
        exist_ok=True,
        verbose=False,
    )
    final_test_metrics = extract_metrics(final_test_res)

    # Save experiments.json
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "base_model": winner.get("base_model", "yolo26n.pt"),
        "device": "cpu",
        "data_yaml": str(DATA_YAML),
        "winner_name": winner["name"],
        "winner_label": winner["label"],
        "winner_imgsz": winner["imgsz"],
        "winner_val": winner["val"],
        "winner_test": final_test_metrics,
        "copied_plots": copied_plots,
        "export": {
            "pt_path": "models/best.pt",
            "pt_size_mb": pt_size_mb,
            "onnx_path": "models/best.onnx",
            "onnx_size_mb": onnx_size_mb,
            "onnx_imgsz": winner["imgsz"],
            "onnx_simplify": True,
        },
        "experiments": results,
    }
    with open(EXPERIMENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nUpdated {EXPERIMENTS_PATH}")
    print(f"Models ready: best.pt ({pt_size_mb:.2f} MB), best.onnx ({onnx_size_mb:.2f} MB, imgsz={winner['imgsz']})")


if __name__ == "__main__":
    main()
