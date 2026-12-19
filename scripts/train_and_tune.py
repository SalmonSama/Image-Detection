from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "dataset" / "People-1" / "data.yaml"
RUNS_PROJECT = ROOT / "runs" / "people_tuning"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
BEST_RUN_DIR = ARTIFACTS_DIR / "best_run"
BEST_TEST_VAL_DIR = ARTIFACTS_DIR / "best_test_val"
EXPERIMENTS_PATH = ARTIFACTS_DIR / "experiments.json"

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

EXPERIMENTS = [
    {
        "name": "exp1_baseline_sgd",
        "label": "Exp 1: Baseline (SGD)",
        "description": "Standard SGD baseline at native 416x416 resolution with default mosaic.",
        "imgsz": 416,
        "epochs": 5,
        "batch": 16,
        "optimizer": "SGD",
        "lr0": 0.01,
        "cos_lr": False,
        "mosaic": 1.0,
        "fliplr": 0.5,
        "hsv_v": 0.4,
    },
    {
        "name": "exp2_adamw_cosine",
        "label": "Exp 2: AdamW + Cosine LR",
        "description": "AdamW optimizer with cosine learning rate schedule and moderated mosaic.",
        "imgsz": 416,
        "epochs": 8,
        "batch": 16,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "cos_lr": True,
        "mosaic": 0.8,
        "fliplr": 0.5,
        "hsv_v": 0.4,
    },
    {
        "name": "exp3_highres_adamw",
        "label": "Exp 3: High-Res 512 (AdamW)",
        "description": "Higher 512x512 input resolution with smaller batch size and cosine LR.",
        "imgsz": 512,
        "epochs": 5,
        "batch": 8,
        "optimizer": "AdamW",
        "lr0": 0.0005,
        "cos_lr": True,
        "mosaic": 0.8,
        "fliplr": 0.5,
        "hsv_v": 0.3,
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


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Prepared data.yaml not found at {DATA_YAML}. Run scripts/prepare_dataset.py first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_PROJECT.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []

    for idx, exp in enumerate(EXPERIMENTS):
        print(f"\n{'=' * 70}")
        print(f"[{idx + 1}/{len(EXPERIMENTS)}] Running {exp['name']} ({exp['label']})")
        print(f"{'=' * 70}")

        t0 = time.perf_counter()
        model = YOLO("yolo26n.pt")
        model.train(
            data=str(DATA_YAML),
            imgsz=exp["imgsz"],
            epochs=exp["epochs"],
            batch=exp["batch"],
            optimizer=exp["optimizer"],
            lr0=exp["lr0"],
            cos_lr=exp["cos_lr"],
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

        print(f"Evaluating {exp['name']} weights: {best_weights}")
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

        record = {
            **exp,
            "run_dir": str(run_dir),
            "best_weights": str(best_weights),
            "train_duration_sec": train_sec,
            "avg_sec_per_epoch": round(train_sec / exp["epochs"], 2),
            "val": val_metrics,
            "test": test_metrics,
        }
        results.append(record)

        print(
            f"Done {exp['name']} in {train_sec:.1f}s ({record['avg_sec_per_epoch']:.1f}s/ep) | "
            f"VAL mAP50={val_metrics['map50']:.4f} mAP50-95={val_metrics['map50_95']:.4f} "
            f"P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f} F1={val_metrics['f1']:.4f} | "
            f"TEST mAP50={test_metrics['map50']:.4f} mAP50-95={test_metrics['map50_95']:.4f}"
        )

    # Select winner by highest validation mAP50, tie-break mAP50_95
    winner = max(results, key=lambda r: (r["val"]["map50"], r["val"]["map50_95"]))
    print(f"\n{'*' * 70}")
    print(f"WINNER: {winner['name']} (val mAP50={winner['val']['map50']:.4f}, mAP50-95={winner['val']['map50_95']:.4f})")
    print(f"{'*' * 70}")

    # Copy winning weights to models/best.pt
    dest_pt = MODELS_DIR / "best.pt"
    shutil.copy2(winner["best_weights"], dest_pt)
    pt_size_mb = round(dest_pt.stat().st_size / (1024 * 1024), 2)

    # Export to ONNX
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

    # Copy winning run plots & logs into artifacts/best_run/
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

    # Generate test-set validation plots for the winning model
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
        "base_model": "yolo26n.pt",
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

    print(f"\nSaved experiment summary to {EXPERIMENTS_PATH}")
    print(
        f"Exported models: best.pt ({pt_size_mb:.2f} MB), best.onnx ({onnx_size_mb:.2f} MB, imgsz={winner['imgsz']})"
    )


if __name__ == "__main__":
    main()
