from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    compute_image_match_stats,
    load_model,
    load_yolo_ground_truth,
    predict_image,
)

DATASET_DIR = ROOT / "dataset" / "People-1"
EXPERIMENTS_PATH = ROOT / "artifacts" / "experiments.json"

CONF_THRESH = 0.25
IOU_NMS = 0.45
IOU_MATCH = 0.50


def evaluate_split_report(model, split: str, imgsz: int) -> dict:
    img_dir = DATASET_DIR / split / "images"
    lbl_dir = DATASET_DIR / split / "labels"
    img_files = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for img_path in img_files:
        rgb = np.array(Image.open(img_path).convert("RGB"))
        h, w = rgb.shape[:2]
        gt_boxes = load_yolo_ground_truth(lbl_dir / f"{img_path.stem}.txt", w, h)
        _, dets, _ = predict_image(
            model=model,
            image_rgb=rgb,
            conf=CONF_THRESH,
            iou=IOU_NMS,
            imgsz=imgsz,
            filter_person_only=False,
        )
        pred_boxes = [d["bbox"] for d in dets]
        stats = compute_image_match_stats(pred_boxes, gt_boxes, iou_thresh=IOU_MATCH)
        total_tp += int(stats["tp"])
        total_fp += int(stats["fp"])
        total_fn += int(stats["fn"])

    support = total_tp + total_fn
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc_support = total_tp + total_fp + total_fn
    accuracy = total_tp / acc_support if acc_support > 0 else 0.0

    return {
        "split": split,
        "images": len(img_files),
        "conf_thresh": CONF_THRESH,
        "iou_thresh": IOU_MATCH,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "person": {
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1_score": round(f1, 2),
            "support": support,
        },
        "background_fp": total_fp,
        "accuracy": round(accuracy, 2),
        "accuracy_support": acc_support,
        "macro_avg": {
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1_score": round(f1, 2),
            "support": support,
        },
        "weighted_avg": {
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1_score": round(f1, 2),
            "support": support,
        },
    }


def main() -> None:
    if not EXPERIMENTS_PATH.exists():
        raise FileNotFoundError(f"Missing {EXPERIMENTS_PATH}")

    data = json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8"))
    experiments = data.get("experiments", [])

    for exp in experiments:
        name = exp["name"]
        weights = Path(exp.get("best_weights", ""))
        if not weights.exists():
            weights = ROOT / "runs" / "people_tuning" / name / "weights" / "best.pt"
        if not weights.exists():
            raise FileNotFoundError(f"Missing weights for {name}: {weights}")

        imgsz = int(exp["imgsz"])
        print(f"Evaluating {name} (imgsz={imgsz}) ...")
        model = load_model(str(weights))
        val_rep = evaluate_split_report(model, "valid", imgsz=imgsz)
        test_rep = evaluate_split_report(model, "test", imgsz=imgsz)

        exp["classification_report"] = {
            "val": val_rep,
            "test": test_rep,
        }
        print(
            f"  VAL : TP={val_rep['tp']} FP={val_rep['fp']} FN={val_rep['fn']} | "
            f"P={val_rep['person']['precision']:.2f} R={val_rep['person']['recall']:.2f} "
            f"F1={val_rep['person']['f1_score']:.2f} Acc={val_rep['accuracy']:.2f} support={val_rep['person']['support']}"
        )
        print(
            f"  TEST: TP={test_rep['tp']} FP={test_rep['fp']} FN={test_rep['fn']} | "
            f"P={test_rep['person']['precision']:.2f} R={test_rep['person']['recall']:.2f} "
            f"F1={test_rep['person']['f1_score']:.2f} Acc={test_rep['accuracy']:.2f} support={test_rep['person']['support']}"
        )

    EXPERIMENTS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nUpdated {EXPERIMENTS_PATH} with classification_report for {len(experiments)} models.")


if __name__ == "__main__":
    main()
