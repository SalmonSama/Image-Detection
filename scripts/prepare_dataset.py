from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "People.v1i.yolo26.zip"
EXTRACT_DIR = ROOT / "dataset" / "People-1"
ARTIFACTS_DIR = ROOT / "artifacts"
STATS_PATH = ARTIFACTS_DIR / "dataset_stats.json"


def extract_dataset() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset zip not found: {ZIP_PATH}")

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)

    # Rewrite data.yaml with forward-slash absolute path for reliable Windows Ultralytics resolution
    data_yaml = {
        "path": EXTRACT_DIR.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["Person"],
        "roboflow": {
            "workspace": "capstone-ssbpj",
            "project": "people-fycjl",
            "version": 1,
            "license": "CC BY 4.0",
            "url": "https://universe.roboflow.com/capstone-ssbpj/people-fycjl/dataset/1",
        },
    }
    yaml_path = EXTRACT_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"Extracted dataset to {EXTRACT_DIR}")
    print(f"Updated {yaml_path}")


def compute_stats() -> dict:
    splits = ["train", "valid", "test"]
    split_stats: dict[str, dict] = {}
    all_boxes_per_image: list[int] = []
    box_widths: list[float] = []
    box_heights: list[float] = []
    box_areas: list[float] = []
    box_aspects: list[float] = []
    resolutions: Counter[str] = Counter()
    total_images = 0
    total_annotations = 0
    empty_images = 0

    for split in splits:
        img_dir = EXTRACT_DIR / split / "images"
        lbl_dir = EXTRACT_DIR / split / "labels"
        img_files = sorted(
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        )

        split_boxes = 0
        split_empty = 0
        split_bpi: list[int] = []
        split_res: Counter[str] = Counter()

        for img_path in img_files:
            with Image.open(img_path) as im:
                w, h = im.size
            key = f"{w}x{h}"
            resolutions[key] += 1
            split_res[key] += 1

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            count = 0
            if lbl_path.exists():
                lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                for ln in lines:
                    parts = ln.split()
                    if len(parts) < 5:
                        continue
                    _, xc, yc, bw, bh = parts[:5]
                    bw_f, bh_f = float(bw), float(bh)
                    box_widths.append(round(bw_f, 4))
                    box_heights.append(round(bh_f, 4))
                    box_areas.append(round(bw_f * bh_f, 4))
                    if bh_f > 0:
                        box_aspects.append(round(bw_f / bh_f, 4))
                    count += 1
            if count == 0:
                split_empty += 1
                empty_images += 1
            split_boxes += count
            split_bpi.append(count)
            all_boxes_per_image.append(count)

        total_images += len(img_files)
        total_annotations += split_boxes
        split_stats[split] = {
            "images": len(img_files),
            "annotations": split_boxes,
            "empty_images": split_empty,
            "avg_boxes_per_image": round(split_boxes / len(img_files), 2) if img_files else 0.0,
            "min_boxes_per_image": min(split_bpi) if split_bpi else 0,
            "max_boxes_per_image": max(split_bpi) if split_bpi else 0,
            "resolutions": dict(split_res),
        }

    for split in splits:
        imgs = split_stats[split]["images"]
        pct = round((imgs / total_images) * 100) if total_images else 0
        split_stats[split]["percent"] = pct
        split_stats[split]["percent_exact"] = round((imgs / total_images) * 100, 2) if total_images else 0.0

    bpi_hist = dict(sorted(Counter(all_boxes_per_image).items()))

    stats = {
        "name": "People Dataset",
        "version": 1,
        "source_url": "https://universe.roboflow.com/capstone-ssbpj/people-fycjl/dataset/1",
        "workspace": "capstone-ssbpj",
        "project": "people-fycjl",
        "license": "CC BY 4.0",
        "total_images": total_images,
        "total_annotations": total_annotations,
        "empty_images": empty_images,
        "nc": 1,
        "names": ["Person"],
        "original_classes_note": "5 original classes -> 1 remapped (Person), 4 dropped",
        "preprocessing": [
            "Auto-Orient: Applied (with EXIF-orientation stripping)",
            "Modify Classes: 1 remapped, 4 dropped",
        ],
        "augmentations": ["No augmentations were applied"],
        "resolutions": dict(resolutions),
        "avg_boxes_per_image": round(total_annotations / total_images, 2) if total_images else 0.0,
        "min_boxes_per_image": min(all_boxes_per_image) if all_boxes_per_image else 0,
        "max_boxes_per_image": max(all_boxes_per_image) if all_boxes_per_image else 0,
        "boxes_per_image_hist": {str(k): int(v) for k, v in bpi_hist.items()},
        "boxes_per_image_all": all_boxes_per_image,
        "box_widths_norm": box_widths,
        "box_heights_norm": box_heights,
        "box_areas_norm": box_areas,
        "box_aspect_ratios": box_aspects,
        "splits": split_stats,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"Saved dataset analytics to {STATS_PATH}")
    print(
        f"Summary: total={total_images} images, {total_annotations} boxes | "
        f"train={split_stats['train']['images']} ({split_stats['train']['percent']}%), "
        f"valid={split_stats['valid']['images']} ({split_stats['valid']['percent']}%), "
        f"test={split_stats['test']['images']} ({split_stats['test']['percent']}%)"
    )
    return stats


if __name__ == "__main__":
    extract_dataset()
    compute_stats()
