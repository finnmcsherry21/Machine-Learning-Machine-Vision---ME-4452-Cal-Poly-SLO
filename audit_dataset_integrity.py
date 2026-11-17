"""Check ASL dataset structure, decodeability, exact duplicates, and split leakage.

Run once after replacing or adding training images.  It is read-only for data
and writes its report separately to ``artifacts/audit/dataset_integrity.json``.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from asl_runtime import CLASS_NAMES


ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "asl_alphabet_train" / "asl_alphabet_train"
SPLIT_FILE = ROOT / "artifacts" / "train_validation_split.csv"
REPORT_FILE = ROOT / "artifacts" / "audit" / "dataset_integrity.json"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    expected = set(CLASS_NAMES)
    found = {path.name for path in TRAIN_DIR.iterdir() if path.is_dir()}
    if found != expected:
        raise ValueError(f"Unexpected training labels. Missing={sorted(expected - found)} unexpected={sorted(found - expected)}")

    class_counts: dict[str, int] = {}
    unreadable: list[str] = []
    by_hash: defaultdict[str, list[str]] = defaultdict(list)
    total = 0
    for label in CLASS_NAMES:
        paths = sorted(path for path in (TRAIN_DIR / label).iterdir() if path.is_file() and path.suffix.lower() in EXTENSIONS)
        class_counts[label] = len(paths)
        for path in paths:
            total += 1
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as error:  # Record bad assets, then keep auditing.
                unreadable.append(f"{path.relative_to(ROOT)}: {error}")
            by_hash[digest(path)].append(str(path.relative_to(TRAIN_DIR)))
        print(f"Checked {label}: {len(paths)} images")

    with SPLIT_FILE.open(newline="", encoding="utf-8") as source:
        split = list(csv.DictReader(source))
    split_counts = Counter(row["split"] for row in split)
    malformed = [row for row in split if row.get("class_name") not in expected or row.get("split") not in {"training", "validation"}]
    split_keys = [(row["class_name"], row["image_name"]) for row in split]
    duplicate_split_rows = len(split_keys) - len(set(split_keys))
    disk_keys = {(label, path.name) for label in CLASS_NAMES for path in (TRAIN_DIR / label).iterdir() if path.is_file() and path.suffix.lower() in EXTENSIONS}
    split_key_set = set(split_keys)
    duplicate_groups = [paths for paths in by_hash.values() if len(paths) > 1]
    cross_class_duplicate_groups = [paths for paths in duplicate_groups if len({Path(path).parts[0] for path in paths}) > 1]
    report = {
        "training_image_total": total,
        "class_counts": class_counts,
        "unreadable_image_count": len(unreadable),
        "unreadable_images": unreadable,
        "exact_duplicate_group_count": len(duplicate_groups),
        "cross_class_exact_duplicate_group_count": len(cross_class_duplicate_groups),
        "example_duplicate_groups": duplicate_groups[:20],
        "split_row_count": len(split),
        "split_counts": dict(split_counts),
        "malformed_split_row_count": len(malformed),
        "duplicate_split_row_count": duplicate_split_rows,
        "split_missing_from_disk_count": len(split_key_set - disk_keys),
        "disk_missing_from_split_count": len(disk_keys - split_key_set),
        "warning": "This detects exact-byte duplicates only. The saved random image-level split cannot rule out near-duplicate or source/background leakage.",
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key not in {"class_counts", "unreadable_images", "example_duplicate_groups"}}, indent=2))
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
