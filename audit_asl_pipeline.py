"""Reproducibly audit the selected ASL checkpoint without training or tuning.

This script never writes a model or changes the supplied datasets. It writes
separate evidence under ``artifacts/audit``. In particular it compares the
same files through the PIL/offline and OpenCV/live preprocessing paths, and
reports the effect of the live application's centre-square ROI on the local
camera images.

Run:
    C:\\Users\\Finnm\\anaconda3\\python.exe audit_asl_pipeline.py
"""

from __future__ import annotations

import csv
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from asl_runtime import (
    CLASS_NAMES,
    center_square_region,
    load_model_checkpoint,
    load_selected_model,
    preprocess_bgr,
    preprocess_pil,
)


PROJECT_ROOT = Path(__file__).resolve().parent
AUDIT_DIR = PROJECT_ROOT / "artifacts" / "audit"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def labels_from_datasets() -> list[tuple[str, str, Path]]:
    records: list[tuple[str, str, Path]] = []
    kaggle_dir = PROJECT_ROOT / "asl_alphabet_test" / "asl_alphabet_test"
    for image_path in sorted(kaggle_dir.iterdir()):
        if image_path.suffix.lower() in IMAGE_EXTENSIONS:
            label = image_path.stem.rsplit("_test", 1)[0]
            records.append(("kaggle_sanity", label, image_path))

    webcam_dir = PROJECT_ROOT / "our_hands_testing_pictures"
    for label in CLASS_NAMES:
        for image_path in sorted((webcam_dir / label).iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append(("local_camera", label, image_path))
    return records


def classify(loaded, tensor: torch.Tensor) -> tuple[str, float, list[tuple[str, float]], torch.Tensor]:
    with torch.inference_mode():
        logits = loaded.model(tensor.unsqueeze(0).to(loaded.device))[0].cpu()
        probabilities = torch.softmax(logits, dim=0)
    scores, indices = probabilities.topk(3)
    top_three = [(CLASS_NAMES[index], score) for index, score in zip(indices.tolist(), scores.tolist())]
    return top_three[0][0], top_three[0][1], top_three, logits


def summary_rows(dataset: str, mode: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    relevant = [row for row in rows if row["dataset"] == dataset and row["mode"] == mode]
    actual = [str(row["actual_label"]) for row in relevant]
    predicted = [str(row["predicted_label"]) for row in relevant]
    correct = sum(a == p for a, p in zip(actual, predicted))
    f1_scores = []
    for label in CLASS_NAMES:
        true_positive = sum(a == label and p == label for a, p in zip(actual, predicted))
        false_positive = sum(a != label and p == label for a, p in zip(actual, predicted))
        false_negative = sum(a == label and p != label for a, p in zip(actual, predicted))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_scores.append(f1)
    distribution = Counter(predicted)
    return [{
        "dataset": dataset,
        "preprocessing_mode": mode,
        "sample_count": len(relevant),
        "accuracy": correct / len(relevant) if relevant else 0.0,
        "macro_f1": sum(f1_scores) / len(CLASS_NAMES),
        "predicted_M": distribution["M"],
        "predicted_N": distribution["N"],
        "predicted_O": distribution["O"],
        "predicted_M_N_O_fraction": (distribution["M"] + distribution["N"] + distribution["O"]) / len(relevant) if relevant else 0.0,
    }]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("selected", "webcam-adaptation"), default="selected")
    args = parser.parse_args()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if args.model == "selected":
        loaded = load_selected_model(PROJECT_ROOT, device=torch.device("cpu"))
        suffix = "selected"
    else:
        loaded = load_model_checkpoint(
            "Baseline CNN",
            PROJECT_ROOT / "artifacts" / "checkpoints" / "webcam_adaptation_run_01" / "best_model.pt",
            device=torch.device("cpu"),
        )
        suffix = "webcam_adaptation"
    records = labels_from_datasets()
    if len(records) != 174:
        raise ValueError(f"Expected 29 Kaggle plus 145 local images, found {len(records)}.")

    predictions: list[dict[str, object]] = []
    comparisons: list[dict[str, object]] = []
    for dataset, actual_label, image_path in records:
        with Image.open(image_path) as source:
            offline_tensor = preprocess_pil(source)
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"OpenCV could not decode {image_path}")
        live_tensor = preprocess_bgr(bgr)
        offline_label, offline_confidence, offline_top, offline_logits = classify(loaded, offline_tensor)
        live_label, live_confidence, live_top, live_logits = classify(loaded, live_tensor)
        comparisons.append({
            "dataset": dataset,
            "file": str(image_path.relative_to(PROJECT_ROOT)),
            "tensor_max_abs_difference": float((offline_tensor - live_tensor).abs().max()),
            "logit_max_abs_difference": float((offline_logits - live_logits).abs().max()),
            "offline_label": offline_label,
            "live_label": live_label,
            "labels_match": offline_label == live_label,
        })
        predictions.append({
            "dataset": dataset,
            "mode": "full_image_offline_equivalent",
            "file": str(image_path.relative_to(PROJECT_ROOT)),
            "actual_label": actual_label,
            "predicted_label": offline_label,
            "confidence": offline_confidence,
            "top_1": offline_top[0][0], "top_1_score": offline_top[0][1],
            "top_2": offline_top[1][0], "top_2_score": offline_top[1][1],
            "top_3": offline_top[2][0], "top_3_score": offline_top[2][1],
        })
        # This is an audit of the live ROI, not a model-selection result.
        if dataset == "local_camera":
            region, _ = center_square_region(bgr, 0.65)
            roi_label, roi_confidence, roi_top, _ = classify(loaded, preprocess_bgr(region))
            predictions.append({
                "dataset": dataset,
                "mode": "live_center_roi_65_percent",
                "file": str(image_path.relative_to(PROJECT_ROOT)),
                "actual_label": actual_label,
                "predicted_label": roi_label,
                "confidence": roi_confidence,
                "top_1": roi_top[0][0], "top_1_score": roi_top[0][1],
                "top_2": roi_top[1][0], "top_2_score": roi_top[1][1],
                "top_3": roi_top[2][0], "top_3_score": roi_top[2][1],
            })

    modes = {(str(row["dataset"]), str(row["mode"])) for row in predictions}
    summary = [item for dataset, mode in sorted(modes) for item in summary_rows(dataset, mode, predictions)]
    write_csv(AUDIT_DIR / f"prediction_details_{suffix}.csv", predictions)
    write_csv(AUDIT_DIR / f"preprocessing_comparison_{suffix}.csv", comparisons)
    write_csv(AUDIT_DIR / f"summary_{suffix}.csv", summary)
    mismatches = sum(not bool(row["labels_match"]) for row in comparisons)
    maximum_tensor_difference = max(float(row["tensor_max_abs_difference"]) for row in comparisons)
    maximum_logit_difference = max(float(row["logit_max_abs_difference"]) for row in comparisons)
    print(f"Audited checkpoint: {loaded.name} | {loaded.checkpoint_path}")
    print(f"Preprocessing comparison: {len(comparisons) - mismatches}/{len(comparisons)} matching labels; max tensor diff {maximum_tensor_difference:.8f}; max logit diff {maximum_logit_difference:.8f}")
    for row in summary:
        print(f"{row['dataset']} / {row['preprocessing_mode']}: {row['accuracy']:.2%} accuracy, {row['macro_f1']:.3f} macro F1, M/N/O={row['predicted_M_N_O_fraction']:.2%} ({row['sample_count']} images)")
    print(f"Evidence written to {AUDIT_DIR} with suffix {suffix}")


if __name__ == "__main__":
    main()
