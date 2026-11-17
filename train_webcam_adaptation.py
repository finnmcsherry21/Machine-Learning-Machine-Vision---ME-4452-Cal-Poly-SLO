"""Train a separate, webcam-adapted Baseline CNN candidate.

The original selected checkpoint and final-model selection are never replaced.
This run mixes a small balanced replay sample of Kaggle images with real webcam
development crops.  With only one capture session, its webcam validation is
explicitly *exploratory*; do not present it as a final result.

Example:
  C:\\Users\\Finnm\\anaconda3\\python.exe train_webcam_adaptation.py --allow-single-session
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

from asl_runtime import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE, file_sha256, load_selected_model


ROOT = Path(__file__).resolve().parent
DEVELOPMENT_ROOT = ROOT / "webcam_development_pictures"
MANIFEST = DEVELOPMENT_ROOT / "capture_manifest.csv"
KAGGLE_ROOT = ROOT / "asl_alphabet_train" / "asl_alphabet_train"
CHECKPOINT_ROOT = ROOT / "artifacts" / "checkpoints"
RESULTS_ROOT = ROOT / "artifacts" / "results"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-single-session", action="store_true", help="Required acknowledgement that this run has no independent webcam validation session.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--replay-per-class", type=int, default=16, help="Kaggle replay images per class in each fixed training set.")
    parser.add_argument("--run-name", default="webcam_adaptation_run_01")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_development_records() -> list[dict[str, str]]:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Capture manifest not found: {MANIFEST}")
    with MANIFEST.open(newline="", encoding="utf-8") as source:
        records = list(csv.DictReader(source))
    required = {"file", "label", "session", "dataset"}
    if not records or not required.issubset(records[0]):
        raise ValueError("Capture manifest is empty or has the wrong columns.")
    records = [record for record in records if record["dataset"] == "development"]
    for record in records:
        path = ROOT / record["file"]
        if record["label"] not in CLASS_NAMES or not path.is_file():
            raise ValueError(f"Invalid development capture record: {record}")
    counts = Counter(record["label"] for record in records)
    missing = [label for label in CLASS_NAMES if counts[label] < 5]
    if missing:
        raise ValueError(f"Need at least five development captures per class; insufficient: {missing}")
    return records


def chronological_per_class_split(records: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Reserve the latest 20% per label; this is only a same-session diagnostic."""
    train_records, validation_records = [], []
    for label in CLASS_NAMES:
        label_records = sorted((record for record in records if record["label"] == label), key=lambda record: record["captured_at"])
        validation_count = max(1, round(len(label_records) * 0.20))
        train_records.extend(label_records[:-validation_count])
        validation_records.extend(label_records[-validation_count:])
    return train_records, validation_records


class ImageRecords(Dataset):
    def __init__(self, records: list[tuple[Path, str]], transform) -> None:
        self.records = records
        self.transform = transform
        self.indices = {label: index for index, label in enumerate(CLASS_NAMES)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.records[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), self.indices[label]


def transforms_for_training():
    # No horizontal flip: it can alter handedness and some ASL classes.
    train = transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 12, IMAGE_SIZE + 12)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    validation = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train, validation


def kaggle_replay(records_per_class: int, seed: int) -> list[tuple[Path, str]]:
    rng = random.Random(seed)
    replay = []
    for label in CLASS_NAMES:
        paths = sorted(path for path in (KAGGLE_ROOT / label).iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        if len(paths) < records_per_class:
            raise ValueError(f"Not enough Kaggle images for {label}")
        replay.extend((path, label) for path in rng.sample(paths, records_per_class))
    return replay


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total, correct = 0, 0
    actual, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=device.type == "cuda"))
            predictions = logits.argmax(dim=1).cpu()
            labels = labels.cpu()
            total += len(labels)
            correct += (predictions == labels).sum().item()
            actual.extend(labels.tolist())
            predicted.extend(predictions.tolist())
    f1_values = []
    for class_index in range(len(CLASS_NAMES)):
        true_positive = sum(a == class_index and p == class_index for a, p in zip(actual, predicted))
        false_positive = sum(a != class_index and p == class_index for a, p in zip(actual, predicted))
        false_negative = sum(a == class_index and p != class_index for a, p in zip(actual, predicted))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return correct / total, sum(f1_values) / len(f1_values)


def save_checkpoint(path: Path, model: nn.Module, optimizer, epoch: int, best_accuracy: float, history: list[dict[str, float]], source_hash: str) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_validation_accuracy": best_accuracy,
        "history": history,
        "source_checkpoint_sha256": source_hash,
        "validation_status": "EXPLORATORY_SAME_CAPTURE_SESSION",
        "model_metadata": {
            "architecture": model.__class__.__name__, "class_names": list(CLASS_NAMES),
            "image_size": IMAGE_SIZE, "imagenet_mean": list(IMAGENET_MEAN), "imagenet_std": list(IMAGENET_STD),
        },
    }, temporary)
    os.replace(temporary, path)


def main() -> None:
    args = arguments()
    if not args.allow_single_session:
        raise SystemExit("Pass --allow-single-session to acknowledge this run is preliminary, not final validation.")
    if args.epochs < 1 or args.batch_size < 1 or args.replay_per_class < 1:
        raise ValueError("Epochs, batch size, and replay-per-class must be positive.")
    random.seed(4452); np.random.seed(4452); torch.manual_seed(4452)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_development_records()
    sessions = sorted({record["session"] for record in records})
    print(f"Development captures: {len(records)} across {len(sessions)} session(s): {sessions}")
    print("WARNING: validation below is a chronological split of one session and is exploratory only.")
    webcam_train, webcam_validation = chronological_per_class_split(records)
    train_transform, validation_transform = transforms_for_training()
    webcam_train_pairs = [(ROOT / record["file"], record["label"]) for record in webcam_train]
    webcam_validation_pairs = [(ROOT / record["file"], record["label"]) for record in webcam_validation]
    replay_pairs = kaggle_replay(args.replay_per_class, 4452)
    training_dataset = ConcatDataset([ImageRecords(webcam_train_pairs, train_transform), ImageRecords(replay_pairs, train_transform)])
    validation_dataset = ImageRecords(webcam_validation_pairs, validation_transform)
    train_loader = DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    loaded = load_selected_model(ROOT, device)
    if loaded.name != "Baseline CNN":
        raise ValueError(f"This adaptation script currently supports the Baseline CNN; selected model is {loaded.name}.")
    model = loaded.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    run_dir = CHECKPOINT_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last_checkpoint.pt", run_dir / "best_model.pt"
    history: list[dict[str, float]] = []
    best_accuracy, start_epoch = -1.0, 1
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"Cannot resume; missing {last_path}")
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint["history"]
        # Older interrupted checkpoints may contain the previous epoch's
        # value; history is the source of truth when resuming.
        best_accuracy = max(
            checkpoint["best_validation_accuracy"],
            max(entry["exploratory_validation_accuracy"] for entry in history),
        )
        start_epoch = checkpoint["epoch"] + 1
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(f"{run_dir} already has checkpoints. Use --resume or choose --run-name.")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train(); total_loss = 0.0; total = 0; correct = 0; started = time.perf_counter()
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=device.type == "cuda"), labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(images); loss = loss_function(logits, labels)
            loss.backward(); optimizer.step()
            total_loss += loss.item() * len(labels); total += len(labels); correct += (logits.argmax(dim=1) == labels).sum().item()
        accuracy, macro_f1 = evaluate(model, validation_loader, device)
        entry = {"epoch": epoch, "train_loss": total_loss / total, "train_accuracy": correct / total, "exploratory_validation_accuracy": accuracy, "exploratory_validation_macro_f1": macro_f1, "minutes": (time.perf_counter() - started) / 60}
        history.append(entry)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            save_checkpoint(best_path, model, optimizer, epoch, best_accuracy, history, loaded.checkpoint_sha256)
        save_checkpoint(last_path, model, optimizer, epoch, best_accuracy, history, loaded.checkpoint_sha256)
        print(f"Epoch {epoch}/{args.epochs}: train {entry['train_accuracy']:.2%}, exploratory webcam validation {accuracy:.2%}, macro F1 {macro_f1:.3f}, {entry['minutes']:.1f} min")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_ROOT / f"{args.run_name}_exploratory_metrics.json"
    result_path.write_text(json.dumps({"warning": "Single-session, chronologically split webcam development metric. Not a final test.", "device": str(device), "sessions": sessions, "webcam_train_images": len(webcam_train), "webcam_exploratory_validation_images": len(webcam_validation), "kaggle_replay_images": len(replay_pairs), "best_exploratory_validation_accuracy": best_accuracy, "history": history}, indent=2), encoding="utf-8")
    print(f"Candidate checkpoint: {best_path}")
    print(f"Exploratory metrics: {result_path}")


if __name__ == "__main__":
    main()
