"""Shared, testable runtime components for the ASL alphabet project.

This module is deliberately used by both the OpenCV application and the
offline audit so an image has one well-defined inference path:
RGB/PIL image or BGR/OpenCV image -> 160x160 RGB tensor -> ImageNet
normalization -> model logits.  Do not change one path without changing the
other.
"""

from __future__ import annotations

import csv
import hashlib
import string
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn


IMAGE_SIZE = 160
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_NAMES = tuple(string.ascii_uppercase) + ("del", "nothing", "space")
NOTHING_LABEL = "nothing"
DELETE_LABEL = "del"
SPACE_LABEL = "space"


class BaselineCNN(nn.Module):
    """Architecture used by ``baseline_cnn_run_01``."""

    def __init__(self, num_classes: int = len(CLASS_NAMES)) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(p=0.30), nn.Linear(128, num_classes)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.feature_extractor(images))


def create_mobilenet_model() -> nn.Module:
    """Re-create the MobileNetV3-Small architecture without downloading data."""
    from torchvision.models import mobilenet_v3_small

    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
    return model


@dataclass(frozen=True)
class LoadedModel:
    model: nn.Module
    name: str
    checkpoint_path: Path
    device: torch.device
    checkpoint_sha256: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected_model(project_root: Path) -> tuple[str, Path]:
    selection_file = project_root / "artifacts" / "results" / "final_model_selection.csv"
    if not selection_file.is_file():
        raise FileNotFoundError(f"Missing model selection file: {selection_file}")

    with selection_file.open(newline="", encoding="utf-8") as source:
        selection = next(csv.DictReader(source), None)
    if not selection:
        raise ValueError(f"Model selection file is empty: {selection_file}")

    model_name = selection.get("Selected model")
    recorded_path = Path(selection.get("Checkpoint path", ""))
    if model_name not in {"Baseline CNN", "MobileNetV3-Small"}:
        raise ValueError(f"Unsupported selected model: {model_name!r}")
    # If the project folder moved, look for the same run folder under this
    # project's checkpoints, so it follows whichever run the notebook selected.
    fallback = (
        project_root / "artifacts" / "checkpoints"
        / recorded_path.parent.name / recorded_path.name
    )

    checkpoint_path = recorded_path if recorded_path.is_file() else fallback
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Selected checkpoint is unavailable. Tried {recorded_path} and {fallback}."
        )
    return model_name, checkpoint_path


def load_model_checkpoint(
    model_name: str, checkpoint_path: Path, device: torch.device | None = None
) -> LoadedModel:
    """Load a named project checkpoint with strict architecture/head checks."""
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name not in {"Baseline CNN", "MobileNetV3-Small"}:
        raise ValueError(f"Unsupported model: {model_name!r}")
    model = BaselineCNN() if model_name == "Baseline CNN" else create_mobilenet_model()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint does not contain model_state_dict: {checkpoint_path}")

    metadata = checkpoint.get("model_metadata")
    if metadata is None:
        warnings.warn(
            "Legacy checkpoint has no class/preprocessing metadata. Its mapping is "
            "verified only against the notebook source, not the checkpoint itself.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        if tuple(metadata.get("class_names", ())) != CLASS_NAMES:
            raise ValueError("Checkpoint class mapping does not match the required ASL labels.")
        if metadata.get("image_size") != IMAGE_SIZE:
            raise ValueError("Checkpoint input size does not match runtime preprocessing.")
        if tuple(metadata.get("imagenet_mean", ())) != IMAGENET_MEAN or tuple(metadata.get("imagenet_std", ())) != IMAGENET_STD:
            raise ValueError("Checkpoint normalization does not match runtime preprocessing.")

    # strict=True intentionally raises for a stale/incompatible architecture.
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    output_layer = model.classifier[-1]
    if not isinstance(output_layer, nn.Linear) or output_layer.out_features != len(CLASS_NAMES):
        raise ValueError("Loaded classifier head does not have the required 29 outputs.")

    model.to(device).eval()
    return LoadedModel(model, model_name, checkpoint_path, device, file_sha256(checkpoint_path))


def load_selected_model(project_root: Path, device: torch.device | None = None) -> LoadedModel:
    """Load the notebook-selected checkpoint with strict architecture and head checks."""
    model_name, checkpoint_path = _selected_model(Path(project_root).resolve())
    return load_model_checkpoint(model_name, checkpoint_path, device)


def preprocess_pil(image: Image.Image) -> torch.Tensor:
    """Exact inference preprocessing for an RGB PIL image, returned as CxHxW."""
    rgb_image = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BILINEAR
    )
    pixels = np.asarray(rgb_image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return tensor.sub(mean).div(std)


def preprocess_bgr(region_bgr: np.ndarray) -> torch.Tensor:
    """Convert an OpenCV BGR region through the same PIL path as offline images."""
    if region_bgr is None or region_bgr.ndim != 3 or region_bgr.shape[2] != 3:
        raise ValueError("Expected a non-empty HxWx3 BGR image region.")
    rgb = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGB)
    return preprocess_pil(Image.fromarray(rgb))


def center_square_region(frame_bgr: np.ndarray, roi_fraction: float = 0.65) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return the same centred square ROI that the OpenCV demo displays."""
    if not 0 < roi_fraction <= 1:
        raise ValueError("roi_fraction must be in (0, 1].")
    height, width = frame_bgr.shape[:2]
    side = max(1, int(min(height, width) * roi_fraction))
    x0 = (width - side) // 2
    y0 = (height - side) // 2
    return frame_bgr[y0 : y0 + side, x0 : x0 + side], (x0, y0, x0 + side, y0 + side)


def predict(model: LoadedModel, image_tensor: torch.Tensor, top_k: int = 3) -> tuple[str, float, list[tuple[str, float]], float]:
    """Return raw label, confidence, ordered top scores, and model latency in ms."""
    input_batch = image_tensor.unsqueeze(0).to(model.device)
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model.model(input_batch)
        probabilities = torch.softmax(logits, dim=1)[0]
    latency_ms = (time.perf_counter() - started) * 1000
    scores, indices = probabilities.topk(min(top_k, len(CLASS_NAMES)))
    top_scores = [(CLASS_NAMES[index], score) for index, score in zip(indices.tolist(), scores.tolist())]
    return top_scores[0][0], top_scores[0][1], top_scores, latency_ms


@dataclass(frozen=True)
class RecognitionEvent:
    accepted_label: str | None
    text_changed: bool
    state: str
    candidate: str | None
    held_seconds: float
    reset_seconds: float


class RecognitionController:
    """Elapsed-time state machine for one acceptance per show-nothing cycle."""

    def __init__(self, hold_seconds: float = 0.5, nothing_reset_seconds: float = 0.3, minimum_confidence: float = 0.8) -> None:
        if hold_seconds <= 0 or nothing_reset_seconds <= 0 or not 0 < minimum_confidence <= 1:
            raise ValueError("Hold/reset seconds must be positive and confidence must be in (0, 1].")
        self.hold_seconds = hold_seconds
        self.nothing_reset_seconds = nothing_reset_seconds
        self.minimum_confidence = minimum_confidence
        self.text = ""
        self.armed = True
        self.candidate: str | None = None
        self.candidate_started: float | None = None
        self.nothing_started: float | None = None

    def clear_text(self) -> None:
        self.text = ""
        self.manual_rearm()

    def manual_rearm(self) -> None:
        self.armed = True
        self.candidate = None
        self.candidate_started = None
        self.nothing_started = None

    def _event(self, accepted: str | None, changed: bool, now: float) -> RecognitionEvent:
        held = 0.0 if self.candidate_started is None else now - self.candidate_started
        reset = 0.0 if self.nothing_started is None else now - self.nothing_started
        return RecognitionEvent(accepted, changed, "ARMED" if self.armed else "WAITING_FOR_NOTHING", self.candidate, held, reset)

    def observe(self, label: str, confidence: float, now: float) -> RecognitionEvent:
        """Consume one raw prediction at an externally supplied monotonic timestamp.

        Low confidence cancels all timers.  It is deliberately not treated as
        the ``nothing`` sign, so uncertainty cannot re-arm the system.
        """
        if label not in CLASS_NAMES:
            raise ValueError(f"Unknown class label: {label!r}")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between zero and one.")
        if confidence < self.minimum_confidence:
            self.candidate = None
            self.candidate_started = None
            self.nothing_started = None
            return self._event(None, False, now)

        if not self.armed:
            if label == NOTHING_LABEL:
                if self.nothing_started is None:
                    self.nothing_started = now
                if now - self.nothing_started >= self.nothing_reset_seconds:
                    self.manual_rearm()
            else:
                self.nothing_started = None
            return self._event(None, False, now)

        # A visible nothing sign never appends text and does not become a held candidate.
        if label == NOTHING_LABEL:
            self.candidate = None
            self.candidate_started = None
            return self._event(None, False, now)

        if label != self.candidate:
            self.candidate = label
            self.candidate_started = now
            return self._event(None, False, now)

        assert self.candidate_started is not None
        if now - self.candidate_started < self.hold_seconds:
            return self._event(None, False, now)

        accepted = label
        original_text = self.text
        if accepted == DELETE_LABEL:
            self.text = self.text[:-1]
        elif accepted == SPACE_LABEL:
            self.text += " "
        else:
            self.text += accepted
        self.armed = False
        self.candidate = None
        self.candidate_started = None
        self.nothing_started = None
        return self._event(accepted, self.text != original_text, now)
