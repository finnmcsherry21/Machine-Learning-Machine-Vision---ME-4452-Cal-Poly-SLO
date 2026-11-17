"""Run ASL recognition with diagnostic output and safe text acceptance.

Example:
    C:\\Users\\Finnm\\anaconda3\\python.exe run_asl_camera.py --diagnostic

The blue square is the exact region passed to the model. Press Q to quit,
C to clear text, and R to manually re-arm. A sign is accepted after a stable
hold, then the app requires a confident ``nothing`` prediction before another
sign can be accepted.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from asl_runtime import (
    RecognitionController,
    center_square_region,
    load_model_checkpoint,
    load_selected_model,
    predict,
    preprocess_bgr,
)


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "artifacts" / "results"
WINDOW_NAME = "ASL Real-Time Sign Recognition"
INPUT_WINDOW_NAME = "ASL Model Input (160x160 RGB)"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0).")
    parser.add_argument("--mirror", action="store_true", help="Mirror both the display and model input.")
    parser.add_argument("--roi-fraction", type=float, default=0.65, help="Centred-square ROI size as a fraction of min(frame width, height).")
    parser.add_argument("--min-confidence", type=float, default=0.80, help="Minimum confidence for a prediction to affect timers.")
    parser.add_argument("--hold-seconds", type=float, default=0.50, help="Stable sign duration required for acceptance.")
    parser.add_argument("--nothing-reset-seconds", type=float, default=0.30, help="Confident nothing duration required to re-arm.")
    parser.add_argument("--diagnostic", action="store_true", help="Show model input and top-three scores in a second window.")
    parser.add_argument("--keep-text", action="store_true", help="Continue from the saved text instead of clearing it at startup.")
    parser.add_argument("--model", choices=("selected", "webcam-adaptation"), default="selected", help="Use the original selected model or a separately trained preliminary webcam-adaptation candidate.")
    return parser.parse_args()


def _draw_lines(frame: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
    """Draw legible lines without claiming accepted text is the raw prediction."""
    for line_number, (text, color) in enumerate(lines):
        cv2.putText(
            frame, text, (20, 35 + line_number * 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.62, color, 2, cv2.LINE_AA,
        )


def main() -> None:
    args = parse_arguments()
    if not 0 < args.roi_fraction <= 1:
        raise ValueError("--roi-fraction must be in (0, 1].")

    if args.model == "selected":
        loaded = load_selected_model(PROJECT_ROOT)
    else:
        loaded = load_model_checkpoint(
            "Baseline CNN",
            PROJECT_ROOT / "artifacts" / "checkpoints" / "webcam_adaptation_run_01" / "best_model.pt",
        )
    text_path = RESULTS_DIR / "recognized_asl_text.txt"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    controller = RecognitionController(
        hold_seconds=args.hold_seconds,
        nothing_reset_seconds=args.nothing_reset_seconds,
        minimum_confidence=args.min_confidence,
    )
    if args.keep_text and text_path.exists():
        controller.text = text_path.read_text(encoding="utf-8")
    else:
        text_path.write_text("", encoding="utf-8")

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera {args.camera}; try --camera 1.")

    print(f"Loaded {loaded.name} on {loaded.device}: {loaded.checkpoint_path.name}")
    print(f"Checkpoint SHA-256: {loaded.checkpoint_sha256}")
    print("Controls: Q quit | C clear text | R manually re-arm")

    raw_label = "waiting"
    raw_confidence = 0.0
    top_scores: list[tuple[str, float]] = []
    latency_ms = 0.0
    last_event = "Ready"

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Camera frame could not be read.")
            if args.mirror:
                frame = cv2.flip(frame, 1)

            region, (x0, y0, x1, y1) = center_square_region(frame, args.roi_fraction)
            raw_label, raw_confidence, top_scores, latency_ms = predict(loaded, preprocess_bgr(region))
            event = controller.observe(raw_label, raw_confidence, time.perf_counter())
            if event.accepted_label is not None:
                text_path.write_text(controller.text, encoding="utf-8")
                last_event = f"Accepted {event.accepted_label!r}; now waiting for confident nothing"

            state_color = (0, 200, 0) if controller.armed else (0, 165, 255)
            cv2.rectangle(frame, (x0, y0), (x1, y1), state_color, 3)
            candidate_text = event.candidate if event.candidate is not None else "-"
            top_text = " | ".join(f"{label}: {score:.1%}" for label, score in top_scores)
            timer_text = (
                f"Hold: {event.held_seconds:.2f}/{args.hold_seconds:.2f}s"
                if controller.armed
                else f"Nothing reset: {event.reset_seconds:.2f}/{args.nothing_reset_seconds:.2f}s"
            )
            _draw_lines(frame, [
                (f"Raw model prediction: {raw_label} ({raw_confidence:.1%})", (255, 0, 0)),
                (f"State: {event.state}; candidate: {candidate_text}", state_color),
                (timer_text, (255, 255, 255)),
                (f"Top 3: {top_text}", (220, 220, 220)),
                (f"Inference: {latency_ms:.1f} ms | Last event: {last_event}", (220, 220, 220)),
            ])
            shown_text = controller.text[-42:] if controller.text else "[empty]"
            cv2.putText(frame, f"Accepted text: {shown_text}", (20, frame.shape[0] - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Q quit | C clear text | R re-arm", (20, frame.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, frame)

            if args.diagnostic:
                # Display-only resize: inference above used 160x160 RGB preprocessing.
                input_preview = cv2.resize(region, (320, 320), interpolation=cv2.INTER_NEAREST)
                cv2.putText(input_preview, "Source ROI; model uses RGB 160x160", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(INPUT_WINDOW_NAME, input_preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                controller.clear_text()
                text_path.write_text("", encoding="utf-8")
                last_event = "Text cleared; recognition re-armed"
            if key in (ord("r"), ord("R")):
                controller.manual_rearm()
                last_event = "Recognition manually re-armed"
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print(f"Saved accepted text to {text_path}")


if __name__ == "__main__":
    main()
