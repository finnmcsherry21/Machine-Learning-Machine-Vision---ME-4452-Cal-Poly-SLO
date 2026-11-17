"""Capture correctly framed, labelled ASL development or final-test images.

Examples (run once per label and recording session):
    C:\\Users\\Finnm\\anaconda3\\python.exe capture_asl_images.py --label A --session dev_2026_11_17 --count 25
    C:\\Users\\Finnm\\anaconda3\\python.exe capture_asl_images.py --label A --session final_2026_11_20 --count 10 --final

Press S to save a frame after changing pose/lighting slightly; Q quits. The
saved image is the exact square ROI seen by the demo, not a distorted 16:9
camera frame. Development and final-test images are intentionally separated.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2

from asl_runtime import CLASS_NAMES, center_square_region


ROOT = Path(__file__).resolve().parent


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, choices=CLASS_NAMES)
    parser.add_argument("--session", required=True, help="Recording session identifier, e.g. dev_2026_11_17_room_a.")
    parser.add_argument("--count", type=int, default=25, help="Stop after this many saved images (default: 25).")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--roi-fraction", type=float, default=0.65)
    parser.add_argument("--mirror", action="store_true", help="Mirror display and saved ROI together.")
    parser.add_argument("--final", action="store_true", help="Write to final_webcam_test; otherwise write to webcam_development_pictures.")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.count < 1 or not 0 < args.roi_fraction <= 1:
        raise ValueError("--count must be positive and --roi-fraction must be in (0, 1].")
    dataset_root = ROOT / ("final_webcam_test" if args.final else "webcam_development_pictures")
    output_dir = dataset_root / args.session / args.label
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_root / "capture_manifest.csv"
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera {args.camera}; try --camera 1.")

    saved = 0
    try:
        while saved < args.count:
            okay, frame = camera.read()
            if not okay:
                raise RuntimeError("Camera frame could not be read.")
            if args.mirror:
                frame = cv2.flip(frame, 1)
            roi, (x0, y0, x1, y1) = center_square_region(frame, args.roi_fraction)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 0, 0), 3)
            cv2.putText(frame, f"{args.label}: {saved}/{args.count} | S save | Q quit", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("ASL labelled capture", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                image_path = output_dir / f"{args.label}_{timestamp}.jpg"
                if not cv2.imwrite(str(image_path), roi):
                    raise RuntimeError(f"Could not save {image_path}")
                new_file = not manifest_path.exists()
                with manifest_path.open("a", newline="", encoding="utf-8") as manifest:
                    writer = csv.DictWriter(manifest, fieldnames=["file", "label", "session", "dataset", "roi_fraction", "mirrored", "captured_at"])
                    if new_file:
                        writer.writeheader()
                    writer.writerow({"file": str(image_path.relative_to(ROOT)), "label": args.label, "session": args.session, "dataset": "final" if args.final else "development", "roi_fraction": args.roi_fraction, "mirrored": args.mirror, "captured_at": timestamp})
                saved += 1
                print(f"Saved {image_path.name} ({saved}/{args.count})")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"Captured {saved} {args.label} image(s) in {output_dir}")


if __name__ == "__main__":
    main()
