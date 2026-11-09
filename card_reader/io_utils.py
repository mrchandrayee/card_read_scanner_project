import csv
import json
from pathlib import Path
import cv2

def create_video_writer(path, fps, width, height):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {path}")
    return writer

def save_records(output_dir, records):
    output_dir = Path(output_dir)
    with (output_dir / "cards.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with (output_dir / "cards.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "card_index", "bbox", "ocr_text"])
        for r in records:
            writer.writerow([r["frame"], r["card_index"], r["bbox"], r["text"]])
