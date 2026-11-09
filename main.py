import argparse
from pathlib import Path
import cv2
from card_reader.pipeline import CardReadPipeline
from card_reader.io_utils import save_records, create_video_writer

def main():
    ap = argparse.ArgumentParser(description="Card Read: detect card-like regions and OCR visible text.")
    ap.add_argument("--source", required=True, help="Image/video path or webcam index (0)")
    ap.add_argument("--output", default="runs/card_read")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--min-area", type=int, default=12000)
    ap.add_argument("--max-cards", type=int, default=30)
    ap.add_argument("--lang", default="eng", help="Installed Tesseract language, e.g. eng")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    pipeline = CardReadPipeline(min_area=args.min_area, max_cards=args.max_cards, lang=args.lang)

    image_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if isinstance(source, str) and Path(source).suffix.lower() in image_ext:
        frame = cv2.imread(source)
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {source}")
        annotated, records = pipeline.process(frame, frame_no=0)
        cv2.imwrite(str(out / "annotated.jpg"), annotated)
        save_records(out, records)
        if args.show:
            cv2.imshow("Card Read", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        print(f"Scanned {len(records)} card region(s). Results: {out}")
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 1 or fps > 120:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = create_video_writer(out / "annotated.mp4", fps, width, height)
    all_records, frame_no = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, records = pipeline.process(frame, frame_no=frame_no)
            writer.write(annotated)
            all_records.extend(records)
            if args.show:
                cv2.imshow("Card Read", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_no += 1
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()
    save_records(out, all_records)
    print(f"Processed {frame_no} frame(s); {len(all_records)} card observations saved to {out}")

if __name__ == "__main__":
    main()
