import cv2
from .detector import detect_card_regions
from .ocr import read_text, read_word_boxes

class CardReadPipeline:
    def __init__(self, min_area=12000, max_cards=30, lang="eng"):
        self.min_area = min_area
        self.max_cards = max_cards
        self.lang = lang

    def process(self, frame, frame_no=0):
        annotated = frame.copy()
        cards = detect_card_regions(frame, self.min_area, self.max_cards)
        records = []
        for idx, (x1, y1, x2, y2, crop) in enumerate(cards, start=1):
            text = read_text(crop, self.lang)
            words = read_word_boxes(crop, self.lang)
            cv2.rectangle(annotated, (x1,y1), (x2,y2), (255, 150, 0), 2)
            label = f"CARD {idx}"
            cv2.putText(annotated, label, (x1, max(20,y1-7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (255,150,0), 2, cv2.LINE_AA)
            records.append({
                "frame": frame_no, "card_index": idx,
                "bbox": [x1,y1,x2,y2], "text": text, "words": words
            })
        if not cards:
            # Useful fallback for a close-up card that fills most of the frame.
            text = read_text(frame, self.lang)
            if text:
                records.append({"frame": frame_no, "card_index": 1,
                                "bbox": [0,0,frame.shape[1],frame.shape[0]],
                                "text": text, "words": read_word_boxes(frame, self.lang)})
        return annotated, records
