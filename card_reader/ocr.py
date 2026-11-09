import re
import cv2
import pytesseract
from pytesseract import Output

SENSITIVE_LABELS = re.compile(
    r"\b(pin|cvv|cvc|otp|password|passcode|security\s*code|redeem(?:ption)?\s*code|"
    r"activation\s*code|secret\s*code)\b", re.I
)
LONG_SECRET = re.compile(r"(?<!\w)(?:\d[\s-]?){10,}(?!\w)")

def preprocess_for_ocr(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if max(h, w) < 1000:
        scale = 2.0
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 11)

def mask_sensitive_text(text):
    """Redact values on lines containing secret-code labels; also mask long digit runs."""
    safe_lines = []
    for line in text.splitlines():
        if SENSITIVE_LABELS.search(line):
            label = SENSITIVE_LABELS.search(line).group(0)
            safe_lines.append(SENSITIVE_LABELS.sub(label.upper() + " [REDACTED]", line))
        else:
            safe_lines.append(LONG_SECRET.sub("[REDACTED]", line))
    return "\n".join(safe_lines)

def read_text(image, lang="eng"):
    processed = preprocess_for_ocr(image)
    config = "--oem 3 --psm 6"
    raw = pytesseract.image_to_string(processed, lang=lang, config=config)
    return mask_sensitive_text(raw).strip()

def read_word_boxes(image, lang="eng"):
    processed = preprocess_for_ocr(image)
    data = pytesseract.image_to_data(processed, lang=lang, config="--oem 3 --psm 6",
                                     output_type=Output.DICT)
    words = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        if not word:
            continue
        try:
            confidence = float(data["conf"][i])
        except (ValueError, TypeError):
            confidence = -1
        if confidence < 0:
            continue
        words.append({
            "text": mask_sensitive_text(word),
            "confidence": round(confidence / 100.0, 3),
            "box": [int(data["left"][i]), int(data["top"][i]),
                    int(data["width"][i]), int(data["height"][i])]
        })
    return words
