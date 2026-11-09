import cv2
import numpy as np

def order_points(points):
    pts = np.asarray(points, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    return np.array([
        pts[np.argmin(s)], pts[np.argmin(diff)],
        pts[np.argmax(s)], pts[np.argmax(diff)]
    ], dtype="float32")

def rectify_card(image, contour):
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    if len(approx) == 4:
        pts = order_points(approx.reshape(4, 2))
    else:
        rect = cv2.minAreaRect(contour)
        pts = order_points(cv2.boxPoints(rect))
    tl, tr, br, bl = pts
    width = int(max(np.linalg.norm(br-bl), np.linalg.norm(tr-tl)))
    height = int(max(np.linalg.norm(tr-br), np.linalg.norm(tl-bl)))
    if width < 2 or height < 2:
        return None
    dst = np.array([[0,0], [width-1,0], [width-1,height-1], [0,height-1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(image, matrix, (width, height))

def detect_card_regions(image, min_area=12000, max_cards=30):
    """Find card-like quadrilateral/rotated-rectangle regions using contours."""
    h, w = image.shape[:2]
    scale = min(1.0, 1400.0 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image.copy()
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 140)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    area_threshold = min_area * scale * scale
    for c in contours:
        area = cv2.contourArea(c)
        if area < area_threshold:
            continue
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        if min(rw, rh) < 1:
            continue
        ratio = max(rw, rh) / min(rw, rh)
        if 1.25 <= ratio <= 2.15:
            # Restore contour coordinates to original image coordinates.
            original = (c.astype("float32") / scale).astype("int32")
            found.append((area, original))
    found.sort(key=lambda x: x[0], reverse=True)
    selected = []
    for area, contour in found:
        x, y, bw, bh = cv2.boundingRect(contour)
        box = (x, y, x+bw, y+bh)
        if any(abs(box[0]-b[0]) < 12 and abs(box[1]-b[1]) < 12 and
               abs(box[2]-b[2]) < 12 and abs(box[3]-b[3]) < 12 for b in selected):
            continue
        selected.append(box)
        if len(selected) >= max_cards:
            break
    selected.sort(key=lambda b: (b[1], b[0]))
    cards = []
    for x1, y1, x2, y2 in selected:
        pad = 5
        crop = image[max(0,y1-pad):min(h,y2+pad), max(0,x1-pad):min(w,x2+pad)]
        # Re-detect contour inside crop and rectify if possible.
        if crop.size:
            ch, cw = crop.shape[:2]
            cards.append((x1, y1, x2, y2, crop))
    return cards
