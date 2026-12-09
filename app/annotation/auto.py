import cv2
import numpy as np
from app.common.types import Box
from app.measurement.diameter import foreground


class TraditionalAnnotator:
    def suggest(self, image):
        contour, _ = foreground(image)
        x, y, w, h = cv2.boundingRect(contour)
        boxes = [Box(0, x, y, x+w, y+h, source="traditional_suggestion")]
        # 深色局部只作为脏污候选；也可能是凹坑，需逐图审核，不能代替缺陷标签。
        interior = np.zeros(image.shape[:2], np.uint8)
        cv2.drawContours(interior, [contour], -1, 255, -1)
        interior = cv2.erode(interior, np.ones((11, 11), np.uint8))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        pixels = gray[interior > 0]
        if not len(pixels):
            return boxes
        threshold = max(0, float(np.median(pixels))-40)
        mask = ((gray < threshold) & (interior > 0)).astype(np.uint8)*255
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if 30 < cv2.contourArea(c) < cv2.contourArea(contour)*.15:
                cx, cy, cw, ch = cv2.boundingRect(c)
                boxes.append(Box(3, cx, cy, cx+cw, cy+ch, source="traditional_suggestion"))
        return boxes


def review_priority(boxes):
    confidences = [b.confidence for b in boxes if b.confidence is not None]
    return 1-min(confidences) if confidences else 1.0
