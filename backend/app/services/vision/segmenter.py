"""OpenCV 局部轮廓提取，兼容亮底暗缺陷与暗底亮缺陷。"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


def segment_roi(
    image_rgb: np.ndarray, bbox: Tuple[int, int, int, int]
) -> Optional[List[List[int]]]:
    """
    在 bbox ROI 内提取缺陷轮廓多边形。

    :param image_rgb: 原图 RGB ndarray
    :param bbox: (x, y, w, h)
    :return: 多边形点序列或 None
    """
    x, y, w, h = bbox
    H, W = image_rgb.shape[:2]
    # 适度外扩上下文，帮助阈值在缺陷边缘处收敛
    pad = max(4, int(0.08 * max(w, h)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    roi = image_rgb[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    # CLAHE 局部对比度增强，让浅淡缺陷边界更清晰
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # Otsu 自动阈值 + 形态学闭运算填补孔洞
    otsu_thr, _ = cv2.threshold(
        enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _pick(inverse: bool):
        binary = (
            enhanced < otsu_thr if inverse else enhanced > otsu_thr
        ).astype(np.uint8) * 255
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, kernel, iterations=2
        )
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 8:
            return None
        epsilon = 0.01 * cv2.arcLength(cnt, closed=True)
        approx = cv2.approxPolyDP(cnt, epsilon, closed=True)
        if len(approx) < 3:
            return None
        polygon = [
            [int(p[0][0]) + x0, int(p[0][1]) + y0] for p in approx
        ]
        # 极性打分：轮廓内部与外围邻域的灰度差（绝对值越大越可信）
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        inner_mean = float(gray[mask > 0].mean())
        ring = gray[mask == 0]
        outer_mean = float(ring.mean()) if ring.size else inner_mean
        return polygon, abs(inner_mean - outer_mean)

    # 两个极性择优：兼容暗底亮缺陷与亮底暗缺陷
    best: Optional[List[List[int]]] = None
    best_score = -1.0
    for inverse in (True, False):
        picked = _pick(inverse)
        if picked is not None and picked[1] > best_score:
            best, best_score = picked[0], picked[1]
    return best
