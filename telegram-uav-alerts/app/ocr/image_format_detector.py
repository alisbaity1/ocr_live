from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.ocr.circle_detector import AlertCircle, detect_alert_circles
from app.ocr.image_detector import ImageRegion, crop_bottom_white_strip


@dataclass(frozen=True)
class ImageFormatResult:
    mode: str
    confidence: float
    footer: ImageRegion | None
    circles: list[AlertCircle]
    notes: str


def detect_image_format(image, debug_dir: str | Path | None = None) -> ImageFormatResult:
    circles = detect_alert_circles(image, debug_dir=debug_dir)
    valid_circles = [circle for circle in circles if circle.detection_confidence >= 0.42]
    has_alert_frame = _has_alert_frame(image)
    if len(valid_circles) >= 2 or (valid_circles and has_alert_frame):
        confidence = min(1.0, sum(circle.detection_confidence for circle in valid_circles) / len(valid_circles))
        return ImageFormatResult(
            mode="map_circle",
            confidence=confidence,
            footer=None,
            circles=valid_circles,
            notes=(
                f"image_mode=map_circle; circle_count={len(valid_circles)}; "
                f"circle_confidence={confidence:.2f}; alert_frame={has_alert_frame}"
            ),
        )

    footer = crop_bottom_white_strip(image)
    if footer and _footer_has_text(footer.image):
        confidence = _footer_confidence(footer.image)
        return ImageFormatResult(
            mode="footer",
            confidence=confidence,
            footer=footer,
            circles=[],
            notes=f"image_mode=footer; footer_confidence={confidence:.2f}; {footer.notes}",
        )

    if valid_circles:
        confidence = min(1.0, sum(circle.detection_confidence for circle in valid_circles) / len(valid_circles))
        return ImageFormatResult(
            mode="map_circle",
            confidence=confidence,
            footer=None,
            circles=valid_circles,
            notes=(
                f"image_mode=map_circle; circle_count={len(valid_circles)}; "
                f"circle_confidence={confidence:.2f}; alert_frame={has_alert_frame}"
            ),
        )

    return ImageFormatResult(
        mode="unknown",
        confidence=0.0,
        footer=footer,
        circles=[],
        notes="image_mode=unknown",
    )


def _has_alert_frame(image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    if height < 220 or width < 320:
        return False

    top = image[: max(12, int(height * 0.22)), :]
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)

    dark_mask = gray < 70
    row_dark_fraction = dark_mask.mean(axis=1)
    dark_header_rows = int((row_dark_fraction > 0.45).sum())
    dark_header_fraction = dark_header_rows / max(1, top.shape[0])

    red1 = cv2.inRange(hsv, (0, 70, 80), (12, 255, 255))
    red2 = cv2.inRange(hsv, (170, 70, 80), (180, 255, 255))
    red_fraction = float(((red1 > 0) | (red2 > 0)).mean())

    # New Red Alert frames use a full-width dark title band, often with a red top rule/logo.
    if dark_header_fraction >= 0.22 and red_fraction >= 0.002:
        return True
    return dark_header_fraction >= 0.34


def _footer_has_text(image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    if height < 25 or width < 120:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = cv2.inRange(gray, 0, 185)
    dark_fraction = float((dark > 0).mean())
    if dark_fraction < 0.003:
        return False
    projection = (dark > 0).mean(axis=0)
    text_columns = int((projection > 0.015).sum())
    return text_columns >= max(12, int(width * 0.025))


def _footer_confidence(image: np.ndarray) -> float:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 215), (180, 45, 255))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = cv2.inRange(gray, 0, 185)
    white_fraction = float((white > 0).mean())
    dark_fraction = float((dark > 0).mean())
    return min(1.0, (white_fraction * 0.75) + min(0.25, dark_fraction * 4.0))
