from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class AlertCircle:
    circle_id: int
    center_x: float
    center_y: float
    radius: float
    detection_confidence: float
    source: str


def red_alert_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red_1 = cv2.inRange(hsv, (0, 45, 65), (13, 255, 255))
    red_2 = cv2.inRange(hsv, (164, 45, 65), (180, 255, 255))
    mask = cv2.bitwise_or(red_1, red_2)
    mask = cv2.medianBlur(mask, 3)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def detect_alert_circles(
    image: np.ndarray,
    debug_dir: str | Path | None = None,
) -> list[AlertCircle]:
    height, width = image.shape[:2]
    min_dim = min(width, height)
    min_radius = max(28, int(min_dim * 0.055))
    max_radius = max(min_radius + 8, int(min_dim * 0.23))
    mask = red_alert_mask(image)
    _clear_frame_regions(image, mask)
    candidates: list[tuple[float, float, float, float, str]] = []
    candidates.extend(_hough_candidates(mask, min_radius, max_radius))
    candidates.extend(_contour_candidates(mask, min_radius, max_radius))

    scored: list[tuple[float, float, float, float, str]] = []
    for cx, cy, radius, base_score, source in candidates:
        metrics = _circle_metrics(mask, cx, cy, radius)
        if metrics["ring_coverage"] < 0.22 or metrics["fill_coverage"] > 0.72:
            continue
        score = _circle_score(base_score, metrics)
        if score >= 0.50:
            scored.append((cx, cy, radius, score, source))

    deduped = _suppress_nested_circles(_dedupe_circles(scored))
    circles = [
        AlertCircle(
            circle_id=idx + 1,
            center_x=round(cx, 2),
            center_y=round(cy, 2),
            radius=round(radius, 2),
            detection_confidence=round(score, 3),
            source=source,
        )
        for idx, (cx, cy, radius, score, source) in enumerate(
            sorted(deduped, key=lambda item: (item[1], item[0]))
        )
    ]
    _save_debug(image, mask, circles, debug_dir)
    return circles


def _hough_candidates(mask: np.ndarray, min_radius: int, max_radius: int) -> list[tuple[float, float, float, float, str]]:
    blurred = cv2.GaussianBlur(mask, (9, 9), 1.8)
    min_dist = max(24, int(min_radius * 0.85))
    detected = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.15,
        minDist=min_dist,
        param1=70,
        param2=16,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if detected is None:
        return []
    return [(float(x), float(y), float(r), 0.62, "hough") for x, y, r in detected[0]]


def _contour_candidates(mask: np.ndarray, min_radius: int, max_radius: int) -> list[tuple[float, float, float, float, str]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output: list[tuple[float, float, float, float, str]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < (min_radius * min_radius * 0.18):
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius < min_radius or radius > max_radius:
            continue
        if circularity < 0.12:
            continue
        output.append((float(cx), float(cy), float(radius), min(0.58, 0.28 + circularity), "contour"))
    return output


def _circle_metrics(mask: np.ndarray, cx: float, cy: float, radius: float) -> dict[str, float]:
    height, width = mask.shape[:2]
    if not (0 <= cx < width and 0 <= cy < height):
        return {"ring_coverage": 0.0, "fill_coverage": 1.0}
    y_grid, x_grid = np.ogrid[:height, :width]
    dist = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)
    thickness = max(5.0, radius * 0.075)
    ring = (dist >= radius - thickness) & (dist <= radius + thickness)
    inner = dist <= max(radius - thickness, radius * 0.72)
    ring_coverage = float((mask[ring] > 0).mean()) if ring.any() else 0.0
    fill_coverage = float((mask[inner] > 0).mean()) if inner.any() else 0.0
    return {"ring_coverage": ring_coverage, "fill_coverage": fill_coverage}


def _circle_score(base_score: float, metrics: dict[str, float]) -> float:
    ring_coverage = metrics["ring_coverage"]
    fill_coverage = metrics["fill_coverage"]
    score = (
        base_score * 0.28
        + min(0.62, ring_coverage * 1.35)
        + min(0.10, fill_coverage * 0.20)
    )
    return min(1.0, score)


def _dedupe_circles(circles: list[tuple[float, float, float, float, str]]) -> list[tuple[float, float, float, float, str]]:
    kept: list[tuple[float, float, float, float, str]] = []
    for candidate in sorted(circles, key=lambda item: item[3], reverse=True):
        cx, cy, radius, score, source = candidate
        duplicate_index: int | None = None
        for idx, (kx, ky, kr, kscore, _) in enumerate(kept):
            center_distance = float(np.hypot(cx - kx, cy - ky))
            radius_delta = abs(radius - kr)
            if center_distance <= min(radius, kr) * 0.38 and radius_delta <= max(radius, kr) * 0.28:
                duplicate_index = idx
                if score > kscore:
                    kept[idx] = candidate
                break
        if duplicate_index is None:
            kept.append(candidate)
    return kept


def _suppress_nested_circles(
    circles: list[tuple[float, float, float, float, str]]
) -> list[tuple[float, float, float, float, str]]:
    output: list[tuple[float, float, float, float, str]] = []
    for idx, circle in enumerate(circles):
        cx, cy, radius, score, source = circle
        nested = False
        for other_idx, other in enumerate(circles):
            if idx == other_idx:
                continue
            ox, oy, other_radius, other_score, _ = other
            if radius >= other_radius * 0.78:
                continue
            center_distance = float(np.hypot(cx - ox, cy - oy))
            if center_distance <= min(radius, other_radius) * 0.45 and other_score >= score - 0.08:
                nested = True
                break
        if not nested:
            output.append(circle)
    return output


def _clear_frame_regions(image: np.ndarray, mask: np.ndarray) -> None:
    height, width = image.shape[:2]
    if height < 220 or width < 320:
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    top_limit = max(12, int(height * 0.25))
    top = gray[:top_limit, :]
    row_dark_fraction = (top < 70).mean(axis=1)
    dark_rows = np.where(row_dark_fraction > 0.45)[0]
    if dark_rows.size and dark_rows.size >= max(10, int(height * 0.045)):
        header_end = min(height, int(dark_rows[-1]) + 10)
        mask[:header_end, :] = 0

    bottom_start = int(height * 0.62)
    bottom = image[bottom_start:, :]
    hsv = cv2.cvtColor(bottom, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 215), (180, 55, 255))
    row_white_fraction = (white > 0).mean(axis=1)
    end = len(row_white_fraction) - 1
    while end >= 0 and row_white_fraction[end] < 0.60:
        end -= 1
    if end < 0:
        return
    start = end
    while start > 0 and row_white_fraction[start] >= 0.52:
        start -= 1
    strip_height = end - start + 1
    if strip_height >= max(20, int(height * 0.045)) and strip_height <= int(height * 0.24):
        footer_start = bottom_start + start
        mask[footer_start:, :] = 0


def _save_debug(image: np.ndarray, mask: np.ndarray, circles: list[AlertCircle], debug_dir: str | Path | None) -> None:
    if not debug_dir:
        return
    try:
        target = Path(debug_dir)
        target.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target / "original.jpg"), image)
        cv2.imwrite(str(target / "red_mask.jpg"), mask)
        overlay = image.copy()
        for circle in circles:
            center = (int(round(circle.center_x)), int(round(circle.center_y)))
            radius = int(round(circle.radius))
            cv2.circle(overlay, center, radius, (0, 0, 255), 3)
            cv2.putText(
                overlay,
                str(circle.circle_id),
                center,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(target / "detected_circles.jpg"), overlay)
    except Exception:
        pass
