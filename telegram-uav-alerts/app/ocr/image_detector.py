from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageRegion:
    name: str
    image: np.ndarray
    notes: str


def crop_bottom_white_strip(image: np.ndarray) -> ImageRegion | None:
    height, width = image.shape[:2]
    fixed_start = int(height * 0.90)
    fixed_bottom = image[fixed_start:height, :]
    hsv_fixed = cv2.cvtColor(fixed_bottom, cv2.COLOR_BGR2HSV)
    fixed_mask = cv2.inRange(hsv_fixed, (0, 0, 215), (180, 45, 255))
    if (fixed_mask > 0).mean() > 0.55:
        return ImageRegion(
            "bottom_strip",
            fixed_bottom,
            f"fixed bottom label strip y={fixed_start}:{height}",
        )

    min_y = int(height * 0.62)
    bottom = image[min_y:height, :]
    hsv = cv2.cvtColor(bottom, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 215), (180, 45, 255))
    row_fraction = (white_mask > 0).mean(axis=1)

    end = len(row_fraction) - 1
    while end >= 0 and row_fraction[end] < 0.65:
        end -= 1
    if end < 0:
        return None

    start = end
    while start > 0 and row_fraction[start] >= 0.58:
        start -= 1
    strip_height = end - start
    if strip_height < 35:
        return None

    start = max(min_y + start - 20, 0)
    end_y = min(min_y + end + 1, height)
    if end_y - start > int(height * 0.28):
        start = max(end_y - int(height * 0.22), 0)
    crop = image[start:end_y, :]
    return ImageRegion("bottom_strip", crop, f"bottom white label strip y={start}:{end_y}")


def split_bottom_strip_cells(region: ImageRegion) -> list[ImageRegion]:
    image = region.image
    height, width = image.shape[:2]
    if height < 35 or width < 160:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = cv2.inRange(gray, 0, 185)
    vertical = cv2.dilate(dark, np.ones((9, 1), np.uint8), iterations=1)
    vertical = cv2.morphologyEx(
        vertical,
        cv2.MORPH_OPEN,
        np.ones((max(10, int(height * 0.35)), 1), np.uint8),
    )
    column_fraction = (vertical > 0).mean(axis=0)
    separator_columns = np.where(column_fraction > 0.18)[0]
    if separator_columns.size == 0:
        return []

    groups: list[tuple[int, int]] = []
    start = int(separator_columns[0])
    previous = start
    for value in separator_columns[1:]:
        value = int(value)
        if value - previous > 8:
            groups.append((start, previous))
            start = value
        previous = value
    groups.append((start, previous))

    separators: list[int] = []
    for start, end in groups:
        group_width = end - start + 1
        if group_width <= 26:
            separators.append((start + end) // 2)

    separators = sorted(set(x for x in separators if 30 < x < width - 30))
    boundaries = [0, *separators, width]
    cells: list[ImageRegion] = []
    for idx, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
        cell_width = right - left
        if cell_width < 70:
            continue
        pad = 12
        x1 = max(0, left + pad)
        x2 = min(width, right - pad)
        if x2 - x1 < 55:
            continue
        cells.append(
            ImageRegion(
                f"bottom_strip_cell_{idx}",
                image[:, x1:x2],
                f"bottom label cell x={x1}:{x2}",
            )
        )
    return cells


def crop_without_logo(image: np.ndarray) -> ImageRegion:
    height, width = image.shape[:2]
    x0 = min(int(width * 0.18), 220)
    y0 = min(int(height * 0.18), 160)
    mask = image.copy()
    mask[:y0, :x0] = 255
    return ImageRegion("full_without_logo", mask, f"ignored top-left logo area {x0}x{y0}")


def crop_red_circle_regions(image: np.ndarray) -> list[ImageRegion]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_red_1 = cv2.inRange(hsv, (0, 65, 70), (12, 255, 255))
    lower_red_2 = cv2.inRange(hsv, (165, 65, 70), (180, 255, 255))
    mask = cv2.bitwise_or(lower_red_1, lower_red_2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    regions: list[ImageRegion] = []
    for idx, contour in enumerate(contours[:5]):
        area = cv2.contourArea(contour)
        if area < 80:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        pad_x = max(45, int(w * 1.8))
        pad_y = max(35, int(h * 1.3))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)
        if x2 - x1 < 40 or y2 - y1 < 25:
            continue
        regions.append(
            ImageRegion(
                f"red_circle_{idx}",
                image[y1:y2, x1:x2],
                f"red circle area bbox={x1},{y1},{x2},{y2}",
            )
        )
    return regions


def detect_text_regions(image: np.ndarray) -> list[ImageRegion]:
    regions: list[ImageRegion] = []
    bottom = crop_bottom_white_strip(image)
    if bottom:
        regions.append(bottom)
    regions.extend(crop_red_circle_regions(image))
    regions.append(crop_without_logo(image))
    return regions
