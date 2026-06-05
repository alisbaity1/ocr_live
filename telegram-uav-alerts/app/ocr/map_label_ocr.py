from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging
import re
from typing import Any

import cv2
import numpy as np
import pytesseract

from app.config import Settings
from app.locations.normalizer import normalize_location_name
from app.ocr.circle_detector import AlertCircle
from app.ocr.image_detector import crop_without_logo
from app.ocr.tesseract_ocr import configure_tesseract

logger = logging.getLogger(__name__)
_EASYOCR_READER: Any | None = None
MAX_EASYOCR_CIRCLE_CROPS = 8


@dataclass(frozen=True)
class MapOcrLabel:
    raw_text: str
    normalized_text: str
    bbox: tuple[int, int, int, int]
    center_x: float
    center_y: float
    ocr_confidence: float
    language_hint: str
    engine: str


def build_expanded_circle_union_mask(
    image_shape,
    circles: list[AlertCircle],
    expansion_ratio: float = 1.30,
) -> np.ndarray:
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for circle in circles:
        center = (int(round(circle.center_x)), int(round(circle.center_y)))
        radius = int(round(circle.radius * expansion_ratio))
        cv2.circle(mask, center, radius, 255, -1)
    return mask


def extract_map_labels(
    image_path: str | Path,
    settings: Settings,
    circles: list[AlertCircle] | None = None,
    debug_dir: str | Path | None = None,
) -> list[MapOcrLabel]:
    configure_tesseract(settings)
    image = cv2.imread(str(image_path))
    if image is None:
        return []
    base = crop_without_logo(image).image
    if circles:
        union_mask = build_expanded_circle_union_mask(base.shape, circles, settings.map_circle_expansion_ratio)
        masked = base.copy()
        masked[union_mask == 0] = 255
    else:
        union_mask = np.full(base.shape[:2], 255, dtype=np.uint8)
        masked = base
    _save_mask_debug(base, union_mask, masked, debug_dir)

    tokens: list[MapOcrLabel] = []
    for variant_name, variant, scale in _ocr_variants(masked)[:2]:
        for lang in ("eng", "ara+eng"):
            tokens.extend(_run_tesseract_tokens(variant, scale, variant_name, "--psm 11", lang))
            if len(tokens) >= settings.map_circle_max_ocr_tokens:
                break
        if len(tokens) >= settings.map_circle_max_ocr_tokens:
            break
    if circles and len(tokens) < settings.map_circle_max_ocr_tokens:
        tokens.extend(_extract_circle_crop_tokens(base, circles, settings, len(tokens)))
    if settings.map_circle_enable_easyocr_fallback and len(tokens) < settings.map_circle_max_ocr_tokens:
        tokens.extend(_extract_easyocr_tokens(base, circles or [], settings, len(tokens)))
    if len(tokens) < settings.map_circle_max_ocr_tokens:
        tokens.extend(_extract_frame_footer_tokens(image, settings, len(tokens)))
    tokens = _dedupe_labels(tokens)[: settings.map_circle_max_ocr_tokens]
    phrases = _group_phrase_candidates(tokens, settings.map_circle_max_grouped_phrases)
    labels = _dedupe_labels([*phrases, *tokens])
    labels = _dedupe_labels([*labels, *_expanded_ocr_candidates(labels)])[: settings.map_circle_max_grouped_phrases]
    _save_debug(masked, tokens, phrases, debug_dir)
    logger.info(
        "map label OCR complete",
        extra={"_token_count": len(tokens), "_label_count": len(labels)},
    )
    return labels


def _extract_frame_footer_tokens(
    image: np.ndarray,
    settings: Settings,
    existing_count: int,
) -> list[MapOcrLabel]:
    footer = _detect_bottom_frame_strip(image)
    if footer is None:
        return []
    y1, y2, crop = footer
    output: list[MapOcrLabel] = []
    # The upper band carries the actual location names; the lower band is usually a note.
    bands = [("frame_footer", crop)]
    if crop.shape[0] >= 70:
        bands.append(("frame_footer_locations", crop[: int(crop.shape[0] * 0.70), :]))
    for band_name, band in bands:
        for variant_name, variant, scale in _ocr_variants(band):
            for config in ("--psm 6", "--psm 11"):
                output.extend(
                    _run_tesseract_tokens(
                        variant,
                        scale,
                        f"{band_name}_{variant_name}",
                        config,
                        "ara+eng",
                        offset_y=y1,
                    )
                )
                if existing_count + len(output) >= settings.map_circle_max_ocr_tokens:
                    return output
    if settings.map_circle_enable_easyocr_fallback:
        reader = _get_easyocr_reader()
        if reader is not None:
            for band_name, band in bands:
                output.extend(
                    _run_easyocr_region(
                        reader,
                        band,
                        band_name,
                        offset_y=y1,
                    )
                )
                if existing_count + len(output) >= settings.map_circle_max_ocr_tokens:
                    return output
    return output


def _detect_bottom_frame_strip(image: np.ndarray) -> tuple[int, int, np.ndarray] | None:
    height, width = image.shape[:2]
    if height < 260 or width < 260:
        return None
    min_y = int(height * 0.62)
    bottom = image[min_y:, :]
    hsv = cv2.cvtColor(bottom, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 215), (180, 55, 255))
    row_fraction = (white_mask > 0).mean(axis=1)
    end = len(row_fraction) - 1
    while end >= 0 and row_fraction[end] < 0.60:
        end -= 1
    if end < 0:
        return None
    start = end
    while start > 0 and row_fraction[start] >= 0.52:
        start -= 1
    y1 = max(min_y + start - 8, 0)
    y2 = min(min_y + end + 1, height)
    if y2 - y1 < 45 or y2 - y1 > int(height * 0.24):
        return None
    crop = image[y1:y2, :]
    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white_fraction = float((cv2.inRange(hsv_crop, (0, 0, 215), (180, 55, 255)) > 0).mean())
    if white_fraction < 0.58:
        return None
    return y1, y2, crop


def _ocr_variants(image: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
    variants: list[tuple[str, np.ndarray, float]] = [("original", image, 1.0)]
    factor = 2.0
    upscaled = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    variants.append((f"upscaled_{factor:g}x", upscaled, factor))
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, 6, 7, 21)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(denoised)
    sharpened = cv2.filter2D(clahe, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    variants.append((f"gray_sharp_{factor:g}x", sharpened, factor))
    return variants


def _extract_circle_crop_tokens(
    image: np.ndarray,
    circles: list[AlertCircle],
    settings: Settings,
    existing_count: int,
) -> list[MapOcrLabel]:
    height, width = image.shape[:2]
    output: list[MapOcrLabel] = []
    for circle in circles:
        radius = int(round(circle.radius * settings.map_circle_expansion_ratio))
        x1 = max(0, int(round(circle.center_x - radius)))
        y1 = max(0, int(round(circle.center_y - radius)))
        x2 = min(width, int(round(circle.center_x + radius)))
        y2 = min(height, int(round(circle.center_y + radius)))
        if x2 - x1 < 35 or y2 - y1 < 35:
            continue
        crop = image[y1:y2, x1:x2]
        crop_variants = [variant for variant in _ocr_variants(crop) if variant[0].startswith("upscaled")]
        for variant_name, variant, scale in crop_variants[:1]:
            for lang in ("eng", "ara+eng"):
                output.extend(
                    _run_tesseract_tokens(
                        variant,
                        scale,
                        f"circle_{circle.circle_id}_{variant_name}",
                        "--psm 11",
                        lang,
                        offset_x=x1,
                        offset_y=y1,
                    )
                )
                if existing_count + len(output) >= settings.map_circle_max_ocr_tokens:
                    return output
    return output


def _extract_easyocr_tokens(
    image: np.ndarray,
    circles: list[AlertCircle],
    settings: Settings,
    existing_count: int,
) -> list[MapOcrLabel]:
    reader = _get_easyocr_reader()
    if reader is None:
        return []
    output: list[MapOcrLabel] = []
    if circles:
        selected_circles = sorted(circles, key=lambda item: item.detection_confidence, reverse=True)
        for circle in selected_circles[:MAX_EASYOCR_CIRCLE_CROPS]:
            output.extend(
                _run_easyocr_region(
                    reader,
                    image,
                    f"circle_{circle.circle_id}",
                    circle=circle,
                    expansion_ratio=max(1.45, settings.map_circle_expansion_ratio),
                )
            )
            if existing_count + len(output) >= settings.map_circle_max_ocr_tokens:
                break
    else:
        output.extend(_run_easyocr_region(reader, image, "full"))
    return output


def _get_easyocr_reader():
    global _EASYOCR_READER
    if _EASYOCR_READER is not None:
        return _EASYOCR_READER
    try:
        import easyocr

        _EASYOCR_READER = easyocr.Reader(["ar", "en"], gpu=False, verbose=False)
        return _EASYOCR_READER
    except Exception as exc:
        logger.warning("map label easyocr unavailable", extra={"_error": str(exc)})
        return None


def _run_easyocr_region(
    reader,
    image: np.ndarray,
    engine_name: str,
    circle: AlertCircle | None = None,
    expansion_ratio: float = 1.0,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[MapOcrLabel]:
    height, width = image.shape[:2]
    region = image
    if circle is not None:
        radius = int(round(circle.radius * expansion_ratio))
        offset_x = max(0, int(round(circle.center_x - radius)))
        offset_y = max(0, int(round(circle.center_y - radius)))
        x2 = min(width, int(round(circle.center_x + radius)))
        y2 = min(height, int(round(circle.center_y + radius)))
        if x2 - offset_x < 30 or y2 - offset_y < 30:
            return []
        region = image[offset_y:y2, offset_x:x2]

    max_side = max(region.shape[:2]) if region.size else 0
    scale = 3.0 if circle is not None and max_side <= 190 else 2.0
    upscaled = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    try:
        results = reader.readtext(
            upscaled,
            detail=1,
            paragraph=False,
            width_ths=0.7,
            text_threshold=0.22,
            low_text=0.15,
            link_threshold=0.25,
        )
    except Exception as exc:
        logger.warning("map label easyocr failed", extra={"_error": str(exc), "_variant": engine_name})
        return []

    labels: list[MapOcrLabel] = []
    for item in results:
        if len(item) < 3:
            continue
        points, raw_text, confidence = item
        text = _clean_text(str(raw_text or ""))
        if not text:
            continue
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        bbox = (
            offset_x + int(round(min(xs) / scale)),
            offset_y + int(round(min(ys) / scale)),
            offset_x + int(round(max(xs) / scale)),
            offset_y + int(round(max(ys) / scale)),
        )
        label = MapOcrLabel(
            raw_text=text,
            normalized_text=normalize_location_name(text),
            bbox=bbox,
            center_x=(bbox[0] + bbox[2]) / 2,
            center_y=(bbox[1] + bbox[3]) / 2,
            ocr_confidence=max(0.0, min(100.0, float(confidence) * 100.0)),
            language_hint="ar" if any("\u0600" <= ch <= "\u06FF" for ch in text) else "en",
            engine=f"easyocr:{engine_name}",
        )
        if _looks_like_label(label.raw_text):
            labels.append(label)
    return labels


def _run_tesseract_tokens(
    image,
    scale: float,
    variant_name: str,
    config: str,
    lang: str,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[MapOcrLabel]:
    try:
        data = pytesseract.image_to_data(
            image,
            lang=lang,
            config=config,
            output_type=pytesseract.Output.DICT,
            timeout=8,
        )
    except Exception as exc:
        logger.warning("map label tesseract failed", extra={"_error": str(exc), "_variant": variant_name, "_lang": lang})
        return []
    labels: list[MapOcrLabel] = []
    for idx, raw_text in enumerate(data.get("text", [])):
        text = _clean_text(raw_text or "")
        if not text:
            continue
        try:
            confidence = float(data["conf"][idx])
        except Exception:
            confidence = -1.0
        if confidence < 28:
            continue
        bbox = (
            offset_x + int(round(int(data["left"][idx]) / scale)),
            offset_y + int(round(int(data["top"][idx]) / scale)),
            offset_x + int(round((int(data["left"][idx]) + int(data["width"][idx])) / scale)),
            offset_y + int(round((int(data["top"][idx]) + int(data["height"][idx])) / scale)),
        )
        label = MapOcrLabel(
            raw_text=text,
            normalized_text=normalize_location_name(text),
            bbox=bbox,
            center_x=(bbox[0] + bbox[2]) / 2,
            center_y=(bbox[1] + bbox[3]) / 2,
            ocr_confidence=max(0.0, min(100.0, confidence)),
            language_hint="ar" if any("\u0600" <= ch <= "\u06FF" for ch in text) else "en",
            engine=f"tesseract:{variant_name}:{lang}:{config}:token",
        )
        if _looks_like_label(label.raw_text):
            labels.append(label)
    return labels


def _group_phrase_candidates(tokens: list[MapOcrLabel], max_phrases: int) -> list[MapOcrLabel]:
    lines: list[list[MapOcrLabel]] = []
    for token in sorted(tokens, key=lambda item: (item.center_y, item.center_x)):
        placed = False
        token_height = max(1, token.bbox[3] - token.bbox[1])
        for line in lines:
            ref = line[0]
            ref_height = max(1, ref.bbox[3] - ref.bbox[1])
            if abs(token.center_y - ref.center_y) <= max(10, (token_height + ref_height) * 0.45):
                line.append(token)
                placed = True
                break
        if not placed:
            lines.append([token])

    phrases: list[MapOcrLabel] = []
    for line_id, line in enumerate(lines):
        line = sorted(line, key=lambda item: item.center_x)
        if len(line) > 12:
            continue
        for ordered_line in (line, list(reversed(line))):
            for start in range(len(ordered_line)):
                for size in range(2, min(4, len(ordered_line) - start) + 1):
                    group = ordered_line[start : start + size]
                    if not _compatible_phrase_group(sorted(group, key=lambda item: item.center_x)):
                        continue
                    phrases.append(_merge_phrase(group, line_id))
                    if len(phrases) >= max_phrases:
                        return phrases
    return phrases


def _compatible_phrase_group(group: list[MapOcrLabel]) -> bool:
    for left, right in zip(group, group[1:]):
        gap = right.bbox[0] - left.bbox[2]
        avg_height = ((left.bbox[3] - left.bbox[1]) + (right.bbox[3] - right.bbox[1])) / 2
        if gap < -max(8, avg_height * 0.6):
            return False
        if gap > max(70, avg_height * 4.0):
            return False
    return True


def _merge_phrase(group: list[MapOcrLabel], line_id: int) -> MapOcrLabel:
    x1 = min(item.bbox[0] for item in group)
    y1 = min(item.bbox[1] for item in group)
    x2 = max(item.bbox[2] for item in group)
    y2 = max(item.bbox[3] for item in group)
    text = " ".join(item.raw_text for item in group)
    confidence = sum(item.ocr_confidence for item in group) / len(group)
    bbox = (x1, y1, x2, y2)
    return MapOcrLabel(
        raw_text=_clean_text(text),
        normalized_text=normalize_location_name(text),
        bbox=bbox,
        center_x=(x1 + x2) / 2,
        center_y=(y1 + y2) / 2,
        ocr_confidence=confidence,
        language_hint="ar" if any(item.language_hint == "ar" for item in group) else "en",
        engine=f"grouped_line_{line_id}:n{len(group)}",
    )


def _expanded_ocr_candidates(labels: list[MapOcrLabel]) -> list[MapOcrLabel]:
    output: list[MapOcrLabel] = []
    for label in labels:
        normalized = label.normalized_text
        additions: list[str] = []
        if normalized in {"baab", "baabd", "baabda"}:
            additions.append("Baabda")
        if "braj" in normalized or "brajne" in normalized or "urj braj" in normalized:
            additions.append("Bourj El Brajneh")
        if normalized in {"chiy", "chiyah", "chiya"}:
            additions.append("Chiyah")
        if normalized in {"ghobeir", "ghobeiry", "ghobeyri", "ghobei"}:
            additions.append("Ghobeiry")
        if normalized in {"حاره حريك", "حريك حاره"}:
            additions.append("حارة حريك")
        additions.extend(_arabic_map_ocr_expansions(normalized))
        for text in additions:
            output.append(
                MapOcrLabel(
                    raw_text=text,
                    normalized_text=normalize_location_name(text),
                    bbox=label.bbox,
                    center_x=label.center_x,
                    center_y=label.center_y,
                    ocr_confidence=max(35.0, label.ocr_confidence * 0.90),
                    language_hint="ar" if any("\u0600" <= ch <= "\u06FF" for ch in text) else "en",
                    engine=f"{label.engine}:expanded",
                )
            )
    return output


def _arabic_map_ocr_expansions(normalized: str) -> list[str]:
    expansions = {
        normalize_location_name("\u0631\u0637\u0648\u0645"): ["\u062e\u0631\u0637\u0648\u0645"],
        normalize_location_name("\u0627\u0644\u0641\u0633\u0627\u0646\u0628\u0629"): ["\u0627\u0644\u063a\u0633\u0627\u0646\u064a\u0629"],
        normalize_location_name("\u0627\u0644\u0641\u0633\u0627\u0646\u0628\u0647"): ["\u0627\u0644\u063a\u0633\u0627\u0646\u064a\u0629"],
        normalize_location_name("\u0627\u0644\u0641\u0633\u0627\u0646\u064a\u0629"): ["\u0627\u0644\u063a\u0633\u0627\u0646\u064a\u0629"],
        normalize_location_name("\u0627\u0644\u0641\u0633\u0627\u0646\u064a\u0647"): ["\u0627\u0644\u063a\u0633\u0627\u0646\u064a\u0629"],
        normalize_location_name("\u0643\u0648\u062a\u062f\u064a\u0647 \u0627\u0644\u0633\u064a\u0627\u062f"): ["\u062e\u0631\u0628\u0629 \u0633\u0644\u0645"],
        normalize_location_name("\u0643\u0648\u062a\u0631\u0628\u0647 \u0627\u0644\u0633\u0628\u0627\u062f"): ["\u062e\u0631\u0628\u0629 \u0633\u0644\u0645"],
        normalize_location_name("\u0643\u0648\u062b\u062f\u064a\u0647 \u0627\u0644\u0633\u064a\u0627\u062f"): ["\u062e\u0631\u0628\u0629 \u0633\u0644\u0645"],
        normalize_location_name("\u0643\u0648\u062b\u0631\u064a\u0647 \u0627\u0644\u0633\u064a\u0627\u062f"): ["\u062e\u0631\u0628\u0629 \u0633\u0644\u0645"],
        normalize_location_name("\u062a\u0645\u0627\u062a\u0627"): ["\u062a\u0641\u0627\u062d\u0627"],
        normalize_location_name("\u062a\u0645\u0627\u062d\u0646\u0627"): ["\u062a\u0641\u0627\u062d\u0627"],
    }
    output = list(expansions.get(normalized, []))
    compact = normalized.replace(" ", "")
    if "\u062f\u0627\u0648\u062f" in compact or "\u062f\u0627\u0624\u062f" in compact:
        output.append("\u062f\u0627\u0648\u062f\u064a\u0629")
    if "\u0627\u0648\u062f\u0628" in compact or "\u062f\u0627\u0648\u062f\u0628" in compact:
        output.append("\u062f\u0627\u0648\u062f\u064a\u0629")
    return output


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("|", " ")).strip(" \t\r\n-_:;،؛")


def _looks_like_label(value: str) -> bool:
    normalized = normalize_location_name(value)
    if len(normalized) < 3 or len(normalized) > 70:
        return False
    if re.search(r"\d{3,}", normalized):
        return False
    return any(ch.isalpha() for ch in normalized)


def _dedupe_labels(labels: list[MapOcrLabel]) -> list[MapOcrLabel]:
    kept: list[MapOcrLabel] = []
    for label in sorted(labels, key=lambda item: (len(item.normalized_text.split()), item.ocr_confidence), reverse=True):
        duplicate = False
        for existing in kept:
            if label.normalized_text != existing.normalized_text:
                continue
            if abs(label.center_x - existing.center_x) <= 18 and abs(label.center_y - existing.center_y) <= 14:
                duplicate = True
                break
        if not duplicate:
            kept.append(label)
    return sorted(kept, key=lambda item: (item.center_y, item.center_x))


def _save_mask_debug(base, union_mask, masked, debug_dir: str | Path | None) -> None:
    if not debug_dir:
        return
    try:
        target = Path(debug_dir)
        target.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target / "04_union_mask.jpg"), union_mask)
        cv2.imwrite(str(target / "05_masked_ocr_input.jpg"), masked)
    except Exception:
        pass


def _save_debug(image: np.ndarray, tokens: list[MapOcrLabel], phrases: list[MapOcrLabel], debug_dir: str | Path | None) -> None:
    if not debug_dir:
        return
    try:
        target = Path(debug_dir)
        target.mkdir(parents=True, exist_ok=True)
        token_overlay = image.copy()
        for token in tokens:
            x1, y1, x2, y2 = token.bbox
            cv2.rectangle(token_overlay, (x1, y1), (x2, y2), (255, 0, 0), 1)
        phrase_overlay = image.copy()
        for phrase in phrases:
            x1, y1, x2, y2 = phrase.bbox
            cv2.rectangle(phrase_overlay, (x1, y1), (x2, y2), (0, 160, 0), 1)
        cv2.imwrite(str(target / "06_ocr_tokens.jpg"), token_overlay)
        cv2.imwrite(str(target / "07_grouped_phrases.jpg"), phrase_overlay)
    except Exception:
        pass
