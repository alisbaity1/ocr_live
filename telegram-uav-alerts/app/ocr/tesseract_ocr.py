from __future__ import annotations

from dataclasses import dataclass
import logging
import os

import cv2
import pytesseract

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OcrEngineResult:
    engine: str
    text: str
    confidence: float
    notes: str


def configure_tesseract(settings: Settings) -> None:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    if settings.tessdata_prefix:
        os.environ["TESSDATA_PREFIX"] = settings.tessdata_prefix


def run_tesseract(image, lang: str = "ara+eng", config: str = "--psm 6", timeout: int = 10) -> OcrEngineResult:
    try:
        data = pytesseract.image_to_data(
            image,
            lang=lang,
            config=config,
            output_type=pytesseract.Output.DICT,
            timeout=timeout,
        )
    except Exception as exc:
        logger.warning("tesseract failed", extra={"_error": str(exc)})
        return OcrEngineResult("tesseract", "", 0.0, f"tesseract_error={exc}")
    words: list[str] = []
    confidences: list[float] = []
    for word, conf in zip(data.get("text", []), data.get("conf", [])):
        word = (word or "").strip()
        if not word:
            continue
        try:
            confidence = float(conf)
        except ValueError:
            confidence = -1.0
        if confidence >= 0:
            confidences.append(confidence)
        words.append(word)
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return OcrEngineResult("tesseract", " ".join(words), mean_conf, f"lang={lang} config={config}")


def save_debug_image(path: str, image) -> None:
    cv2.imwrite(path, image)
