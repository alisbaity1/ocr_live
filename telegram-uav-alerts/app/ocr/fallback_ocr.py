from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
from pathlib import Path

from app.config import Settings

logger = logging.getLogger(__name__)


OPENAI_VISION_PROMPT = """You are extracting visible village/town/locality names from a Red Alert Lebanon-style alert image. Extract only Lebanese place names shown as alert targets, especially names in the bottom white strip or inside/near red circles. Ignore logo text, watermarks, roads, contour numbers, and unrelated map labels. Do not invent names. Return JSON only:
{
  "locations": [
    {"name": "...", "source_area": "bottom_strip|red_circle|map_label", "confidence": 0-100}
  ],
  "raw_visible_text": "...",
  "should_alert": true/false,
  "reason": "..."
}
"""


@dataclass(frozen=True)
class FallbackResult:
    engine: str
    text: str
    confidence: float
    notes: str


def run_easyocr(image_path: str) -> FallbackResult:
    try:
        import easyocr
    except Exception as exc:
        return FallbackResult("easyocr", "", 0.0, f"easyocr_unavailable={exc}")
    try:
        reader = easyocr.Reader(["ar", "en"], gpu=False)
        results = reader.readtext(image_path, detail=1, paragraph=False)
    except Exception as exc:
        logger.warning("easyocr failed", extra={"_error": str(exc)})
        return FallbackResult("easyocr", "", 0.0, f"easyocr_error={exc}")
    parts = [item[1] for item in results if len(item) >= 2 and item[1]]
    confidences = [float(item[2]) * 100 for item in results if len(item) >= 3]
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return FallbackResult("easyocr", " ".join(parts), confidence, "fallback OCR")


def run_openai_vision(settings: Settings, image_path: str) -> FallbackResult:
    if not settings.enable_openai_fallback:
        return FallbackResult("openai_vision", "", 0.0, "disabled")
    if not settings.openai_api_key:
        return FallbackResult("openai_vision", "", 0.0, "missing_api_key")
    try:
        from openai import OpenAI
    except Exception as exc:
        return FallbackResult("openai_vision", "", 0.0, f"openai_package_unavailable={exc}")
    try:
        data = Path(image_path).read_bytes()
        encoded = base64.b64encode(data).decode("ascii")
        client = OpenAI(api_key=settings.openai_api_key)
        response = client.responses.create(
            model=settings.openai_model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": OPENAI_VISION_PROMPT},
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}"},
                    ],
                }
            ],
        )
        text = response.output_text
        confidence = _confidence_from_json(text)
        return FallbackResult("openai_vision", text, confidence, "OpenAI vision fallback")
    except Exception as exc:
        logger.warning("openai vision failed", extra={"_error": str(exc)})
        return FallbackResult("openai_vision", "", 0.0, f"openai_error={exc}")


def _confidence_from_json(value: str) -> float:
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return 0.0
    locations = payload.get("locations") or []
    if not locations:
        return 0.0
    scores = [float(item.get("confidence", 0)) for item in locations]
    return sum(scores) / len(scores)

