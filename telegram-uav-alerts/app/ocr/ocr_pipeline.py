from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import tempfile

import cv2

from app.config import Settings
from app.ocr.fallback_ocr import FallbackResult, run_easyocr, run_openai_vision
from app.ocr.image_detector import detect_text_regions, split_bottom_strip_cells
from app.ocr.preprocess import preprocess_variants
from app.ocr.tesseract_ocr import OcrEngineResult, configure_tesseract, run_tesseract
from app.locations.ocr_aliases import apply_ocr_aliases
from app.utils.arabic_text import normalize_arabic

logger = logging.getLogger(__name__)

BOTTOM_STRIP_ONLY_CONFIDENCE = 50.0


@dataclass(frozen=True)
class OcrPipelineResult:
    text: str
    confidence: float
    engine: str
    notes: str


class OcrPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        configure_tesseract(settings)

    def run(self, image_path: str | Path) -> OcrPipelineResult:
        image_path = str(image_path)
        image = cv2.imread(image_path)
        if image is None:
            return OcrPipelineResult("", 0.0, "none", "image_load_failed")
        height, width = image.shape[:2]
        all_results: list[OcrEngineResult] = []
        notes = [f"dimensions={width}x{height}"]
        for region in detect_text_regions(image):
            notes.append(region.notes)
            region_results = self._run_tesseract_region(region.image, region.name, notes)
            all_results.extend(region_results)
            if region.name == "bottom_strip":
                cell_results: list[OcrEngineResult] = []
                cell_texts: list[str] = []
                for cell in split_bottom_strip_cells(region):
                    notes.append(cell.notes)
                    results = self._run_tesseract_region(cell.image, cell.name, notes)
                    cell_results.extend(results)
                    best = self._best_result(results)
                    if best:
                        cell_texts.append(best.text)
                bottom_confidence = max([result.confidence for result in region_results], default=0.0)
                cell_confidence = max([result.confidence for result in cell_results], default=0.0)
                if max(bottom_confidence, cell_confidence) >= BOTTOM_STRIP_ONLY_CONFIDENCE:
                    extra_texts = [result.text for result in region_results]
                    extra_texts.extend(cell_texts)
                    easyocr_bottom = self._run_easyocr_region(region.image)
                    if easyocr_bottom.text:
                        extra_texts.append(easyocr_bottom.text)
                        notes.append(f"bottom_strip/easyocr: {easyocr_bottom.confidence:.1f}")
                    merged_bottom = apply_ocr_aliases(self._merge_texts(extra_texts))
                    return OcrPipelineResult(
                        merged_bottom,
                        max(bottom_confidence, cell_confidence, easyocr_bottom.confidence),
                        "tesseract+easyocr_bottom" if easyocr_bottom.text else "tesseract",
                        "; ".join([*notes, "bottom_strip_candidate_only"]),
                    )
        merged = apply_ocr_aliases(self._merge_texts([result.text for result in all_results]))
        confidence = max([result.confidence for result in all_results], default=0.0)
        engine = "tesseract"
        if confidence < 55 and self.settings.ocr_fallback.lower() == "easyocr":
            fallback = run_easyocr(image_path)
            if fallback.text:
                merged = self._merge_texts([merged, fallback.text])
                confidence = max(confidence, fallback.confidence)
                engine = f"{engine}+{fallback.engine}"
                notes.append(fallback.notes)
        if confidence < 65 and self.settings.enable_openai_fallback:
            fallback = run_openai_vision(self.settings, image_path)
            if fallback.text:
                merged = self._merge_texts([merged, fallback.text])
                confidence = max(confidence, fallback.confidence)
                engine = f"{engine}+{fallback.engine}"
                notes.append(fallback.notes)
        logger.info("ocr complete", extra={"_confidence": confidence, "_engine": engine})
        return OcrPipelineResult(merged, confidence, engine, "; ".join(notes))

    def _run_tesseract_region(self, region_image, region_name: str, notes: list[str]) -> list[OcrEngineResult]:
        results: list[OcrEngineResult] = []
        for processed in preprocess_variants(region_image):
            configs = ["--psm 6"]
            if region_name.startswith("bottom_strip"):
                configs.extend(["--psm 7", "--psm 11"])
            for config in configs:
                result = run_tesseract(processed.image, config=config)
                if result.text:
                    results.append(result)
                    notes.append(f"{region_name}/{processed.name}/{config}: {result.confidence:.1f}")
        return results

    @staticmethod
    def _best_result(results: list[OcrEngineResult]) -> OcrEngineResult | None:
        if not results:
            return None
        return max(results, key=lambda result: result.confidence)

    @staticmethod
    def _merge_texts(texts: list[str]) -> str:
        seen: set[str] = set()
        output: list[str] = []
        for text in texts:
            for line in (text or "").replace("|", "\n").splitlines():
                normalized = normalize_arabic(line)
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                output.append(line.strip())
        return "\n".join(output)

    def _run_easyocr_region(self, image) -> FallbackResult:
        if self.settings.ocr_fallback.lower() != "easyocr":
            return FallbackResult("easyocr", "", 0.0, "disabled")
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
                temp_path = handle.name
            cv2.imwrite(temp_path, image)
            return run_easyocr(temp_path)
        except Exception as exc:
            return FallbackResult("easyocr", "", 0.0, f"easyocr_region_error={exc}")
        finally:
            try:
                Path(temp_path).unlink(missing_ok=True)
            except Exception:
                pass
