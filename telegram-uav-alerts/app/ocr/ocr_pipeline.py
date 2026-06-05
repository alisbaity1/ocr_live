from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import tempfile

import cv2

from app.config import Settings
from app.ocr.fallback_ocr import FallbackResult, run_easyocr, run_openai_vision
from app.ocr.image_detector import ImageRegion, crop_without_logo, detect_text_regions, split_bottom_strip_cells
from app.ocr.image_format_detector import detect_image_format
from app.ocr.preprocess import preprocess_variants
from app.ocr.tesseract_ocr import OcrEngineResult, configure_tesseract, run_tesseract
from app.locations.ocr_aliases import apply_ocr_aliases
from app.locations.ocr_corrections import apply_ocr_corrections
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
        targeted_results: list[OcrEngineResult] = []
        extra_texts: list[str] = []
        extra_confidences: list[float] = []
        engines: set[str] = {"tesseract"}
        notes = [f"dimensions={width}x{height}"]
        debug_dir = self._debug_cell_dir(image_path) if self.settings.debug_location_pipeline else None
        format_debug_dir = self._debug_format_dir(image_path) if self.settings.debug_location_pipeline else None
        image_format = detect_image_format(image, debug_dir=format_debug_dir)
        notes.append(image_format.notes)
        if image_format.mode == "map_circle":
            return OcrPipelineResult(
                "",
                image_format.confidence * 100,
                "map_circle_detector",
                "; ".join(notes),
            )
        regions = self._regions_for_format(image, image_format)
        for region in regions:
            notes.append(region.notes)
            region_results = self._run_tesseract_region(region.image, region.name, notes)
            all_results.extend(region_results)
            if region.name == "bottom_strip" or region.name.startswith("red_circle"):
                targeted_results.extend(region_results)
            if region.name == "bottom_strip":
                cell_results: list[OcrEngineResult] = []
                for cell in split_bottom_strip_cells(region, debug_dir=debug_dir, image_stem=Path(image_path).stem):
                    notes.append(cell.notes)
                    results = self._run_tesseract_region(cell.image, cell.name, notes)
                    all_results.extend(results)
                    cell_results.extend(results)
                    extra_texts.extend(self._kept_texts(results))
                    if self.settings.debug_location_pipeline:
                        self._write_debug_text(
                            image_path,
                            f"{cell.name}_ocr",
                            self._merge_texts([result.text for result in results]),
                        )
                bottom_confidence = max([result.confidence for result in region_results], default=0.0)
                cell_confidence = max([result.confidence for result in cell_results], default=0.0)
                if max(bottom_confidence, cell_confidence) >= BOTTOM_STRIP_ONLY_CONFIDENCE:
                    extra_texts.extend(self._kept_texts(region_results))
                    easyocr_bottom = self._run_easyocr_region(region.image)
                    if easyocr_bottom.text:
                        extra_texts.append(easyocr_bottom.text)
                        extra_confidences.append(easyocr_bottom.confidence)
                        engines.add("easyocr_bottom")
                        notes.append(f"bottom_strip/easyocr: {easyocr_bottom.confidence:.1f}")
                    notes.append("bottom_strip_candidate_collected")
        kept_targeted_results = self._kept_results(targeted_results)
        kept_all_results = self._kept_results(all_results)
        results_for_merge = kept_targeted_results if kept_targeted_results or extra_texts else kept_all_results
        if not results_for_merge and not extra_texts:
            results_for_merge = all_results
        merged = self._merge_texts([result.text for result in results_for_merge] + extra_texts)
        confidence = max([*[result.confidence for result in all_results], *extra_confidences], default=0.0)
        engine = "+".join(sorted(engines))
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
        merged, correction_notes = apply_ocr_corrections(apply_ocr_aliases(merged))
        notes.extend(correction_notes)
        if self.settings.debug_location_pipeline:
            self._write_debug_text(image_path, "raw_ocr", self._merge_texts([result.text for result in all_results] + extra_texts))
            self._write_debug_text(image_path, "merged_ocr", merged)
        logger.info("ocr complete", extra={"_confidence": confidence, "_engine": engine})
        return OcrPipelineResult(merged, confidence, engine, "; ".join(notes))

    @staticmethod
    def _regions_for_format(image, image_format) -> list[ImageRegion]:
        if image_format.mode == "footer" and image_format.footer:
            return [image_format.footer]
        if image_format.mode == "unknown":
            return [crop_without_logo(image)]
        return detect_text_regions(image)

    def _run_tesseract_region(self, region_image, region_name: str, notes: list[str]) -> list[OcrEngineResult]:
        results: list[OcrEngineResult] = []
        variants = preprocess_variants(region_image)
        if not region_name.startswith("bottom_strip"):
            variants = variants[:1]
        for processed in variants:
            configs = ["--psm 6"]
            if region_name.startswith("bottom_strip"):
                configs.extend(["--psm 7", "--psm 11"])
            for config in configs:
                timeout = 8 if region_name.startswith("bottom_strip") else 3
                result = run_tesseract(processed.image, config=config, timeout=timeout)
                if result.text:
                    results.append(result)
                    notes.append(f"{region_name}/{processed.name}/{config}: {result.confidence:.1f}")
        return results

    @staticmethod
    def _best_result(results: list[OcrEngineResult]) -> OcrEngineResult | None:
        if not results:
            return None
        return max(results, key=lambda result: result.confidence)

    def _kept_texts(self, results: list[OcrEngineResult]) -> list[str]:
        output: list[str] = []
        for result in results:
            if result.confidence >= self.settings.ocr_min_keep_confidence:
                output.append(result.text)
        return output

    def _kept_results(self, results: list[OcrEngineResult]) -> list[OcrEngineResult]:
        return [
            result
            for result in results
            if result.confidence >= self.settings.ocr_min_keep_confidence
        ]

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

    @staticmethod
    def _debug_cell_dir(image_path: str) -> Path:
        return Path("runtime") / "debug" / "cells" / Path(image_path).stem

    @staticmethod
    def _debug_format_dir(image_path: str) -> Path:
        return Path("runtime") / "debug" / "format" / Path(image_path).stem

    @staticmethod
    def _write_debug_text(image_path: str, name: str, text: str) -> None:
        try:
            debug_dir = Path("runtime") / "debug" / "pipeline" / Path(image_path).stem
            debug_dir.mkdir(parents=True, exist_ok=True)
            (debug_dir / f"{name}.txt").write_text(text or "", encoding="utf-8")
        except Exception:
            pass
