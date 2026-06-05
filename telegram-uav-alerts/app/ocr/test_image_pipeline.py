from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2

from app.ai.location_extractor import LocationExtractor
from app.config import load_settings
from app.db.database import create_session_factory
from app.db.repository import Repository
from app.locations.resolver import LocationResolver
from app.ocr.image_format_detector import detect_image_format
from app.ocr.map_circle_extractor import MapCircleExtractor
from app.ocr.ocr_pipeline import OcrPipeline
from app.utils.logging import configure_logging


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local UAV image pipeline without Telegram publishing.")
    parser.add_argument("--input", required=True, help="Image file or directory of images.")
    parser.add_argument("--save-debug", action="store_true", help="Write debug masks, overlays, and JSON reports.")
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(settings.log_level, settings.log_dir)
    session_factory = create_session_factory(settings)
    session = session_factory()
    try:
        repo = Repository(session)
        resolver = LocationResolver(repo.load_enabled_locations(), repo.load_aliases())
    finally:
        session.close()

    paths = _input_paths(Path(args.input))
    results = [
        process_image(path, settings, resolver, save_debug=args.save_debug)
        for path in paths
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))


def process_image(path: Path, settings, resolver: LocationResolver, save_debug: bool) -> dict:
    image = cv2.imread(str(path))
    if image is None:
        return {"file": str(path), "status": "image_load_failed"}
    debug_source = f"local:{path.stem}"
    debug_dir = Path("runtime") / "debug" / "test_image_pipeline" / path.stem if save_debug else None
    image_format = detect_image_format(image, debug_dir=debug_dir)
    payload: dict = {
        "file": str(path),
        "mode": image_format.mode,
        "mode_confidence": round(image_format.confidence, 3),
        "notes": image_format.notes,
    }
    if image_format.mode == "map_circle":
        result = MapCircleExtractor(settings, resolver).run(
            path,
            debug_source=debug_source,
            force_debug=save_debug,
            circles=image_format.circles,
        )
        payload.update(
            {
                "circle_count": result.circle_count,
                "resolved_locations_ar": [item.location.name_ar for item in result.resolved_locations],
                "resolved_locations": [
                    {
                        "circle_id": item.circle_id,
                        "location_id": item.location.location_id,
                        "name_ar": item.location.name_ar,
                        "name_en": item.location.name_en,
                        "score": item.score,
                        "label_text": item.label_text,
                    }
                    for item in result.resolved_locations
                ],
                "unresolved_circles": result.unresolved_circles,
                "ambiguous_circles": result.ambiguous_circles,
                "raw_ocr_labels": [asdict(label) for label in result.raw_ocr_labels],
                "overall_confidence": result.overall_confidence,
                "shadow_mode": result.shadow_mode,
            }
        )
        return payload

    ocr_result = OcrPipeline(settings).run(path)
    extractor = LocationExtractor(
        resolver,
        settings.min_location_confidence,
        fuzzy_threshold=88,
        debug=settings.debug_location_pipeline or save_debug,
        debug_source=debug_source,
    )
    locations = extractor.extract(ocr_result.text)
    payload.update(
        {
            "ocr_engine": ocr_result.engine,
            "ocr_confidence": round(ocr_result.confidence, 2),
            "ocr_text": ocr_result.text,
            "resolved_locations_ar": [location.name_ar for location in locations],
            "resolved_locations": [
                {
                    "location_id": location.location_id,
                    "name_ar": location.name_ar,
                    "name_en": location.name_en,
                    "confidence": location.confidence,
                    "reason": location.resolver_reason,
                }
                for location in locations
            ],
        }
    )
    return payload


def _input_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    return sorted(
        child for child in path.iterdir()
        if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES
    )


if __name__ == "__main__":
    main()
