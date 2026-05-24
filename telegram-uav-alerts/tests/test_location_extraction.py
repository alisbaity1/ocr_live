from __future__ import annotations

import unittest

from app.ai.location_extractor import LocationExtractor
from app.config import load_settings
from app.db.database import create_session_factory
from app.db.repository import Repository
from app.locations.resolver import LocationResolver


class LocationExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        settings = load_settings()
        session_factory = create_session_factory(settings)
        session = session_factory()
        try:
            repo = Repository(session)
            cls.locations = repo.load_enabled_locations()
            cls.aliases = repo.load_aliases()
        finally:
            session.close()
        cls.by_id = {location.id: location for location in cls.locations}
        cls.extractor = LocationExtractor(
            LocationResolver(cls.locations, cls.aliases),
            min_confidence=75,
            fuzzy_threshold=88,
        )

    def assert_resolves_pcodes(self, text: str, expected_pcodes: set[str]) -> None:
        resolved = self.extractor.extract(text)
        pcodes = {self.by_id[item.location_id].pcode for item in resolved}
        self.assertTrue(
            expected_pcodes.issubset(pcodes),
            f"missing={expected_pcodes - pcodes} resolved={[(item.name_ar, self.by_id[item.location_id].pcode) for item in resolved]}",
        )

    def test_zahrani_multi_location_ocr_variants(self) -> None:
        self.assert_resolves_pcodes(
            "\u0632\u0641\u062a\u0627 \u0625\u062f\u0643\u064a \u0628\u0641\u0631\u0648\u0629 \u062f\u064a\u0631 \u0627\u0644\u0632\u0647\u0631\u0627\u0646\u064a",
            {"LBN44062", "LBN61011", "LBN44035", "LBN44011"},
        )

    def test_south_multi_location_ocr_variants(self) -> None:
        self.assert_resolves_pcodes(
            "\u0627\u0644\u0639\u0632\u064a\u0629 \u0627\u0644\u0642\u064a\u0644\u0629 \u0639\u064a\u062a\u064a\u062a \u062d\u0646\u0627\u0648\u064a\u0647",
            {"LBN63006", "LBN63044", "LBN63002", "LBN63051"},
        )


if __name__ == "__main__":
    unittest.main()
