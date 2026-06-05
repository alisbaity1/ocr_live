from __future__ import annotations

import unittest

from app.locations.generic_tokens import suppress_generic_standalone_locations
from app.locations.resolver import ResolvedLocation


def loc(location_id: int, name_ar: str, alias: str) -> ResolvedLocation:
    return ResolvedLocation(
        location_id=location_id,
        name_ar=name_ar,
        name_en=None,
        matched_alias_normalized=alias,
        raw_location_text=alias,
        confidence=100.0,
        resolver_reason="exact_alias_match:test",
        latitude=0.0,
        longitude=0.0,
    )


class GenericLocationSuppressionTests(unittest.TestCase):
    def assert_kept(self, locations: list[ResolvedLocation], expected: list[str]) -> None:
        kept = suppress_generic_standalone_locations(locations)
        self.assertEqual([item.name_ar for item in kept], expected)

    def test_suppresses_burj_when_full_location_exists(self) -> None:
        self.assert_kept([loc(1, "برج", "برج"), loc(2, "برج الشمالي", "برج الشمالي")], ["برج الشمالي"])

    def test_suppresses_ain_when_full_location_exists(self) -> None:
        self.assert_kept([loc(1, "عين", "عين"), loc(2, "عين التينة", "عين التينة")], ["عين التينة"])

    def test_suppresses_kfar_when_full_location_exists(self) -> None:
        self.assert_kept([loc(1, "كفر", "كفر"), loc(2, "كفر رمان", "كفر رمان")], ["كفر رمان"])

    def test_suppresses_arab_when_full_location_exists(self) -> None:
        self.assert_kept([loc(1, "عرب", "عرب"), loc(2, "عرب صاليم", "عرب صاليم")], ["عرب صاليم"])


if __name__ == "__main__":
    unittest.main()
