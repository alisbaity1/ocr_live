from __future__ import annotations

import re

from app.locations.normalizer import normalize_location_name


GENERIC_STANDALONE_LOCATION_TOKENS = {
    "برج",
    "عين",
    "كفر",
    "دير",
    "عرب",
    "وادي",
    "خربة",
    "حي",
    "حارة",
    "مفرق",
    "طريق",
    "شارع",
}

GENERIC_STANDALONE_ENGLISH_TOKENS = {
    "burj",
    "bourj",
    "ain",
    "ein",
    "kfar",
    "deir",
    "wadi",
    "road",
    "street",
}

GENERIC_STANDALONE_NORMALIZED = {
    normalize_location_name(token)
    for token in [*GENERIC_STANDALONE_LOCATION_TOKENS, *GENERIC_STANDALONE_ENGLISH_TOKENS]
}


def is_generic_standalone_token(value: str | None) -> bool:
    normalized = normalize_location_name(value)
    return bool(normalized) and normalized in GENERIC_STANDALONE_NORMALIZED


def suppress_generic_standalone_locations(locations):
    output = []
    normalized_long_values: list[str] = []
    for location in locations:
        values = [
            getattr(location, "matched_alias_normalized", ""),
            getattr(location, "name_ar", ""),
            getattr(location, "name_en", "") or "",
        ]
        for value in values:
            normalized = normalize_location_name(value)
            if normalized and len(normalized.split()) > 1:
                normalized_long_values.append(normalized)

    for location in locations:
        alias_norm = normalize_location_name(getattr(location, "matched_alias_normalized", ""))
        name_ar_norm = normalize_location_name(getattr(location, "name_ar", ""))
        name_en_norm = normalize_location_name(getattr(location, "name_en", "") or "")
        candidate_values = [alias_norm, name_ar_norm, name_en_norm]
        generic_values = [value for value in candidate_values if is_generic_standalone_token(value)]
        if not generic_values:
            output.append(location)
            continue
        should_suppress = False
        for generic in generic_values:
            pattern = re.compile(rf"(^|\s){re.escape(generic)}\s+\S+")
            if any(pattern.search(long_value) for long_value in normalized_long_values):
                should_suppress = True
                break
        if not should_suppress:
            output.append(location)
    return output
