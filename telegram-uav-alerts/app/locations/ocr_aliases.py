from __future__ import annotations


OCR_REPLACEMENTS = {
    "\u062d\u0627\u0631\u0629\u062c\u0631\u064a\u0643": "\u062d\u0627\u0631\u0629 \u062d\u0631\u064a\u0643",
    "\u062d\u0627\u0631\u0629 \u062c\u0631\u064a\u0643": "\u062d\u0627\u0631\u0629 \u062d\u0631\u064a\u0643",
    "\u063a\u0628\u064a\u062f\u064a": "\u0627\u0644\u063a\u0628\u064a\u0631\u064a",
    "\u063a\u064a\u064a\u062f\u064a": "\u0627\u0644\u063a\u0628\u064a\u0631\u064a",
    "\u063a\u064a\u064a\u0631\u064a": "\u0627\u0644\u063a\u0628\u064a\u0631\u064a",
    "\u0627\u0639\u0628": "\u0627\u0644\u062c\u0646\u0627\u062d",
    "\u0635\u0648\u0644": "\u0635\u0648\u0631",
}


def apply_ocr_aliases(text: str) -> str:
    output = text or ""
    for source, target in OCR_REPLACEMENTS.items():
        output = output.replace(source, f"{source} {target}")
    return output
