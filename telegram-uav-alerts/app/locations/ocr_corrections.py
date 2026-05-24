from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


OCR_CORRECTIONS = {
    "\u0625\u062f\u0643\u064a": "\u0625\u0631\u0643\u064a",
    "\u0627\u062f\u0643\u064a": "\u0627\u0631\u0643\u064a",
    "\u0627\u0644\u0642\u064a\u0644\u0629": "\u0627\u0644\u0642\u0644\u064a\u0644\u0629",
    "\u0627\u0644\u0642\u064a\u0644\u0647": "\u0627\u0644\u0642\u0644\u064a\u0644\u0629",
    "\u062d\u0646\u0627\u0648\u064a\u0629": "\u062d\u0646\u0627\u0648\u064a",
    "\u062d\u0646\u0627\u0648\u064a\u0647": "\u062d\u0646\u0627\u0648\u064a",
    "\u0628\u0641\u0631\u0648\u0629": "\u0643\u0641\u0631\u0648\u0629 \u0623\u0648 \u0628\u0641\u0631\u0648\u0629",
    "\u0628\u0641\u0631\u0648\u0647": "\u0643\u0641\u0631\u0648\u0629 \u0623\u0648 \u0628\u0641\u0631\u0648\u0629",
}


def apply_ocr_corrections(text: str) -> tuple[str, list[str]]:
    output = text or ""
    notes: list[str] = []
    for source, target in OCR_CORRECTIONS.items():
        if source in output:
            output = output.replace(source, f"{source} {target}")
            notes.append(f"ocr_correction={source}->{target}")
            logger.info("ocr correction applied", extra={"_source": source, "_target": target})
    return output, notes
