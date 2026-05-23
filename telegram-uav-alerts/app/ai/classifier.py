from __future__ import annotations

from dataclasses import dataclass
import re

from app.utils.arabic_text import normalize_arabic


UAV_TERMS = [
    "مسيرة",
    "مسيره",
    "مسيّرة",
    "طائرة مسيرة",
    "طائرة بدون طيار",
    "درون",
    "uav",
    "drone",
    "drones",
]

IMMEDIATE_TERMS = [
    "تحليق",
    "فوق",
    "اجواء",
    "أجواء",
    "منخفضة",
    "نشاط",
    "activity",
    "over",
    "near",
    "alert",
]

REJECT_TERMS = [
    "ملخص",
    "حصاد",
    "قديما",
    "قديم",
    "تحليل",
    "بيان سياسي",
    "انتخابات",
    "شهيد",
    "ذكرى",
    "اعلان",
    "إعلان",
    "رابط",
    "اشترك",
    "subscribe",
    "summary",
    "analysis",
    "memorial",
    "advertisement",
]

OLD_NEWS_RE = re.compile(r"(امس|أمس|yesterday|last night|last week|قبل\s+\d+\s+(ساع|يوم))", re.IGNORECASE)


@dataclass(frozen=True)
class ClassificationResult:
    alert_type: str
    is_valid_alert: bool
    confidence: float
    reason: str
    summary: str


class AlertClassifier:
    def classify(self, text: str) -> ClassificationResult:
        normalized = normalize_arabic(text)
        if not normalized or len(normalized) < 4:
            return ClassificationResult("not_relevant", False, 0.0, "empty_text", "")
        reject_hits = [term for term in REJECT_TERMS if normalize_arabic(term) in normalized]
        if reject_hits:
            return ClassificationResult("not_relevant", False, 10.0, f"reject_terms={','.join(reject_hits)}", "")
        if OLD_NEWS_RE.search(text or ""):
            return ClassificationResult("not_relevant", False, 20.0, "old_summary_or_delayed_news", "")
        uav_hits = [term for term in UAV_TERMS if normalize_arabic(term) in normalized]
        if not uav_hits:
            return ClassificationResult("not_relevant", False, 15.0, "no_uav_terms", "")
        immediate_hits = [term for term in IMMEDIATE_TERMS if normalize_arabic(term) in normalized]
        confidence = 62.0 + min(20, len(uav_hits) * 7) + min(18, len(immediate_hits) * 5)
        confidence = min(confidence, 98.0)
        if not immediate_hits:
            return ClassificationResult("uncertain", False, min(confidence, 68.0), "uav_term_without_immediate_alert_context", "")
        alert_type = "drone" if any("drone" in hit.lower() or "درون" in hit for hit in uav_hits) else "uav"
        summary = self._summary(text)
        return ClassificationResult(alert_type, confidence >= 75, confidence, "uav_terms_with_immediate_context", summary)

    @staticmethod
    def _summary(text: str) -> str:
        clean_lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
        return " ".join(clean_lines)[:500]

