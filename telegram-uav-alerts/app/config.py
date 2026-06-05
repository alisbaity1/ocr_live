from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _csv_env(name: str) -> list[str]:
    value = os.getenv(name, "")
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    telegram_api_id: int | None
    telegram_api_hash: str
    telegram_session_path: str
    telegram_source_channels: list[str]
    telegram_destination_channel: str

    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str

    ocr_primary: str
    ocr_fallback: str
    ocr_min_keep_confidence: int
    tesseract_cmd: str | None
    tessdata_prefix: str | None
    enable_openai_fallback: bool
    openai_api_key: str
    openai_model: str

    min_alert_confidence: int
    min_location_confidence: int
    allow_no_location_alerts: bool
    duplicate_window_minutes: int
    map_circle_enabled: bool
    map_circle_shadow_mode: bool
    map_circle_min_location_score: float
    map_circle_min_score_gap: float
    map_circle_process_timeout_seconds: int
    map_circle_expansion_ratio: float
    map_circle_enable_easyocr_fallback: bool
    map_circle_max_ocr_tokens: int
    map_circle_max_grouped_phrases: int
    map_circle_max_fuzzy_candidates_per_phrase: int
    map_circle_allow_partial_publish: bool
    map_circle_save_debug: bool
    save_images: bool
    debug_location_pipeline: bool
    log_level: str
    image_dir: Path = field(default=ROOT_DIR / "runtime" / "images")
    log_dir: Path = field(default=ROOT_DIR / "logs")

    @property
    def database_url(self) -> str:
        return (
            f"mysql+pymysql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}?charset=utf8mb4"
        )


def load_settings(env_file: str | Path | None = None) -> Settings:
    load_dotenv(env_file or ROOT_DIR / ".env")
    session_path = os.getenv("TELEGRAM_SESSION_PATH", str(ROOT_DIR / "runtime" / "telegram.session"))
    return Settings(
        telegram_api_id=_int_env("TELEGRAM_API_ID", 0) or None,
        telegram_api_hash=os.getenv("TELEGRAM_API_HASH", ""),
        telegram_session_path=session_path,
        telegram_source_channels=_csv_env("TELEGRAM_SOURCE_CHANNELS"),
        telegram_destination_channel=os.getenv("TELEGRAM_DESTINATION_CHANNEL", ""),
        db_host=os.getenv("DB_HOST", "127.0.0.1"),
        db_port=_int_env("DB_PORT", 3306),
        db_name=os.getenv("DB_NAME", "uav_alerts_db"),
        db_user=os.getenv("DB_USER", ""),
        db_password=os.getenv("DB_PASSWORD", ""),
        ocr_primary=os.getenv("OCR_PRIMARY", "tesseract"),
        ocr_fallback=os.getenv("OCR_FALLBACK", "easyocr"),
        ocr_min_keep_confidence=_int_env("OCR_MIN_KEEP_CONFIDENCE", 45),
        tesseract_cmd=os.getenv("TESSERACT_CMD") or None,
        tessdata_prefix=os.getenv("TESSDATA_PREFIX") or None,
        enable_openai_fallback=_bool_env("ENABLE_OPENAI_FALLBACK", False),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        min_alert_confidence=_int_env("MIN_ALERT_CONFIDENCE", 75),
        min_location_confidence=_int_env("MIN_LOCATION_CONFIDENCE", 75),
        allow_no_location_alerts=_bool_env("ALLOW_NO_LOCATION_ALERTS", False),
        duplicate_window_minutes=_int_env("DUPLICATE_WINDOW_MINUTES", 20),
        map_circle_enabled=_bool_env("MAP_CIRCLE_ENABLED", True),
        map_circle_shadow_mode=_bool_env("MAP_CIRCLE_SHADOW_MODE", True),
        map_circle_min_location_score=float(os.getenv("MAP_CIRCLE_MIN_LOCATION_SCORE", "0.84") or "0.84"),
        map_circle_min_score_gap=float(os.getenv("MAP_CIRCLE_MIN_SCORE_GAP", "0.07") or "0.07"),
        map_circle_process_timeout_seconds=_int_env("MAP_CIRCLE_PROCESS_TIMEOUT_SECONDS", 30),
        map_circle_expansion_ratio=float(os.getenv("MAP_CIRCLE_EXPANSION_RATIO", "1.30") or "1.30"),
        map_circle_enable_easyocr_fallback=_bool_env("MAP_CIRCLE_ENABLE_EASYOCR_FALLBACK", True),
        map_circle_max_ocr_tokens=_int_env("MAP_CIRCLE_MAX_OCR_TOKENS", 250),
        map_circle_max_grouped_phrases=_int_env("MAP_CIRCLE_MAX_GROUPED_PHRASES", 500),
        map_circle_max_fuzzy_candidates_per_phrase=_int_env("MAP_CIRCLE_MAX_FUZZY_CANDIDATES_PER_PHRASE", 100),
        map_circle_allow_partial_publish=_bool_env("MAP_CIRCLE_ALLOW_PARTIAL_PUBLISH", True),
        map_circle_save_debug=_bool_env("MAP_CIRCLE_SAVE_DEBUG", False),
        save_images=_bool_env("SAVE_IMAGES", True),
        debug_location_pipeline=_bool_env("DEBUG_LOCATION_PIPELINE", False),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
