# Telegram UAV Alert Extractor

Standalone Telegram monitoring service for Red Alert Lebanon-style UAV/drone alerts. It listens to configured Telegram source channels, handles text and image alerts, OCRs map screenshots, resolves South Lebanon + El Nabatieh locations from the V1 local database, rejects uncertain or irrelevant content, and publishes a clean Arabic alert to a destination channel.

## What it does

- Connects to Telegram with Telethon.
- Watches new and edited source-channel messages.
- Downloads image alerts when enabled.
- Runs OpenCV region detection for bottom white strips and red-circle areas.
- Runs multi-pass Tesseract OCR, optional EasyOCR fallback, and optional OpenAI vision fallback.
- Classifies only immediate UAV/drone alerts.
- Resolves places only through `lebanon_locations` and `location_aliases`.
- V1 source of truth is `data/south_nabatieh_localities_coordinates.txt`.
- Stores raw messages, OCR output, classification, locations, confidence, and publish status in MySQL/MariaDB.
- Deduplicates recent published alerts.

## Install on Ubuntu

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-dev mariadb-server tesseract-ocr tesseract-ocr-ara
sudo mkdir -p /var/www
cd /var/www
sudo git clone <your-repo-or-copy> telegram-uav-alerts
cd telegram-uav-alerts
python3.11 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`easyocr` is optional but included in `requirements.txt`. If your VPS is small, install without it and set `OCR_FALLBACK=none`.

## Database setup

```bash
sudo mysql < app/db/migrations.sql
sudo mysql
```

Create a least-privilege user:

```sql
CREATE USER 'uav_alerts'@'localhost' IDENTIFIED BY 'CHANGE_ME';
GRANT SELECT, INSERT, UPDATE, DELETE ON uav_alerts_db.* TO 'uav_alerts'@'localhost';
FLUSH PRIVILEGES;
```

## Environment

```bash
cp .env.example .env
nano .env
```

Required values:

- `TELEGRAM_API_ID` and `TELEGRAM_API_HASH` from Telegram.
- `TELEGRAM_SOURCE_CHANNELS`, comma-separated.
- `TELEGRAM_DESTINATION_CHANNEL`.
- `DB_USER` and `DB_PASSWORD`.

For systemd, place the same values in `/etc/telegram-uav-alerts.env`.

## Import V1 Locations

V1 intentionally imports only South Lebanon + El Nabatieh from:

```bash
data/south_nabatieh_localities_coordinates.txt
```

Import:

```bash
. .venv/bin/activate
python -m app.locations.import_txt data/south_nabatieh_localities_coordinates.txt
```

Expected result: 517 imported/updated locations plus the generated alias count.

TXT format:

```text
- Arabic aliases | English aliases | lat, lon | district | governorate | pcode
```

The importer:

- Uses the first Arabic alias as `primary_name_ar`.
- Uses the first English alias as `primary_name_en`.
- Inserts every Arabic and English alias.
- Adds generated aliases with/without leading `ال` at lower confidence.
- Sets priority scores: border districts `110`, El Nabatieh `100`, South `95`.
- Never invents coordinates.

The resolver only publishes locations found in this imported dataset. Alerts with no confirmed DB location are skipped unless `ALLOW_NO_LOCATION_ALERTS=true`.

## Optional CSV Import

The older CSV importer remains available for future expansion files such as Beirut, Dahieh, Bekaa, or Baalbek-Hermel. Supported columns include:

- `primary_name_ar`, `primary_name_en`
- `governorate_ar`, `governorate_en`
- `district_ar`, `district_en`
- `latitude` or `lat`
- `longitude`, `lng`, or `lon`
- `pcode`
- `priority_score`

CSV import:

```bash
. .venv/bin/activate
python -m app.locations.import_locations data/lebanon_locations.csv
```

For V1, do not import the full Lebanon CSV.

## Run locally

First run starts a Telethon login flow:

```bash
. .venv/bin/activate
python -m app.main run
```

Test text classification and DB/location resolution:

```bash
python -m app.main test-text "تحليق مسيرة فوق الخيام"
python -m app.main test-text "مسيرة فوق ميس الجبل وحولا ومركبا"
```

Test OCR:

```bash
python -m app.main test-image /path/to/alert-image.jpg
```

Replay recent stored messages without publishing:

```bash
python -m app.main replay --limit 20
```

## Deploy with systemd

```bash
sudo cp systemd/telegram-uav-alerts.service /etc/systemd/system/
sudo cp .env.example /etc/telegram-uav-alerts.env
sudo nano /etc/telegram-uav-alerts.env
sudo systemctl daemon-reload
sudo systemctl enable telegram-uav-alerts
sudo systemctl start telegram-uav-alerts
```

Logs:

```bash
journalctl -u telegram-uav-alerts -f
tail -f logs/telegram-uav-alerts.log
```

## OpenAI fallback

OpenAI vision fallback is disabled by default. Enable only after Tesseract/EasyOCR confidence is not enough:

```env
ENABLE_OPENAI_FALLBACK=true
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4.1-mini
```

The fallback prompt asks for visible Lebanese village/town/locality names only and returns JSON. The resolver still accepts only locations that already exist in the local DB.

## Production notes

- The service never creates locations from OCR or AI output.
- Coordinates come only from `lebanon_locations`.
- Low-confidence classification or location resolution is stored and skipped.
- `ALLOW_NO_LOCATION_ALERTS=false` is recommended.
- Keep `SAVE_IMAGES=true` for debugging OCR decisions.
- Review `published_alerts.error_message` for skip reasons.
- Review `ocr_results.preprocessing_notes` to see which OCR regions produced confidence.

## Troubleshooting

- `tesseract_error`: install `tesseract-ocr` and `tesseract-ocr-ara`, or set `TESSERACT_CMD`.
- No locations detected: import the full Lebanon locations file and add manual aliases to `location_aliases`.
- False positives: raise `MIN_ALERT_CONFIDENCE` or add terms to `REJECT_TERMS` in `app/ai/classifier.py`.
- Missed OCR names: check saved image in `runtime/images`, test with `test-image`, and consider enabling `OCR_FALLBACK=easyocr`.
- Duplicate skips: adjust `DUPLICATE_WINDOW_MINUTES`.
