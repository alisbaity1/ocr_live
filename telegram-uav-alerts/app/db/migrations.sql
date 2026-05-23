CREATE DATABASE IF NOT EXISTS uav_alerts_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE uav_alerts_db;

CREATE TABLE IF NOT EXISTS source_channels (
  id INT AUTO_INCREMENT PRIMARY KEY,
  channel_username VARCHAR(255),
  channel_title VARCHAR(255),
  enabled TINYINT DEFAULT 1,
  created_at DATETIME
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS lebanon_locations (
  id INT AUTO_INCREMENT PRIMARY KEY,
  primary_name_ar VARCHAR(255) NOT NULL,
  primary_name_en VARCHAR(255),
  latitude DECIMAL(10,7) NOT NULL,
  longitude DECIMAL(10,7) NOT NULL,
  district_en VARCHAR(255),
  district_ar VARCHAR(255),
  governorate_en VARCHAR(255),
  governorate_ar VARCHAR(255),
  pcode VARCHAR(50),
  priority_score INT DEFAULT 0,
  created_at DATETIME,
  UNIQUE KEY uq_location_pcode(pcode),
  INDEX idx_location_priority(priority_score),
  INDEX idx_location_admin(governorate_en, district_en)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS location_aliases (
  id INT AUTO_INCREMENT PRIMARY KEY,
  location_id INT NOT NULL,
  alias VARCHAR(255) NOT NULL,
  alias_normalized VARCHAR(255) NOT NULL,
  language ENUM('ar','en','mixed') DEFAULT 'ar',
  confidence_weight DECIMAL(4,2) DEFAULT 1.0,
  source VARCHAR(100),
  created_at DATETIME,
  UNIQUE KEY uq_location_alias(location_id, alias_normalized),
  INDEX idx_alias_normalized(alias_normalized),
  FOREIGN KEY(location_id) REFERENCES lebanon_locations(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS telegram_messages (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  source_channel VARCHAR(255),
  telegram_message_id BIGINT,
  telegram_date DATETIME,
  raw_text LONGTEXT,
  has_image TINYINT DEFAULT 0,
  image_path VARCHAR(500),
  message_hash VARCHAR(128),
  processed_at DATETIME,
  UNIQUE KEY unique_msg(source_channel, telegram_message_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS ocr_results (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  telegram_message_db_id BIGINT,
  ocr_engine VARCHAR(100),
  extracted_text LONGTEXT,
  confidence DECIMAL(5,2),
  preprocessing_notes TEXT,
  created_at DATETIME,
  FOREIGN KEY(telegram_message_db_id) REFERENCES telegram_messages(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS classified_alerts (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  telegram_message_db_id BIGINT,
  alert_type ENUM('uav','drone','not_relevant','uncertain'),
  is_valid_alert TINYINT DEFAULT 0,
  confidence DECIMAL(5,2),
  reason TEXT,
  extracted_summary TEXT,
  created_at DATETIME,
  FOREIGN KEY(telegram_message_db_id) REFERENCES telegram_messages(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS alert_locations (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  classified_alert_id BIGINT,
  location_id INT,
  raw_location_text VARCHAR(255),
  confidence DECIMAL(5,2),
  resolver_reason TEXT,
  latitude DECIMAL(10,7),
  longitude DECIMAL(10,7),
  FOREIGN KEY(classified_alert_id) REFERENCES classified_alerts(id),
  FOREIGN KEY(location_id) REFERENCES lebanon_locations(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS published_alerts (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  classified_alert_id BIGINT,
  destination_channel VARCHAR(255),
  published_message_id BIGINT,
  published_text TEXT,
  status ENUM('published','skipped','failed'),
  error_message TEXT,
  created_at DATETIME,
  INDEX idx_published_created(created_at),
  FOREIGN KEY(classified_alert_id) REFERENCES classified_alerts(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
