CREATE DATABASE IF NOT EXISTS traffic_flow_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE traffic_flow_db;


-- ── 2. USERS TABLE ──────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id            INT          NOT NULL AUTO_INCREMENT,
    full_name     VARCHAR(120) NOT NULL,
    username      VARCHAR(60)  NOT NULL,
    email         VARCHAR(150) NOT NULL,
    phone         VARCHAR(20)  NOT NULL,
    role          ENUM('Admin','Traffic Officer','Researcher','Other')
                               NOT NULL DEFAULT 'Other',
    password_hash VARCHAR(64)  NOT NULL,   -- SHA-256 hex (64 chars)
    created_at    TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY  (id),
    UNIQUE KEY   uq_email    (email),
    UNIQUE KEY   uq_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;


-- ── 3. PREDICTIONS TABLE ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS predictions (
    id                 INT          NOT NULL AUTO_INCREMENT,
    user_id            INT          NOT NULL,
    lane_number        TINYINT      NOT NULL,
    video_name         VARCHAR(255) NOT NULL,
    emergency_detected TINYINT(1)   NOT NULL DEFAULT 0,
    total_vehicles     INT          NOT NULL DEFAULT 0,
    clearance_time     FLOAT        NOT NULL DEFAULT 0,
    analysed_at        TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (id),
    CONSTRAINT fk_pred_user
        FOREIGN KEY (user_id) REFERENCES users (id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;