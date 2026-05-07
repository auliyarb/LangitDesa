"""
database.py — LangitDesa SQLite Layer
"""
import sqlite3
import os
from datetime import datetime

DB_PATH = "langitdesa.db"

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def init_db():
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS villages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            district    TEXT NOT NULL,
            regency     TEXT NOT NULL,
            province    TEXT NOT NULL,
            latitude    REAL NOT NULL,
            longitude   REAL NOT NULL,
            wisdom_type TEXT DEFAULT 'pranata_mangsa',
            crop        TEXT DEFAULT 'padi',
            created_at  TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS wisdoms (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            village_id          INTEGER NOT NULL,
            contributor_name    TEXT NOT NULL,
            contributor_role    TEXT NOT NULL,
            wisdom_type         TEXT NOT NULL,
            indicator           TEXT NOT NULL,
            description_local   TEXT NOT NULL,
            description_id      TEXT,
            trigger_code        TEXT,
            predicted_event     TEXT,
            lead_time_days      INTEGER,
            confidence          REAL DEFAULT 0.5,
            total_used          INTEGER DEFAULT 0,
            correct_used        INTEGER DEFAULT 0,
            accuracy_rate       REAL DEFAULT 0.0,
            is_verified         INTEGER DEFAULT 0,
            created_at          TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (village_id) REFERENCES villages(id)
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            village_id          INTEGER NOT NULL,
            village_name        TEXT NOT NULL,
            prediction_date     TEXT NOT NULL,
            target_date         TEXT NOT NULL,
            bmkg_rain_mm        REAL,
            bmkg_desc           TEXT,
            bmkg_temp_max       REAL,
            bmkg_humidity       REAL,
            mangsa_name         TEXT,
            mangsa_prob         REAL,
            bio_triggers        TEXT,
            bio_delta_mm        REAL,
            ml_rain             REAL,
            rule_rain           REAL,
            hybrid_rain_mm      REAL NOT NULL,
            risk_level          TEXT NOT NULL,
            confidence          REAL NOT NULL,
            recommendation      TEXT,
            feat_imp_bmkg       REAL,
            feat_imp_mangsa     REAL,
            feat_imp_bio        REAL,
            actual_rain_mm      REAL,
            actual_event        TEXT,
            bmkg_accuracy       REAL,
            wisdom_accuracy     REAL,
            hybrid_accuracy     REAL,
            ml_accuracy         REAL,
            validated           INTEGER DEFAULT 0,
            FOREIGN KEY (village_id) REFERENCES villages(id)
        );

        CREATE TABLE IF NOT EXISTS alert_logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id   INTEGER NOT NULL,
            village_name    TEXT NOT NULL,
            channel         TEXT NOT NULL,
            message         TEXT NOT NULL,
            risk_level      TEXT NOT NULL,
            sent_at         TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (prediction_id) REFERENCES predictions(id)
        );
        """)
        _seed_villages(conn)

def _seed_villages(conn):
    existing = conn.execute("SELECT COUNT(*) FROM villages").fetchone()[0]
    if existing > 0:
        return
    villages = [
        ("Desa Trucuk",         "Trucuk",    "Klaten",  "Jawa Tengah", -7.6298,  110.6049, "pranata_mangsa", "padi"),
        ("Desa Cikaret",        "Cibinong",  "Bogor",   "Jawa Barat",  -6.4876,  106.8456, "pranata_mangsa", "sayuran"),
        ("Gampong Blang Dalam", "Peusangan", "Bireuen", "Aceh",         5.2038,   96.7845, "seumur_bulan",   "padi"),
        ("Desa Sendangsari",    "Pajangan",  "Bantul",  "Yogyakarta",  -7.8912,  110.3321, "pranata_mangsa", "padi"),
    ]
    conn.executemany(
        "INSERT INTO villages (name,district,regency,province,latitude,longitude,wisdom_type,crop) VALUES (?,?,?,?,?,?,?,?)",
        villages
    )

# -------------------- Villages --------------------
def get_villages():
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM villages ORDER BY name").fetchall()]

def add_village(name, district, regency, province, lat, lon, wisdom_type, crop):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO villages (name,district,regency,province,latitude,longitude,wisdom_type,crop) VALUES (?,?,?,?,?,?,?,?)",
            (name, district, regency, province, lat, lon, wisdom_type, crop)
        )

# -------------------- Wisdoms --------------------
def add_wisdom(village_id, contributor_name, contributor_role, wisdom_type,
               indicator, desc_local, desc_id, trigger_code, predicted_event, lead_time):
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO wisdoms
            (village_id, contributor_name, contributor_role, wisdom_type, indicator,
             description_local, description_id, trigger_code, predicted_event, lead_time_days)
            VALUES (?,?,?,?,?,?,?,?,?,?)
        """, (village_id, contributor_name, contributor_role, wisdom_type, indicator,
              desc_local, desc_id, trigger_code, predicted_event, lead_time))

def get_wisdoms(village_id=None):
    with get_conn() as conn:
        if village_id:
            rows = conn.execute("SELECT * FROM wisdoms WHERE village_id=? ORDER BY created_at DESC", (village_id,)).fetchall()
        else:
            rows = conn.execute("""
                SELECT w.*, v.name as village_name FROM wisdoms w
                JOIN villages v ON w.village_id = v.id
                ORDER BY w.created_at DESC
            """).fetchall()
        return [dict(r) for r in rows]

def get_verified_biofisik_wisdoms():
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT *
            FROM wisdoms
            WHERE is_verified = 1
            AND wisdom_type IN ('biofisik', 'tanda_alam')
            AND indicator = 'rain'
        """).fetchall()

        return [dict(r) for r in rows]


def verify_wisdom(wisdom_id):
    with get_conn() as conn:
        conn.execute("UPDATE wisdoms SET is_verified=1 WHERE id=?", (wisdom_id,))

# -------------------- Predictions --------------------
def save_prediction(data: dict) -> int:
    fi = data.get("feature_importances", {})
    with get_conn() as conn:
        cur = conn.execute("""
            INSERT INTO predictions
            (village_id, village_name, prediction_date, target_date,
             bmkg_rain_mm, bmkg_desc, bmkg_temp_max, bmkg_humidity,
             mangsa_name, mangsa_prob, bio_triggers, bio_delta_mm,
             ml_rain, rule_rain,
             hybrid_rain_mm, risk_level, confidence, recommendation,
             feat_imp_bmkg, feat_imp_mangsa, feat_imp_bio)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            data["village_id"], data["village_name"],
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            data["target_date"],
            data["bmkg_rain_mm"], data["bmkg_desc"],
            data["bmkg_temp_max"], data["bmkg_humidity"],
            data["mangsa_name"], data["mangsa_prob"],
            ",".join(data.get("bio_triggers", [])),
            data["bio_delta_mm"],
            data.get("ml_rain"), data.get("rule_rain"),
            data["hybrid_rain_mm"], data["risk_level"],
            data["confidence"], data["recommendation"],
            fi.get("BMKG"), fi.get("Pranata Mangsa"), fi.get("Tanda Alam"),
        ))
        return cur.lastrowid

def get_predictions(village_id=None, limit=30):
    with get_conn() as conn:
        if village_id:
            rows = conn.execute(
                "SELECT * FROM predictions WHERE village_id=? ORDER BY prediction_date DESC LIMIT ?",
                (village_id, limit)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY prediction_date DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

def validate_prediction(pred_id, actual_rain, actual_event,
                        bmkg_rain, wisdom_rain, hybrid_rain, ml_rain=None):
    def acc(pred, actual):
        if pred is None or pred == 0:
            return None
        return round(max(0, 1 - abs(pred - actual) / max(pred, 1)), 3)

    with get_conn() as conn:
        conn.execute("""
            UPDATE predictions
            SET actual_rain_mm=?, actual_event=?,
                bmkg_accuracy=?, wisdom_accuracy=?,
                hybrid_accuracy=?, ml_accuracy=?,
                validated=1
            WHERE id=?
        """, (
            actual_rain, actual_event,
            acc(bmkg_rain, actual_rain),
            acc(wisdom_rain, actual_rain),
            acc(hybrid_rain, actual_rain),
            acc(ml_rain, actual_rain),
            pred_id,
        ))

def get_accuracy_stats(village_id=None):
    with get_conn() as conn:
        q = "SELECT * FROM predictions WHERE validated=1"
        args = ()
        if village_id:
            q += " AND village_id=?"
            args = (village_id,)
        rows = [dict(r) for r in conn.execute(q, args).fetchall()]
    if not rows:
        return None

    def avg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals) * 100, 1) if vals else 0

    return {
        "total":   len(rows),
        "hybrid":  avg("hybrid_accuracy"),
        "bmkg":    avg("bmkg_accuracy"),
        "wisdom":  avg("wisdom_accuracy"),
        "ml":      avg("ml_accuracy"),
        "rows":    rows,
    }

# -------------------- Alert Logs --------------------
def log_alert(prediction_id, village_name, channel, message, risk_level):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO alert_logs (prediction_id, village_name, channel, message, risk_level) VALUES (?,?,?,?,?)",
            (prediction_id, village_name, channel, message, risk_level)
        )

def get_alert_logs(limit=20):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM alert_logs ORDER BY sent_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]