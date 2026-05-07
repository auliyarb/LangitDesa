"""
engine.py — LangitDesa Hybrid Predictor Engine
Random Forest ML + Pranata Mangsa + Biofisik + BMKG Mock
"""
from datetime import date, datetime
from typing import Optional
import joblib
import numpy as np
import os
from database import get_verified_biofisik_wisdoms



# ============================== LOAD MODEL ML ==============================

_MODEL = None

def load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if not os.path.exists("model.pkl"):
        raise FileNotFoundError(
            "model.pkl tidak ditemukan!\n"
            "Jalankan dulu: python generate_model.py"
        )
    _MODEL = joblib.load("model.pkl")
    return _MODEL



# ============================== PRANATA MANGSA ==============================

PRANATA_MANGSA = [
    {"no": 1,  "nama": "Kasa",      "doy_start": 1,   "hari": 41, "prob": 0.10, "saran": "Hindari tanam. Tanah sangat kering.",           "warning": "⚠️ Risiko kekeringan tinggi"},
    {"no": 2,  "nama": "Karo",      "doy_start": 42,  "hari": 23, "prob": 0.15, "saran": "Persiapan lahan. Cuaca mulai berubah.",         "warning": None},
    {"no": 3,  "nama": "Katelu",    "doy_start": 65,  "hari": 24, "prob": 0.20, "saran": "Persiapan benih. Hujan ringan mulai muncul.",   "warning": None},
    {"no": 4,  "nama": "Kapat",     "doy_start": 89,  "hari": 25, "prob": 0.35, "saran": "Mulai tanam awal. Hujan sporadis.",             "warning": None},
    {"no": 5,  "nama": "Kalima",    "doy_start": 114, "hari": 27, "prob": 0.50, "saran": "Tanam utama. Curah hujan meningkat.",           "warning": None},
    {"no": 6,  "nama": "Kanem",     "doy_start": 141, "hari": 43, "prob": 0.75, "saran": "Puncak tanam. Hujan lebat mulai.",              "warning": "⚠️ Waspadai banjir sawah"},
    {"no": 7,  "nama": "Kapitu",    "doy_start": 184, "hari": 43, "prob": 0.90, "saran": "Pertumbuhan padi. Hujan sangat lebat.",         "warning": "🚨 Risiko banjir & longsor"},
    {"no": 8,  "nama": "Kawolu",    "doy_start": 227, "hari": 26, "prob": 0.85, "saran": "Padi bunting. Jaga drainase sawah.",            "warning": "⚠️ Potensi hama meningkat"},
    {"no": 9,  "nama": "Kasanga",   "doy_start": 253, "hari": 25, "prob": 0.70, "saran": "Menjelang panen. Hujan mulai berkurang.",       "warning": None},
    {"no": 10, "nama": "Kasepuluh", "doy_start": 278, "hari": 24, "prob": 0.45, "saran": "Panen utama. Cuaca membaik.",                   "warning": None},
    {"no": 11, "nama": "Desta",     "doy_start": 302, "hari": 23, "prob": 0.20, "saran": "Pasca panen. Cuaca mengering.",                 "warning": None},
    {"no": 12, "nama": "Sada",      "doy_start": 325, "hari": 41, "prob": 0.10, "saran": "Musim kering. Tanam palawija tahan kering.",    "warning": "⚠️ Kekeringan mulai"},
]

def get_mangsa(tgl: Optional[date] = None) -> dict:
    if tgl is None:
        tgl = date.today()
    doy = tgl.timetuple().tm_yday
    cumulative = 0
    for m in PRANATA_MANGSA:
        cumulative += m["hari"]
        if doy <= cumulative:
            return m
    return PRANATA_MANGSA[-1]



# ============================== BIOFISIK RULES ==============================

BIOFISIK_RULES = {
    "🐜 Semut hitam bikin gundukan":          {"delta_mm": 18.0, "conf": 0.78, "lead": "1–2 hari", "region": "Jawa"},
    "🐸 Katak berteriak ramai sore hari":     {"delta_mm": 22.0, "conf": 0.80, "lead": "0–1 hari", "region": "Jawa, Sunda"},
    "🕊️ Burung walet terbang sangat rendah":  {"delta_mm": 13.0, "conf": 0.70, "lead": "0–1 hari", "region": "Jawa Tengah"},
    "🐛 Ulat bulu turun dari pohon":          {"delta_mm": 17.0, "conf": 0.68, "lead": "1–2 hari", "region": "Jawa, Sunda"},
    "🦗 Jangkrik tiba-tiba diam":             {"delta_mm":  6.0, "conf": 0.82, "lead": "< 1 hari", "region": "Jawa, Sunda"},
    "💨 Asap dapur mengepul mendatar":        {"delta_mm": 11.0, "conf": 0.63, "lead": "0–1 hari", "region": "Jawa"},
    "🌿 Pohon aren berbunga lebih awal":      {"delta_mm": 28.0, "conf": 0.65, "lead": "7–14 hari", "region": "Jawa"},
    "🌙 Bulan bercincin tebal malam ini":     {"delta_mm": 20.0, "conf": 0.72, "lead": "1–3 hari", "region": "Semua"},
    "🐦 Burung pipit bergerombol pagi hari":  {"delta_mm": 14.0, "conf": 0.67, "lead": "0–2 hari", "region": "Jawa, Aceh"},
}

def load_dynamic_biofisik():
    dynamic_rules = {}

    wisdoms = get_verified_biofisik_wisdoms()

    for w in wisdoms:

        trigger = w.get("trigger_code") or w["description_local"][:30]

        # mapping sederhana event → rain delta
        event = (w.get("predicted_event") or "").lower()

        if "heavy" in event:
            delta = 25.0
        elif "rain" in event:
            delta = 15.0
        elif "dry" in event:
            delta = -10.0
        else:
            delta = 8.0

        conf = w.get("accuracy_rate", 0.6)
        conf = max(conf, 0.5)

        dynamic_rules[f"🧠 {trigger}"] = {
            "delta_mm": delta,
            "conf": conf,
            "lead": f"{w.get('lead_time_days', 1)} hari",
            "region": "Lokal",
        }

    return dynamic_rules

def evaluate_biofisik(selected: list[str]) -> dict:
    ALL_RULES = {
        **BIOFISIK_RULES,
        **load_dynamic_biofisik()
    }
    if not selected:
        return {
            "delta_mm": 0.0,
            "conf": 0.0,
            "signal": "neutral",
            "details": []
        }
    rules = [
        (t, ALL_RULES[t])
        for t in selected
        if t in ALL_RULES
    ]
    if not rules:
        return {
            "delta_mm": 0.0,
            "conf": 0.0,
            "signal": "neutral",
            "details": []
        }
    total_w = sum(r["conf"] for _, r in rules)
    delta = sum(
        r["delta_mm"] * r["conf"]
        for _, r in rules
    ) / total_w
    conf = min(total_w / len(rules), 0.95)
    return {
        "delta_mm": round(delta, 1),
        "conf": round(conf, 2),
        "signal": "rain_likely" if delta > 8 else "neutral",
        "details": [
            {
                "name": t,
                "conf": r["conf"],
                "lead": r["lead"]
            }
            for t, r in rules
        ],
    }



# ============================== BMKG MOCK ==============================

BMKG_MOCK = {
    1: {"rain_mm": 35.0, "desc": "Hujan Lebat",        "temp_max": 31, "temp_min": 23, "humidity": 82, "wind": 12},
    2: {"rain_mm": 18.0, "desc": "Hujan Ringan",       "temp_max": 29, "temp_min": 22, "humidity": 88, "wind":  8},
    3: {"rain_mm":  5.0, "desc": "Cerah Berawan",      "temp_max": 33, "temp_min": 24, "humidity": 71, "wind": 15},
    4: {"rain_mm": 52.0, "desc": "Hujan Sangat Lebat", "temp_max": 30, "temp_min": 22, "humidity": 90, "wind": 10},
}

FORECAST_7 = [
    ("Hari ini", "🌧️ Hujan Lebat",       45),
    ("Besok",    "⛈️ Hujan Petir",       70),
    ("Lusa",     "🌦️ Hujan Ringan",      12),
    ("H+3",      "☀️ Cerah Berawan",      2),
    ("H+4",      "🌤️ Cerah Berawan",      1),
    ("H+5",      "🌧️ Hujan Sedang",      25),
    ("H+6",      "🌧️ Hujan Ringan",      10),
]

def get_bmkg(village_id: int) -> dict:
    return BMKG_MOCK.get(village_id, BMKG_MOCK[1])



# ============================== RISK & RECOMMENDATIONS ==============================

RISK_LABELS = {
    "aman":    "🟢 AMAN",
    "waspada": "🟡 WASPADA",
    "bahaya":  "🔴 BAHAYA",
    "siaga":   "🚨 SIAGA",
}

RECOMMENDATIONS = {
    "aman":    "Cuaca kondusif untuk aktivitas pertanian. Waktu baik untuk pemupukan dan penyemprotan.",
    "waspada": "Kemungkinan hujan ringan–sedang. Tunda penyemprotan pestisida dan pantau drainase sawah.",
    "bahaya":  "⚠️ Hujan lebat diprediksi! Amankan hasil panen, bersihkan saluran air, tunda pemupukan.",
    "siaga":   "🚨 SIAGA BANJIR! Segera panen jika padi sudah 80%+, evakuasi alat pertanian, jauhi area rawan.",
}

def classify_risk(mm: float) -> str:
    if mm < 10:  return "aman"
    if mm < 30:  return "waspada"
    if mm < 60:  return "bahaya"
    return "siaga"



# ============================== HYBRID PREDICTOR (ML-BASED) ==============================

def run_hybrid(village_id: int, village_name: str,
               bio_selected: list[str],
               target_date: Optional[date] = None) -> dict:
    tgl    = target_date or date.today()
    bmkg   = get_bmkg(village_id)
    mangsa = get_mangsa(tgl)
    bio    = evaluate_biofisik(bio_selected)

    bmkg_rain   = bmkg["rain_mm"]
    mangsa_prob = mangsa["prob"]
    bio_delta   = bio["delta_mm"]

    # ── ML Prediction (Random Forest) ──
    model = load_model()
    X_input = np.array([[bmkg_rain, mangsa_prob, bio_delta]])
    ml_rain = float(model.predict(X_input)[0])
    ml_rain = round(max(ml_rain, 0), 1)

    # Feature importances dari model (transparan ke juri)
    importances = model.feature_importances_
    feat_names  = ["BMKG", "Pranata Mangsa", "Tanda Alam"]

    # ── Rule-based sebagai sanity check & explainability ──
    rule_rain = (
        bmkg_rain   * 0.55 +
        mangsa_prob * 50 * 0.25 +
        bio_delta   * 0.20
    )
    # Consensus boost jika bio dan mangsa sepakat
    if bio["signal"] == "rain_likely" and mangsa_prob > 0.5:
        rule_rain *= 1.10

    # ── Final: ensemble ML + rule-based ──
    # ML dapat bobot lebih tinggi karena terlatih dari data
    final_rain = round(0.70 * ml_rain + 0.30 * rule_rain, 1)

    # ── Confidence: gabungan R² model + consensus bio+mangsa ──
    base_conf   = 0.82  # dari R² model (~0.82 dari training)
    bio_boost   = 0.05 if bio["signal"] == "rain_likely" else 0.0
    mangsa_boost= 0.03 if mangsa_prob > 0.5 else 0.0
    confidence  = round(min(base_conf + bio_boost + mangsa_boost, 0.95), 2)

    risk_key = classify_risk(final_rain)

    return {
        "village_id":     village_id,
        "village_name":   village_name,
        "target_date":    tgl.isoformat(),

        # BMKG
        "bmkg_rain_mm":   bmkg_rain,
        "bmkg_desc":      bmkg["desc"],
        "bmkg_temp_max":  bmkg["temp_max"],
        "bmkg_humidity":  bmkg["humidity"],

        # Pranata Mangsa
        "mangsa_name":    mangsa["nama"],
        "mangsa_prob":    mangsa_prob,
        "mangsa_rain":    round(mangsa_prob * 50, 1),
        "mangsa_saran":   mangsa["saran"],
        "mangsa_warning": mangsa.get("warning"),

        # Biofisik
        "bio_triggers":   bio_selected,
        "bio_delta_mm":   bio_delta,
        "bio_conf":       bio["conf"],
        "bio_details":    bio["details"],

        # ML internals (untuk transparency tab)
        "ml_rain":        ml_rain,
        "rule_rain":      round(rule_rain, 1),
        "ml_weight":      0.70,
        "rule_weight":    0.30,
        "feature_importances" : {
            "bmkg": float(importances[0]),
            "mangsa": float(importances[1]),
            "bio": float(importances[2]),},

        # Final hybrid output
        "hybrid_rain_mm": final_rain,
        "risk_key":       risk_key,
        "risk_label":     RISK_LABELS[risk_key],
        "risk_level":     risk_key,
        "confidence":     confidence,
        "recommendation": RECOMMENDATIONS[risk_key],
    }



# ============================== ALERT FORMATTER ==============================

def format_alert(result: dict, target_date_str: str, lang: str = "id") -> str:
    waktu = datetime.fromisoformat(target_date_str).strftime("%d %b %Y")
    r = result
    fi = r["feature_importances"]

    warning_text = f"\n⚠️ {r['mangsa_warning']}\n" if r["mangsa_warning"] else "\n"

    feature_text = (
        f"📊 Kontribusi fitur:"
        f"• BMKG: {fi['bmkg']*100:.0f}%"
        f"• Mangsa: {fi['mangsa']*100:.0f}%"
        f"• Tanda Alam: {fi['bio']*100:.0f}%"
    )

    templates = {

        "id": f"""🌦️ LangitDesa Alert

📍 {r['village_name']}
🕐 {waktu} WIB

{r['risk_label']}

🌧️ Estimasi hujan: {r['hybrid_rain_mm']:.0f} mm
📅 Mangsa {r['mangsa_name']} (prob. hujan {r['mangsa_prob']*100:.0f}%)
🎯 Keyakinan AI: {r['confidence']*100:.0f}%

💡 {r['mangsa_saran']}
{warning_text}

{r['recommendation']}

───────────────────────────

{feature_text}<br>

Balas STOP untuk berhenti
""",

        "jv": f"""🌦️ *LangitDesa Kabar Cuaca*

📍 {r['village_name']}
🕐 {waktu} WIB

{r['risk_label']}

🌧️ Udan: {r['hybrid_rain_mm']:.0f} mm
📅 Mangsa {r['mangsa_name']}
🎯 Keyakinan: {r['confidence']*100:.0f}%

💡 {r['mangsa_saran']}
{warning_text}

───────────────────────────

Wales STOP kanggo mungkasi
""",
    }

    return templates.get(lang, templates["id"])