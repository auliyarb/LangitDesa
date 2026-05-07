"""
app.py — LangitDesa Full System (ML Edition)
Jalankan:
  1. python generate_model.py   <- sekali saja
  2. python app.py
"""
import gradio as gr
from datetime import date, datetime
import pandas as pd
import numpy as np

from database import (
    init_db, get_villages, add_village,
    add_wisdom, get_wisdoms, get_verified_biofisik_wisdoms, verify_wisdom,
    save_prediction, get_predictions, validate_prediction,
    get_accuracy_stats, log_alert, get_alert_logs,
)
from engine import (
    run_hybrid, format_alert,
    BIOFISIK_RULES, FORECAST_7, get_mangsa, load_model,
)

init_db()



# ============================== HELPERS ==============================

def village_choices():
    return {f"{v['name']} ({v['regency']}, {v['province']})": v["id"] for v in get_villages()}

def village_dropdown_list():
    return list(village_choices().keys())

def get_vid(label):
    return village_choices().get(label, 1)

def get_vname(label):
    return label.split(" (")[0]

def get_all_bio_choices():
    choices = list(BIOFISIK_RULES.keys())
    wisdoms = get_verified_biofisik_wisdoms()
    for w in wisdoms:
        trigger = w.get("trigger_code") or w["description_local"][:30]
        choices.append(f"🧠 {trigger}")
    return choices

def verify_latest_wisdom():
    rows = get_wisdoms()
    if not rows:
        return "❌ Tidak ada wisdom"
    latest = rows[0]
    verify_wisdom(latest["id"])
    return f"✅ Wisdom ID {latest['id']} berhasil diverifikasi"


# ============================== MODULE 1: HYBRID PREDICTOR ==============================


def do_predict(village_label, bio_selected, target_date_str, lang):
    vid   = get_vid(village_label)
    vname = get_vname(village_label)
    tgl   = date.fromisoformat(target_date_str) if target_date_str else date.today()
    bio   = bio_selected or []

    result = run_hybrid(vid, vname, bio, tgl)
    fi     = result["feature_importances"]

    # ---------- Tab 1: Ringkasan ----------
    summary = f"""## {result['risk_label']} — Estimasi **{result['hybrid_rain_mm']} mm**

| Sumber Data | Nilai | Keterangan |
|---|---|---|
| 🛰️ BMKG | {result['bmkg_rain_mm']} mm | Data prakiraan wilayah |
| 📅 Pranata Mangsa ({result['mangsa_name']}) | prob. {result['mangsa_prob']*100:.0f}% | Kearifan musiman Jawa |
| 🌿 Tanda Alam | {len(bio)} sinyal (+{result['bio_delta_mm']} mm) | Laporan biofisik hari ini |
| 🌲 **Random Forest (ML)** | **{result['ml_rain']} mm** | Output model, bobot 70% |
| 📐 Rule-based | {result['rule_rain']} mm | Sanity check, bobot 30% |
| ⚡ **Hybrid Final** | **{result['hybrid_rain_mm']} mm** | Prediksi akhir LangitDesa |

**Tingkat Keyakinan AI: {result['confidence']*100:.0f}%**
{"✅ Consensus boost aktif: Biofisik + Pranata Mangsa sepakat → akurasi meningkat" if result['bio_delta_mm'] > 8 and result['mangsa_prob'] > 0.5 else ""}

---
### 🛰️ Kondisi BMKG Saat Ini
| Parameter | Nilai |
|---|---|
| ☁️ Kondisi | {result['bmkg_desc']} |
| 🌡️ Suhu Maks | {result['bmkg_temp_max']}°C |
| 💧 Kelembaban | {result['bmkg_humidity']}% |
"""

    # ---------- Tab 2: Kearifan Lokal ----------
    local = f"""## 📅 Pranata Mangsa: **{result['mangsa_name']}**

> Probabilitas hujan bulan ini: **{result['mangsa_prob']*100:.0f}%**
> Estimasi curah hujan dari mangsa: **{result['mangsa_rain']} mm**

💡 Saran tanam: _{result['mangsa_saran']}_

{result['mangsa_warning'] or '✅ Tidak ada peringatan khusus untuk mangsa ini.'}

---
### 🌿 Tanda Alam yang Dilaporkan ({len(bio)} tanda aktif)
"""
    if bio:
        for d in result["bio_details"]:
            local += f"\n- **{d['name']}**\n  - Tingkat kepercayaan: {d['conf']*100:.0f}%\n  - Prediksi terjadi: {d['lead']}\n"
    else:
        local += "\n_Belum ada tanda alam dipilih. Centang tanda alam yang Anda amati di panel kiri untuk meningkatkan akurasi prediksi._"

    local += f"""

---
### 🗓️ Prakiraan 7 Hari ke Depan (BMKG)

| Hari | Kondisi | Estimasi Hujan |
|---|---|---|
"""
    for hari, kondisi, mm in FORECAST_7:
        bar = "█" * min(int(mm / 5), 15)
        local += f"| {hari} | {kondisi} | {mm} mm {bar} |\n"

    # ---------- Tab 3: ML Transparency ----------
    fi_bmkg   = fi.get('BMKG', 0)
    fi_mangsa = fi.get('Pranata Mangsa', 0)
    fi_bio    = fi.get('Tanda Alam', 0)

    ml_tab = f"""## 🤖 Transparansi Model Machine Learning

### Arsitektur Model
| Parameter | Nilai |
|---|---|
| Algoritma | Random Forest Regressor |
| Jumlah Pohon | 200 estimators |
| Data Training | 1.000 sampel historis |
| Fitur Input | 3 variabel |
| Target Output | Curah hujan aktual (mm) |

---
### 📊 Feature Importance — Seberapa Penting Tiap Sumber?

| Fitur | Importance | Bobot Visual |
|---|---|---|
| 🛰️ BMKG (bmkg_rain) | **{fi_bmkg*100:.1f}%** | {"█" * int(fi_bmkg * 40)} |
| 📅 Pranata Mangsa (mangsa_prob) | **{fi_mangsa*100:.1f}%** | {"█" * int(fi_mangsa * 40)} |
| 🌿 Tanda Alam (bio_delta) | **{fi_bio*100:.1f}%** | {"█" * int(fi_bio * 40)} |

> Feature importance menunjukkan kontribusi relatif tiap fitur dalam keputusan model.

---
### 🔢 Proses Prediksi Step-by-Step

**Step 1 — Persiapan fitur input:**
```
bmkg_rain    = {result['bmkg_rain_mm']} mm      <- dari mock BMKG (real: API BMKG)
mangsa_prob  = {result['mangsa_prob']}            <- dari Pranata Mangsa {result['mangsa_name']}
bio_delta    = {result['bio_delta_mm']} mm       <- dari {len(bio)} tanda alam dipilih
```

**Step 2 — Prediksi Random Forest:**
```
X = [[{result['bmkg_rain_mm']}, {result['mangsa_prob']}, {result['bio_delta_mm']}]]
y_pred = model.predict(X)
ml_rain = {result['ml_rain']} mm
```

**Step 3 — Rule-based sanity check:**
```
rule_rain = (bmkg x 0.55) + (mangsa_prob x 50 x 0.25) + (bio_delta x 0.20)
          = {result['rule_rain']} mm
```

**Step 4 — Ensemble final:**
```
hybrid_rain = (0.70 x ml_rain) + (0.30 x rule_rain)
            = (0.70 x {result['ml_rain']}) + (0.30 x {result['rule_rain']})
            = {result['hybrid_rain_mm']} mm
```

**Step 5 — Klasifikasi risiko:**
```
{result['hybrid_rain_mm']} mm -> {result['risk_label']}
Skala: < 10 = AMAN | 10-30 = WASPADA | 30-60 = BAHAYA | > 60 = SIAGA
```

---
### 🧠 Mengapa Hybrid ML + Rule-based?

| Pendekatan | Keunggulan | Kelemahan |
|---|---|---|
| ML saja | Akurat jika data banyak | Sulit dijelaskan ke petani |
| Rule-based saja | Transparan | Tidak adaptif terhadap data |
| **Hybrid (LangitDesa)** | **Akurat + explainable** | **Terbaik untuk konteks ini** |
"""

    # ---------- Tab 4: Rekomendasi ----------
    aksi_map = {
        "aman": [
            "✅ Cuaca kondusif — lanjutkan aktivitas pertanian normal",
            "💊 Waktu ideal untuk pemupukan dan penyemprotan pestisida",
            "🚿 Pertimbangkan irigasi jika tanah mulai kering",
            "🔧 Manfaatkan cuaca baik untuk perbaikan saluran irigasi",
        ],
        "waspada": [
            "🌂 Bawa jas hujan dan pelindung saat ke sawah",
            "⏸️ Tunda penyemprotan pestisida minimal 2 hari ke depan",
            "🔍 Periksa kondisi drainase dan saluran air sawah",
            "👀 Pantau kondisi lahan setiap 6 jam",
        ],
        "bahaya": [
            "🌾 Percepat proses panen jika padi sudah 80%+ matang",
            "🚿 Bersihkan dan perbesar saluran air di sekitar sawah segera",
            "❌ Tunda semua pemupukan minimal 3 hari ke depan",
            "📞 Koordinasi dengan kelompok tani dan penyuluh setempat",
            "🔧 Siapkan pompa air untuk antisipasi genangan",
        ],
        "siaga": [
            "🚨 PRIORITAS: Panen segera jika padi sudah bisa dipanen",
            "📦 Pindahkan semua alat pertanian ke tempat tinggi & aman",
            "🚧 Jauhi area sawah yang rawan banjir dan longsor",
            "📱 Hubungi BPBD / Kelurahan / Dinas Pertanian setempat",
            "🏠 Siapkan jalur evakuasi dan koordinasi dengan warga sekitar",
        ],
    }

    rekom = f"""## 💡 Rekomendasi Tindakan — {result['risk_label']}

> Berdasarkan prediksi curah hujan **{result['hybrid_rain_mm']} mm** dengan keyakinan **{result['confidence']*100:.0f}%**

"""
    for aksi in aksi_map[result["risk_key"]]:
        rekom += f"- {aksi}\n"

    rekom += f"""
---
### 📅 Saran Tanam — Pranata Mangsa {result['mangsa_name']}
_{result['mangsa_saran']}_

{result['mangsa_warning'] or ''}

---
> _{result['recommendation']}_
"""

    # ---------- Tab 5: Alert Preview ----------
    if target_date_str is not None:
        target_date_str = str(target_date_str)
    else:
        target_date_str = datetime.today().strftime("%Y-%m-%d")
    
    alert_msg = format_alert(result, target_date_str, lang=lang)

    # Save to DB
    pred_id = save_prediction(result)
    log_alert(pred_id, vname, "preview", alert_msg, result["risk_key"])

    return summary, local, ml_tab, rekom, alert_msg, f"✅ Prediksi disimpan ke database (ID: {pred_id})"



# ============================== MODULE 2: WISDOM COLLECTOR ==============================


def submit_wisdom(village_label, contributor_name, contributor_role,
                  wisdom_type, indicator, desc_local, desc_id,
                  trigger_code, predicted_event, lead_time):
    if not all([village_label, contributor_name, desc_local]):
        return "❌ Mohon isi minimal: desa, nama kontributor, dan deskripsi.", get_wisdom_table()
    vid = get_vid(village_label)
    add_wisdom(
        village_id=vid,
        contributor_name=contributor_name,
        contributor_role=contributor_role,
        wisdom_type=wisdom_type,
        indicator=indicator,
        desc_local=desc_local,
        desc_id=desc_id or desc_local,
        trigger_code=trigger_code,
        predicted_event=predicted_event,
        lead_time=int(lead_time) if lead_time else 0,
    )
    return f"✅ Kearifan lokal dari **{contributor_name}** berhasil disimpan!", get_wisdom_table()

def get_wisdom_table():
    rows = get_wisdoms()
    if not rows:
        return pd.DataFrame(columns=["Desa", "Kontributor", "Role", "Tipe", "Deskripsi", "Akurasi", "Terverifikasi"])
    return pd.DataFrame([{
        "Desa":          r.get("village_name", "—"),
        "Kontributor":   r["contributor_name"],
        "Role":          r["contributor_role"],
        "Tipe":          r["wisdom_type"],
        "Deskripsi":     r["description_local"][:70] + "..." if len(r["description_local"]) > 70 else r["description_local"],
        "Akurasi":       f"{r['accuracy_rate']*100:.0f}%" if r["accuracy_rate"] else "Belum tervalidasi",
        "Terverifikasi": "✅ Ya" if r["is_verified"] else "⏳ Menunggu",
    } for r in rows])

def refresh_wisdom_table():
    return get_wisdom_table()



# ============================== MODULE 3: ACCURACY TRACKER ==============================


def get_pred_choices():
    preds = get_predictions(limit=50)
    return {
        f"[ID {p['id']}] {p['village_name']} — {p['prediction_date'][:10]} | {p['hybrid_rain_mm']} mm | {p['risk_level'].upper()}": p
        for p in preds if not p["validated"]
    }

def submit_validation(pred_label, actual_rain, actual_event):
    choices = get_pred_choices()
    if not pred_label or pred_label not in choices:
        return (
            "❌ Pilih prediksi yang valid dari dropdown.",
            get_tracker_table(),
            get_accuracy_chart(),
            list(get_pred_choices().keys()),
            get_stats_summary(),
        )
    p = choices[pred_label]
    validate_prediction(
        pred_id=p["id"],
        actual_rain=float(actual_rain),
        actual_event=actual_event,
        bmkg_rain=p["bmkg_rain_mm"],
        wisdom_rain=(p["bmkg_rain_mm"] * p["mangsa_prob"] if p.get("mangsa_prob") is not None else None),
        hybrid_rain=p["hybrid_rain_mm"],
        ml_rain=p.get("ml_rain_mm"),
    )
    return (
        f"✅ Validasi berhasil disimpan untuk prediksi ID {p['id']}!",
        get_tracker_table(),
        get_accuracy_chart(),
        list(get_pred_choices().keys()),
        get_stats_summary(),
    )

def get_tracker_table():
    preds = get_predictions(limit=30)
    if not preds:
        return pd.DataFrame()
    return pd.DataFrame([{
        "ID":             p["id"],
        "Desa":           p["village_name"],
        "Tanggal":        p["prediction_date"][:10],
        "Risk":           p["risk_level"].upper(),
        "ML (mm)":        p.get("ml_rain_mm") or "—",
        "Hybrid (mm)":    p["hybrid_rain_mm"],
        "Aktual (mm)":    p["actual_rain_mm"] if p["actual_rain_mm"] is not None else "—",
        "Akurasi ML":     f"{p['ml_accuracy']*100:.0f}%"      if p.get("ml_accuracy")     else "—",
        "Akurasi Hybrid": f"{p['hybrid_accuracy']*100:.0f}%"  if p.get("hybrid_accuracy") else "—",
        "Akurasi BMKG":   f"{p['bmkg_accuracy']*100:.0f}%"    if p.get("bmkg_accuracy")   else "—",
        "Akurasi Lokal":  f"{p['wisdom_accuracy']*100:.0f}%"  if p.get("wisdom_accuracy") else "—",
        "Status":         "✅ Tervalidasi" if p["validated"] else "⏳ Menunggu",
    } for p in preds])

def get_accuracy_chart():
    stats = get_accuracy_stats()
    if not stats or stats["total"] == 0:
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#f8fafc")

    # ── Bar chart: 4 sistem ──
    labels = [
        "🤖 Hybrid AI\n(LangitDesa)",
        "🌲 ML saja\n(Random Forest)",
        "🛰️ BMKG\nSaja",
        "📅 Kearifan\nLokal Saja",
    ]
    values = [stats["hybrid"], stats["ml"], stats["bmkg"], stats["wisdom"]]
    colors = ["#0F6E56", "#6366f1", "#3b82f6", "#f59e0b"]

    bars = axes[0].bar(labels, values, color=colors, width=0.5,
                       edgecolor="white", linewidth=1.5)
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Akurasi (%)", fontsize=11)
    axes[0].set_title(
        f"Perbandingan Akurasi Sistem\n({stats['total']} prediksi tervalidasi)",
        fontweight="bold", fontsize=12,
    )
    axes[0].set_facecolor("#f8fafc")
    axes[0].spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{val}%", ha="center", fontweight="bold", fontsize=11,
        )

    # ---------- Scatter: prediksi vs aktual ----------
    rows = [r for r in stats["rows"] if r.get("actual_rain_mm") is not None]
    if rows:
        hyb = [r["hybrid_rain_mm"]                           for r in rows]
        act = [r["actual_rain_mm"]                            for r in rows]
        ml  = [r.get("ml_rain_mm") or r["hybrid_rain_mm"]    for r in rows]
        max_val = max(max(hyb + act + ml), 10)

        axes[1].scatter(act, ml,  c="#6366f1", alpha=0.55, s=55,
                        label="ML saja (RF)", edgecolors="white", linewidths=0.5)
        axes[1].scatter(act, hyb, c="#0F6E56", alpha=0.75, s=65,
                        label="Hybrid AI",    edgecolors="white", linewidths=0.5)
        axes[1].plot([0, max_val], [0, max_val], "r--", alpha=0.45, label="Ideal (y=x)")
        axes[1].set_xlabel("Curah Hujan Aktual (mm)", fontsize=11)
        axes[1].set_ylabel("Curah Hujan Prediksi (mm)", fontsize=11)
        axes[1].set_title("Prediksi vs Aktual", fontweight="bold", fontsize=12)
        axes[1].legend(fontsize=9)
        axes[1].set_facecolor("#f8fafc")
        axes[1].spines[["top", "right"]].set_visible(False)
    else:
        axes[1].text(0.5, 0.5, "Belum ada data\ntervalidasi",
                     ha="center", va="center", transform=axes[1].transAxes,
                     fontsize=13, color="#94a3b8")
        axes[1].set_facecolor("#f8fafc")

    plt.tight_layout(pad=2.0)
    return fig

def get_stats_summary():
    stats = get_accuracy_stats()
    if not stats or stats["total"] == 0:
        return """### 📊 Belum Ada Data Tervalidasi

Langkah:
1. Jalankan prediksi di tab **🤖 Hybrid Predictor**
2. Kembali ke tab ini
3. Pilih prediksi dari dropdown
4. Isi curah hujan aktual yang terjadi
5. Klik **Simpan Validasi**
"""
    winner = max(
        [
            ("Hybrid AI",      stats["hybrid"]),
            ("ML (RF)",        stats["ml"]),
            ("BMKG",           stats["bmkg"]),
            ("Kearifan Lokal", stats["wisdom"]),
        ],
        key=lambda x: x[1],
    )
    return f"""### Ringkasan Akurasi ({stats['total']} prediksi tervalidasi)

| Sistem | Akurasi |
|---|---|
| Hybrid AI (LangitDesa) | **{stats['hybrid']}%** |
| ML saja (Random Forest) | {stats['ml']}% |
| BMKG Saja | {stats['bmkg']}% |
| Kearifan Lokal Saja | {stats['wisdom']}% |

**Sistem terbaik saat ini: {winner[0]} ({winner[1]}%)**

> Akurasi dihitung: `1 - |prediksi - aktual| / prediksi`
"""

def refresh_tracker():
    return (
        get_tracker_table(),
        get_accuracy_chart(),
        list(get_pred_choices().keys()),
        get_stats_summary(),
    )

def refresh_pred_dropdown():
    return gr.Dropdown(
        choices=list(get_pred_choices().keys())
    )

def refresh_village_dropdown():
    choices = village_dropdown_list()
    return gr.Dropdown(
        choices=choices,
        value=choices[0] if choices else None
    )


# ============================== GRADIO UI ==============================


THEME = gr.themes.Soft(
    primary_hue="green",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
)

with gr.Blocks(title="🌦️ LangitDesa") as demo:

    gr.HTML("""
    <div class="header">
        <h1>🌦️ LangitDesa</h1>
        <h3>
            Kecerdasan Iklim Hibrida &nbsp;·&nbsp;
            Machine Learning + Pranata Mangsa + Tanda Alam &nbsp;·&nbsp;
        </h3>
    </div>
    """)

    with gr.Tabs():

        
        # ---------- TAB 1 — HYBRID PREDICTOR ----------
        
        with gr.Tab("Hybrid Predictor"):
            with gr.Row():

                with gr.Column(scale=1, min_width=300):
                    gr.Markdown("###")
                    pred_village = gr.Dropdown(
                        choices=village_dropdown_list(),
                        value=village_dropdown_list()[0] if village_dropdown_list() else None,
                        label="📍 Pilih Desa",
                    )
                    pred_date = gr.DateTime(
                        label="📅 Tanggal Prediksi",
                        include_time=False,
                        type="string"
                    )
                    pred_lang = gr.Radio(
                        choices=[("🇮🇩 Indonesia", "id"), ("🏝️ Jawa (Ngoko)", "jv")],
                        value="id",
                        label="🗣️ Bahasa Alert",
                    )
                    pred_bio = gr.CheckboxGroup(
                        choices=get_all_bio_choices(),
                        label="🌿 Tanda Alam Hari Ini",
                        info="Centang semua yang Anda lihat. Makin banyak = input ML makin kaya.",
                    )
                    gr.Markdown("---")
                    pred_btn    = gr.Button("Jalankan Prediksi ML + Hybrid", variant="primary", size="lg")
                    pred_status = gr.Markdown()

                with gr.Column(scale=2):
                    gr.Markdown("### Hasil Prediksi")
                    with gr.Tabs():
                        with gr.Tab("Main Dashboard"):
                            out_summary = gr.Markdown()
                        with gr.Tab("Kearifan Lokal"):
                            out_local = gr.Markdown()
                        with gr.Tab("ML Transparency"):
                            out_ml = gr.Markdown()
                        with gr.Tab("Rekomendasi"):
                            out_rekom = gr.Markdown()
                        with gr.Tab("Preview Alert"):
                            out_alert = gr.Textbox(
                                label="Pesan yang akan dikirim ke HP petani",
                                lines=22,
                                max_lines=30,
                                interactive=False,
                            )

            pred_btn.click(
                fn=do_predict,
                inputs=[pred_village, pred_bio, pred_date, pred_lang],
                outputs=[out_summary, out_local, out_ml, out_rekom, out_alert, pred_status],
            )

        
        # ---------- TAB 2 — WISDOM COLLECTOR ----------
        
        with gr.Tab("Wisdom Collector"):
            gr.Markdown()
            
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    gr.Markdown("#### Input Pengetahuan Baru")
                    w_village    = gr.Dropdown(choices=village_dropdown_list(), label="📍 Desa Asal Kearifan")
                    w_name       = gr.Textbox(label="👤 Nama Kontributor", placeholder="Mbah Wiryo Suwito")
                    w_role       = gr.Dropdown(
                        choices=["Tetua Adat", "Petani Senior", "Penyuluh Pertanian", "Peneliti", "Warga"],
                        label="🎭 Peran / Jabatan", value="Tetua Adat",
                    )
                    w_type       = gr.Dropdown(
                        choices=["pranata_mangsa", "wariga", "seumur_bulan", "biofisik", "pola_angin", "tanda_alam"],
                        label="📂 Jenis Kearifan Lokal", value="biofisik",
                    )
                    w_indicator  = gr.Dropdown(
                        choices=["rain", "dry", "wind", "flood_risk", "planting_time", "pest"],
                        label="🎯 Indikator yang Diprediksi", value="rain",
                    )
                    w_desc_local = gr.Textbox(
                        label="📝 Deskripsi (bahasa lokal/asli)",
                        placeholder="Yen semut ireng padha gawe gunungan, sesuk mesthi udan gedhe...",
                        lines=4,
                    )
                    w_desc_id    = gr.Textbox(
                        label="🇮🇩 Terjemahan Bahasa Indonesia (opsional)", lines=3,
                    )
                    w_trigger    = gr.Textbox(label="⚡ Kode Trigger", placeholder="ant_mound_building")
                    w_event      = gr.Textbox(label="🌧️ Kejadian yang Diprediksi", placeholder="heavy_rain")
                    w_lead       = gr.Number(label="⏱️ Hari ke Depan", value=1, minimum=0, maximum=30)
                    gr.Markdown("---")
                    w_btn        = gr.Button("💾 Simpan Kearifan Lokal", variant="primary")
                    w_status     = gr.Markdown()

                    # VERIFY
                    verify_btn = gr.Button(
                        "✅ Verify Latest Wisdom")
                    verify_status = gr.Markdown()

                with gr.Column(scale=2):
                    gr.Markdown("#### Database Kearifan Lokal Tersimpan")
                    w_table   = gr.Dataframe(value=get_wisdom_table(), interactive=False, wrap=True)
                    w_refresh = gr.Button("🔄 Refresh Tabel", size="sm")

            w_btn.click(
                fn=submit_wisdom,
                inputs=[w_village, w_name, w_role, w_type, w_indicator,
                        w_desc_local, w_desc_id, w_trigger, w_event, w_lead],
                outputs=[w_status, w_table],
            )
            w_refresh.click(fn=refresh_wisdom_table, outputs=[w_table])

            # VERIFY ACTION
            def verify_latest_wisdom():
                rows = get_wisdoms()

                if not rows:
                    return (
                        "❌ Tidak ada wisdom untuk diverifikasi.",
                        get_wisdom_table()
                    )

                latest_id = rows[0]["id"]

                from database import verify_wisdom
                verify_wisdom(latest_id)

                return (
                    f"✅ Wisdom ID {latest_id} berhasil diverifikasi!",
                    get_wisdom_table()
                )

            verify_btn.click(
                fn=verify_latest_wisdom,
                outputs=[verify_status, w_table]
            )

        
        # ---------- TAB 3 — ACCURACY TRACKER ----------
        
        with gr.Tab("Accuracy Tracker"):
            gr.Markdown("""""")
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    gr.Markdown("#### Input Kondisi Aktual")
                    val_pred = gr.Dropdown(
                        choices=list(get_pred_choices().keys()),
                        label="🔍 Pilih Prediksi yang Ingin Divalidasi",
                        allow_custom_value=False
                    )
                    val_rain  = gr.Number(label="🌧️ Curah Hujan Aktual (mm)", value=0.0, minimum=0)
                    val_event = gr.Dropdown(
                        choices=["rain", "heavy_rain", "very_heavy_rain", "dry", "flood", "wind", "normal"],
                        label="📋 Kejadian Cuaca Aktual", value="rain",
                    )
                    gr.Markdown("---")
                    val_btn     = gr.Button("✅ Simpan Validasi", variant="primary")
                    val_status  = gr.Markdown()
                    val_refresh = gr.Button("🔄 Refresh Semua Data", size="sm")
                    gr.Markdown("---")
                    stats_md    = gr.Markdown(value=get_stats_summary())

                with gr.Column(scale=2):
                    tracker_chart = gr.Plot(
                        label="Grafik Akurasi & Scatter Prediksi vs Aktual",
                        value=get_accuracy_chart(),
                    )
                    tracker_table = gr.Dataframe(
                        value=get_tracker_table(),
                        interactive=False,
                        label="📋 Riwayat Prediksi (30 terbaru)",
                        wrap=True,
                    )

            val_btn.click(
                fn=submit_validation,
                inputs=[val_pred, val_rain, val_event],
                outputs=[val_status, tracker_table, tracker_chart, val_pred, stats_md],
            )
            val_refresh.click(
                fn=refresh_tracker,
                outputs=[tracker_table, tracker_chart, val_pred, stats_md],
            )

        
        # ---------- TAB 4 — ALERT SYSTEM ----------
        
        with gr.Tab("Alert System"):
            gr.Markdown("""
#### Threshold Pengiriman

| Risk Level | WhatsApp | SMS |
|---|---|---|
| 🟢 AMAN | ❌ | ❌ |
| 🟡 WASPADA | ✅ | ❌ |
| 🔴 BAHAYA | ✅ | ✅ |
| 🚨 SIAGA | ✅ | ✅ |
---
""")
            with gr.Column(scale=2):
                gr.Markdown("#### Log Alert Terkirim")
                alert_table   = gr.Dataframe(
                    value=pd.DataFrame(get_alert_logs(limit=20)),
                    interactive=False, wrap=True,
                )
                alert_refresh = gr.Button("🔄 Refresh Log", size="sm")

            alert_refresh.click(
                fn=lambda: pd.DataFrame(get_alert_logs(limit=20)),
                outputs=[alert_table],
            )

        
        # ---------- TAB 5 — MANAJEMEN DESA ----------
        
        with gr.Tab("Daftar Desa"):
            gr.Markdown("### Manajemen Data Desa Terdaftar")
            with gr.Row():
                with gr.Column(scale=1, min_width=280):
                    gr.Markdown("#### ➕ Tambah Desa Baru")
                    vd_name     = gr.Textbox(label="Nama Desa",   placeholder="Desa Sukamaju")
                    vd_district = gr.Textbox(label="Kecamatan",   placeholder="Kecamatan Makmur")
                    vd_regency  = gr.Textbox(label="Kabupaten",   placeholder="Kabupaten Sejahtera")
                    vd_province = gr.Textbox(label="Provinsi",    placeholder="Jawa Tengah")
                    vd_lat      = gr.Number(label="Latitude",  value=-7.0, precision=4)
                    vd_lon      = gr.Number(label="Longitude", value=110.0, precision=4)
                    vd_wisdom   = gr.Dropdown(
                        choices=["pranata_mangsa", "wariga", "seumur_bulan"],
                        label="Sistem Kearifan Lokal Dominan", value="pranata_mangsa",
                    )
                    vd_crop     = gr.Textbox(label="Tanaman Utama", value="padi")
                    gr.Markdown("---")
                    vd_btn    = gr.Button("Simpan Desa", variant="primary")
                    vd_status = gr.Markdown()

                with gr.Column(scale=2):
                    gr.Markdown("#### 📋 Daftar Desa Terdaftar")
                    vd_table = gr.Dataframe(value=pd.DataFrame(get_villages()), interactive=False)

            def save_village_fn(name, district, regency, province, lat, lon, wt, crop):
                if not all([name, district, regency, province]):
                    return "❌ Isi semua field wajib.", pd.DataFrame(get_villages()), gr.update()

                add_village(name, district, regency, province, lat, lon, wt, crop)

                choices = village_dropdown_list()

                return (
                    f"✅ Desa {name} berhasil ditambahkan!",
                    pd.DataFrame(get_villages()),
                    gr.Dropdown(
                        choices=choices,
                        value=choices[-1]
                    )
                )

            vd_btn.click(
                fn=save_village_fn,
                inputs=[vd_name, vd_district, vd_regency, vd_province,
                        vd_lat, vd_lon, vd_wisdom, vd_crop],
                outputs=[vd_status, vd_table, pred_village],
            ).then(
                fn=refresh_village_dropdown,
                outputs=[pred_village, w_village, val_pred])

    gr.HTML("""
    <div style="text-align:center; padding:1.25rem 0 0.5rem; color:#94a3b8;
                font-size:0.8rem; margin-top:1rem; border-top: 1px solid #e2e8f0;">
        LangitDesa &nbsp;·&nbsp; Institut Teknologi Bandung &nbsp;·&nbsp;
        Random Forest ML + Pranata Mangsa + Biofisik &nbsp;·&nbsp;
        Data tersimpan di <code>langitdesa.db</code>
    </div>
    """)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=THEME,
        css="""...""")