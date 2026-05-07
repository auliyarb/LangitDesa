# 🌦️ LangitDesa — Full System (Gradio)

Sistem Peringatan Dini Iklim Hibrida berbasis AI yang mengintegrasikan:
- 🛰️ Data BMKG
- 📅 Pranata Mangsa (12 musim Jawa)
- 🌿 Tanda Alam / Biofisik (9 indikator)

## Cara Run

```bash
pip install -r requirements.txt
python app.py
```

Buka: **http://localhost:7860**

## Isi Sistem

| File | Fungsi |
|------|--------|
| `app.py` | UI Gradio — 5 tab |
| `engine.py` | Hybrid predictor, pranata mangsa, biofisik |
| `database.py` | SQLite — villages, wisdoms, predictions, alerts |
| `langitdesa.db` | Database lokal (dibuat otomatis) |

## 5 Tab

1. **Hybrid Predictor** — Input desa + tanda alam → hasil prediksi + rekomendasi + alert preview
2. **Wisdom Collector** — Input & simpan kearifan lokal dari tetua adat
3. **Accuracy Tracker** — Validasi prediksi + grafik akurasi AI vs BMKG vs Kearifan Lokal
4. **Alert System** — Log alert WhatsApp/SMS
5. **Desa** — Manajemen desa terdaftar
