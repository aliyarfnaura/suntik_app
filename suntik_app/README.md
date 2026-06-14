# 💉 Aplikasi Klasifikasi Jarum Suntik

Aplikasi demo prediksi klasifikasi ukuran jarum suntik menggunakan
**Model 3 (MobileNetV2 + Random Forest)** berbasis Streamlit.

---

## 📁 Struktur Folder

```
suntik_app/
├── app.py                  ← aplikasi utama Streamlit
├── requirements.txt        ← daftar library
├── README.md               ← panduan ini
└── models/                 ← ⚠️ BUAT FOLDER INI & ISI DENGAN FILE MODEL
    ├── model2_mobilenetv2_best.h5         ← dari Google Drive
    ├── model3_rf_hybrid_finetuned.pkl     ← dari Google Drive
    └── label_encoder.pkl                  ← dari Google Drive
```

---

## 🚀 Cara Menjalankan di VSCode

### Langkah 1 — Download File Model dari Google Drive

Buka Google Drive kamu, masuk ke folder:
```
MyDrive/Suntik Medis/Suntik Medis/models/
```

Download 3 file berikut:
- `model2_mobilenetv2_best.h5`
- `model3_rf_hybrid_finetuned.pkl`
- `label_encoder.pkl`

Letakkan ketiga file tersebut ke dalam folder `models/` di dalam folder `suntik_app/`.

---

### Langkah 2 — Buka Folder di VSCode

```bash
# Buka terminal VSCode (Ctrl + `)
cd path/ke/suntik_app
```

---

### Langkah 3 — Buat Virtual Environment (disarankan)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

---

### Langkah 4 — Install Library

```bash
pip install -r requirements.txt
```

> ⚠️ Proses install mungkin butuh 5–10 menit karena TensorFlow cukup besar.

---

### Langkah 5 — Jalankan Aplikasi

```bash
streamlit run app.py
```

Browser akan otomatis terbuka di `http://localhost:8501`

---

## 🖥️ Fitur Aplikasi

| Tab | Fitur |
|---|---|
| 🔬 Demo Prediksi | Upload 1 gambar → lihat prediksi + probabilitas tiap kelas |
| 📂 Prediksi Batch | Upload banyak gambar sekaligus → hasil bisa di-download CSV |
| ℹ️ Tentang Model | Info dataset, arsitektur model, dan alur prediksi |

---

## ⚙️ Pilihan Model

Di sidebar kiri, kamu bisa pilih model yang digunakan:
- **Model 3 — MobileNetV2 + RF (Inovasi)** → akurasi 89.66%
- **Model 2 — MobileNetV2 Murni** → akurasi 96.55%

---

## ❓ Troubleshooting

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError: streamlit` | Jalankan `pip install -r requirements.txt` |
| `❌ Model belum dimuat` | Pastikan folder `models/` berisi 3 file model |
| `Error: cannot import cv2` | Jalankan `pip install opencv-python` |
| Port 8501 sudah dipakai | Jalankan `streamlit run app.py --server.port 8502` |
