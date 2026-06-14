import streamlit as st
import numpy as np
import cv2
import pickle
import os
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import models, layers

# ─────────────────────────────────────────
#  KONFIGURASI HALAMAN
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Klasifikasi Jarum Suntik",
    page_icon="💉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
#  PATH MODEL
# ─────────────────────────────────────────
BASE_MODEL_PATH = "models"
MODEL2_PATH    = os.path.join(BASE_MODEL_PATH, "model2_mobilenetv2_best.h5")
MODEL3_RF_PATH = os.path.join(BASE_MODEL_PATH, "model3_rf_hybrid_finetuned.pkl")
LE_PATH        = os.path.join(BASE_MODEL_PATH, "label_encoder.pkl")

CLASSES  = ['0,05 ml', '0,5 ml', '5 ml']
IMG_SIZE = (224, 224)

CLASS_INFO = {
    '0,05 ml': {'emoji': '🔵', 'volume': '0,05 ml (50 µL)',   'kegunaan': 'Insulin, vaksin dosis mikro',                      'ciri': 'Barrel sangat tipis & pendek'},
    '0,5 ml' : {'emoji': '🟢', 'volume': '0,5 ml (500 µL)',   'kegunaan': 'Vaksin, injeksi subkutan',                          'ciri': 'Barrel sedang, paling umum'},
    '5 ml'   : {'emoji': '🟠', 'volume': '5 ml (5000 µL)',    'kegunaan': 'Pengambilan darah, infus, injeksi intramuskular',   'ciri': 'Barrel paling lebar & panjang'},
}

# ─────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_resources():
    errors = []
    le, feat_extractor, model2, rf = None, None, None, None

    try:
        with open(LE_PATH, "rb") as f:
            le = pickle.load(f)
    except Exception as e:
        errors.append(f"Label encoder: {e}")

    try:
        from tensorflow.keras.applications import MobileNetV2
        base = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
        feat_extractor = models.Sequential([base, layers.GlobalAveragePooling2D()])
        full_model = load_model(MODEL2_PATH, compile=False)
        feat_extractor.layers[0].set_weights(full_model.layers[0].get_weights())
        feat_extractor.trainable = False
    except Exception as e:
        errors.append(f"Feature extractor: {e}")

    try:
        model2 = load_model(MODEL2_PATH, compile=False)
    except Exception as e:
        errors.append(f"Model2: {e}")

    try:
        with open(MODEL3_RF_PATH, "rb") as f:
            rf = pickle.load(f)
    except Exception as e:
        errors.append(f"Random Forest: {e}")

    return le, feat_extractor, model2, rf, errors


# ─────────────────────────────────────────
#  FUNGSI PREDIKSI
# ─────────────────────────────────────────
def preprocess_image(img_pil):
    img = np.array(img_pil.convert("RGB"))
    img = cv2.resize(img, IMG_SIZE)
    return preprocess_input(img.astype("float32"))

def predict_model3(img_pil, feat_extractor, rf, le):
    img      = preprocess_image(img_pil)
    features = feat_extractor.predict(np.expand_dims(img, 0), verbose=0)
    pred     = rf.predict(features)[0]
    proba    = rf.predict_proba(features)[0]
    name     = le.inverse_transform([pred])[0]
    proba_dict = {le.inverse_transform([i])[0]: float(p) for i, p in enumerate(proba)}
    return name, proba_dict

def predict_model2(img_pil, model2, le):
    img    = preprocess_image(img_pil)
    proba  = model2.predict(np.expand_dims(img, 0), verbose=0)[0]
    idx    = np.argmax(proba)
    name   = le.inverse_transform([idx])[0]
    proba_dict = {le.inverse_transform([i])[0]: float(p) for i, p in enumerate(proba)}
    return name, proba_dict


# ─────────────────────────────────────────
#  FUNGSI ANALISIS KONDISI PENDORONG
#  (Ditarik / Belum Ditarik)
# ─────────────────────────────────────────
def analyze_plunger_condition(img_pil):
    """
    Analisis kondisi pendorong — versi 3 (barrel-aware + background-robust)

    Masalah versi sebelumnya:
    - Background hitam gelap (kulit, meja gelap) dideteksi sebagai karet
    - Barrel transparan di atas background gelap terlihat gelap juga

    Solusi:
    1. Deteksi KONTUR BARREL dulu → temukan batas kiri-kanan barrel
    2. Analisis HANYA di dalam batas barrel (hindari background)
    3. Di dalam barrel: cari batas tegas antara area terang (celah)
       dan area gelap (karet) → ukur posisi relatifnya
    4. Gunakan rasio panjang celah terhadap panjang barrel total
    """
    img_rgb     = np.array(img_pil.convert("RGB"))
    img_resized = cv2.resize(img_rgb, (224, 224))
    img_gray    = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
    H, W        = img_gray.shape

    # ── 1. CLAHE (normalisasi kontras, tahan variasi cahaya) ──
    clahe    = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    img_norm = clahe.apply(img_gray)

    # ── 2. Deteksi tepi (edge) seluruh gambar ─────────────────
    edges_full = cv2.Canny(img_norm, 20, 80)

    # ── 3. Temukan bounding box objek (barrel jarum suntik) ───
    # Dilasi edge untuk menghubungkan garis terputus
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges_full, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Ambil kontur terbesar (= barrel jarum suntik)
    if contours:
        c_largest = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c_largest)
        # Tambah margin kecil ke dalam (hindari tepi barrel itu sendiri)
        pad_x = max(4, bw // 8)
        pad_y = max(4, bh // 10)
        rx1 = min(bx + pad_x, W-1)
        rx2 = max(bx + bw - pad_x, rx1+1)
        ry1 = min(by + pad_y, H-1)
        ry2 = max(by + bh - pad_y, ry1+1)
    else:
        # Fallback: gunakan zona tengah gambar
        rx1, rx2 = W//4, 3*W//4
        ry1, ry2 = H//6, 5*H//6

    # ── 4. ROI di dalam barrel ────────────────────────────────
    roi_norm  = img_norm[ry1:ry2, rx1:rx2]
    roi_H, roi_W = roi_norm.shape
    if roi_H < 10 or roi_W < 10:
        # ROI terlalu kecil, fallback ke analisis global
        roi_norm = img_norm[H//6:5*H//6, W//4:3*W//4]
        roi_H, roi_W = roi_norm.shape

    # ── 5. Proyeksi intensitas sepanjang sumbu terpanjang ─────
    # Untuk gambar vertikal → proyeksi sumbu Y (atas-bawah)
    # Untuk gambar horizontal → proyeksi sumbu X (kiri-kanan)
    # Ini membuat algoritma orientation-invariant
    if roi_H >= roi_W:
        # Vertikal: rata-ratakan sepanjang lebar → profil Y
        profile = np.mean(roi_norm, axis=1)   # shape: (roi_H,)
        axis_len = roi_H
    else:
        # Horizontal: rata-ratakan sepanjang tinggi → profil X
        profile = np.mean(roi_norm, axis=0)   # shape: (roi_W,)
        axis_len = roi_W

    # ── 6. Smoothing profil ───────────────────────────────────
    kernel_size = max(3, axis_len // 15)
    if kernel_size % 2 == 0:
        kernel_size += 1
    profile_smooth = cv2.GaussianBlur(
        profile.astype(np.float32).reshape(1, -1),
        (1, kernel_size), 0
    ).flatten()

    # ── 7. Hitung proporsi area TERANG di dalam profil ────────
    # Area terang = celah kosong barrel (plastik transparan)
    # Area gelap  = karet pendorong
    # Threshold adaptif: nilai tengah antara min dan max profil
    p_min  = float(np.percentile(profile_smooth, 10))
    p_max  = float(np.percentile(profile_smooth, 90))
    p_mid  = (p_min + p_max) / 2.0

    # Bias ke arah lebih sensitif — deteksi tarikan sedikit pun
    p_thr  = p_min + (p_max - p_min) * 0.45

    mask_bright = (profile_smooth > p_thr).astype(float)
    rasio_terang = float(np.mean(mask_bright))

    # ── 8. Deteksi transisi gelap→terang (batas karet vs celah)
    # Saat ditarik: ada 1 blok gelap + 1 blok terang = 1 transisi besar
    # Saat belum ditarik: profil seragam gelap = transisi minimal
    transitions = np.abs(np.diff(mask_bright))
    n_transitions = float(np.sum(transitions > 0))
    skor_transisi = min(n_transitions / 4.0, 1.0)  # normalisasi

    # ── 9. Ukur panjang blok terang terpanjang ────────────────
    # Blok terang panjang di dalam barrel = dead space besar
    max_block = 0
    cur_block = 0
    for v in mask_bright:
        if v > 0:
            cur_block += 1
            max_block = max(max_block, cur_block)
        else:
            cur_block = 0
    rasio_blok_terang = float(max_block) / (axis_len + 1e-9)

    # ── 10. Skor gabungan ─────────────────────────────────────
    skor_ditarik = (
        rasio_terang       * 0.40 +   # proporsi terang keseluruhan
        rasio_blok_terang  * 0.40 +   # blok terang panjang = celah besar
        skor_transisi      * 0.20     # ada transisi gelap-terang
    )
    skor_ditarik = float(np.clip(skor_ditarik / 0.7, 0.0, 1.0))

    # ── 11. Keputusan ─────────────────────────────────────────
    THRESHOLD = 0.40   # lebih sensitif → tarikan sedikit pun terdeteksi
    if skor_ditarik >= THRESHOLD:
        kondisi   = "Sudah Ditarik"
        keyakinan = float(np.clip(0.5 + (skor_ditarik - THRESHOLD) * 2.5, 0.50, 1.0))
    else:
        kondisi   = "Belum Ditarik"
        keyakinan = float(np.clip(0.5 + (THRESHOLD - skor_ditarik) * 2.5, 0.50, 1.0))

    # Simpan info debug tambahan
    rasio_terang_roi  = rasio_terang
    rasio_gelap_roi   = 1.0 - rasio_terang
    rasio_edge        = skor_transisi

    detail = {
        "kondisi"           : kondisi,
        "keyakinan"         : keyakinan,
        "skor_ditarik"      : skor_ditarik,
        "rasio_terang_roi"  : rasio_terang_roi,
        "rasio_gelap_roi"   : rasio_gelap_roi,
        "rasio_edge"        : rasio_edge,
        # backward compat keys (untuk tampilan)
        "sentroid_y"        : 1.0 - skor_ditarik,
        "rasio_gelap_atas"  : rasio_terang_roi,
        "rasio_gelap_bawah" : rasio_gelap_roi,
        "rasio_gelap_tengah": rasio_edge,
    }
    return kondisi, keyakinan, detail


# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💉 Klasifikasi Jarum Suntik")
    st.divider()

    st.markdown("### ⚙️ Pilih Model")
    model_choice = st.radio(
        "Model prediksi:",
        ["Model 3 — MobileNetV2 + RF (Inovasi)", "Model 2 — MobileNetV2 Murni"],
        index=0,
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### 📋 Kelas yang Tersedia")
    for cls, info in CLASS_INFO.items():
        st.markdown(f"{info['emoji']} **{cls}** — {info['kegunaan']}")

    st.divider()
    st.markdown("### 📊 Performa Model")
    col1, col2 = st.columns(2)
    col1.metric("Model 2", "96.6%")
    col2.metric("Model 3", "89.7%")

    st.divider()
    st.markdown("### 📁 Status File Model")
    for nama, path in [
        ("MobileNetV2 (.h5)",     MODEL2_PATH),
        ("Random Forest (.pkl)",  MODEL3_RF_PATH),
        ("Label Encoder (.pkl)",  LE_PATH),
    ]:
        ada = os.path.exists(path)
        st.markdown(f"{'✅' if ada else '❌'} `{nama}`")


# ─────────────────────────────────────────
#  HEADER UTAMA
# ─────────────────────────────────────────
st.title("💉 Klasifikasi Ukuran Jarum Suntik")
st.caption("Deteksi Ukuran & Kondisi Pendorong (Syringe Dead Space) · MobileNetV2 + Random Forest")
st.divider()

# Load model
with st.spinner("🔄 Memuat model, harap tunggu..."):
    le, feat_extractor, model2, rf, load_errors = load_resources()

for err in load_errors:
    st.error(f"❌ {err}")

# ─────────────────────────────────────────
#  TAB
# ─────────────────────────────────────────
tab_demo, tab_batch, tab_info = st.tabs(["🔬 Demo Prediksi", "📂 Prediksi Batch", "ℹ️ Info Model"])


# ══════════════════════════════════════════
#  TAB 1 — DEMO PREDIKSI TUNGGAL
# ══════════════════════════════════════════
with tab_demo:
    col_kiri, col_kanan = st.columns([1, 1], gap="large")

    with col_kiri:
        st.subheader("📤 Upload Gambar")
        uploaded = st.file_uploader(
            "Pilih gambar (.jpg / .jpeg / .png)",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        if uploaded:
            img_pil = Image.open(uploaded)
            st.image(img_pil, caption=f"📄 {uploaded.name}", use_container_width=True)
            w, h = img_pil.size
            st.caption(f"Resolusi: {w} × {h} px  |  Mode: {img_pil.mode}")
        else:
            st.info("👈 Upload gambar jarum suntik untuk memulai prediksi.")
            st.markdown("**Tips pengambilan gambar:**")
            st.markdown("- Pastikan seluruh badan jarum suntik terlihat")
            st.markdown("- Gunakan latar belakang polos jika memungkinkan")
            st.markdown("- Hindari pantulan cahaya langsung pada jarum logam")

    with col_kanan:
        st.subheader("🎯 Hasil Prediksi")

        if not uploaded:
            st.info("Hasil prediksi akan muncul di sini setelah gambar diupload.")

        elif le is None or feat_extractor is None or rf is None or model2 is None:
            st.error("❌ Model belum berhasil dimuat. Pastikan folder `models/` berisi 3 file model.")

        else:
            with st.spinner("🔍 Menganalisis gambar..."):
                try:
                    # ── Prediksi Ukuran ──────────────────────
                    if "Model 3" in model_choice:
                        pred_class, proba_dict = predict_model3(img_pil, feat_extractor, rf, le)
                        model_used = "MobileNetV2 + Random Forest"
                    else:
                        pred_class, proba_dict = predict_model2(img_pil, model2, le)
                        model_used = "MobileNetV2 Murni"

                    confidence = proba_dict[pred_class]
                    info       = CLASS_INFO.get(pred_class, {})

                    # ── Blok 1: Ukuran Terdeteksi ─────────────
                    st.success(f"{info.get('emoji','💉')} **Ukuran Terdeteksi: {pred_class}**")

                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Keyakinan", f"{confidence*100:.1f}%")
                    col_b.metric("Volume",    info.get('volume', '-'))
                    col_c.metric("Model",     model_used.split("+")[0].strip() if "+" in model_used else model_used)

                    with st.expander("📋 Detail Kelas", expanded=False):
                        st.markdown(f"**🏥 Kegunaan:** {info.get('kegunaan','—')}")
                        st.markdown(f"**🔍 Ciri Visual:** {info.get('ciri','—')}")
                        st.markdown(f"**🤖 Model digunakan:** {model_used}")

                    # ── Blok 2: Probabilitas per Kelas ────────
                    st.markdown("**📊 Probabilitas per kelas:**")
                    for cls in CLASSES:
                        prob     = proba_dict.get(cls, 0.0)
                        is_pred  = cls == pred_class
                        label    = f"{CLASS_INFO[cls]['emoji']} **{cls}** {'✅' if is_pred else ''}"
                        st.progress(float(prob), text=f"{label}  —  {prob*100:.1f}%")

                    st.divider()

                    # ── Blok 3: Kondisi Pendorong (Dead Space) ─
                    kondisi, keyakinan_k, det = analyze_plunger_condition(img_pil)

                    if kondisi == "Sudah Ditarik":
                        st.error(f"🔴 **Kondisi Pendorong: {kondisi}**")
                        st.warning(
                            "⚠️ **Peringatan Syringe Dead Space**\n\n"
                            "Pendorong karet terdeteksi bergeser ke atas. "
                            "Kondisi ini mengindikasikan adanya **ruang mati (dead space)** "
                            "di mana cairan obat dapat tertahan di ujung jarum dan tidak "
                            "terinjeksikan sepenuhnya — berisiko menyebabkan "
                            "**medication waste** dan **kesalahan dosis** pada pasien."
                        )
                    else:
                        st.success(f"🟢 **Kondisi Pendorong: {kondisi}**")
                        st.info(
                            "✅ **Kondisi Aman — Tidak terdeteksi tanda dead space aktif**\n\n"
                            "Pendorong karet terdeteksi di posisi bawah (normal). "
                            "Spuit siap digunakan. Pastikan teknik injeksi yang benar "
                            "untuk meminimalkan residu cairan di ujung jarum."
                        )

                    col_d, col_e, col_f = st.columns(3)
                    col_d.metric("Keyakinan Kondisi", f"{keyakinan_k*100:.1f}%")
                    col_e.metric("Skor Penarikan",    f"{det['skor_ditarik']*100:.1f}%")
                    col_f.metric("Celah Barrel",      f"{det['rasio_terang_roi']*100:.1f}%")

                    with st.expander("🔬 Detail Analisis Piksel", expanded=False):
                        st.markdown(f"- **Skor penarikan:** {det['skor_ditarik']*100:.1f}% (threshold 45%)")
                        st.markdown(f"- **Rasio area terang ROI** *(celah barrel kosong)*: {det['rasio_terang_roi']*100:.1f}%")
                        st.markdown(f"- **Rasio area gelap ROI** *(karet pendorong)*: {det['rasio_gelap_roi']*100:.1f}%")
                        st.markdown(f"- **Rasio edge/transisi** *(batas karet vs celah)*: {det['rasio_edge']*100:.1f}%")
                        st.caption(
                            "Metode: CLAHE normalization → Adaptive percentile threshold → "
                            "Canny edge detection · Deteksi celah ruang kosong barrel (dead space)"
                        )

                except Exception as e:
                    st.error(f"❌ Gagal prediksi: {e}")
                    st.code(str(e))


# ══════════════════════════════════════════
#  TAB 2 — PREDIKSI BATCH
# ══════════════════════════════════════════
with tab_batch:
    st.subheader("📂 Prediksi Banyak Gambar Sekaligus")
    uploaded_files = st.file_uploader(
        "Upload beberapa gambar",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if le is None or feat_extractor is None or rf is None or model2 is None:
            st.error("❌ Model belum dimuat.")
        else:
            st.info(f"🔄 Memproses {len(uploaded_files)} gambar...")
            progress_bar = st.progress(0)
            results      = []
            cols         = st.columns(3)

            for idx, f in enumerate(uploaded_files):
                img_pil = Image.open(f)
                try:
                    if "Model 3" in model_choice:
                        pred_class, proba_dict = predict_model3(img_pil, feat_extractor, rf, le)
                    else:
                        pred_class, proba_dict = predict_model2(img_pil, model2, le)

                    confidence = proba_dict[pred_class]
                    kondisi_b, keyakinan_b, _ = analyze_plunger_condition(img_pil)

                    results.append({
                        "File"           : f.name,
                        "Ukuran"         : pred_class,
                        "Keyakinan (%)"  : f"{confidence*100:.1f}",
                        "Kondisi"        : kondisi_b,
                        "Dead Space"     : "⚠️ Potensi" if kondisi_b == "Sudah Ditarik" else "✅ Aman",
                    })

                    with cols[idx % 3]:
                        st.image(img_pil, use_container_width=True)
                        badge = "🔴" if kondisi_b == "Sudah Ditarik" else "🟢"
                        st.caption(
                            f"{CLASS_INFO[pred_class]['emoji']} **{pred_class}** — {confidence*100:.1f}%\n\n"
                            f"{badge} {kondisi_b}"
                        )

                except Exception as e:
                    results.append({"File": f.name, "Ukuran": "ERROR", "Keyakinan (%)": "-",
                                    "Kondisi": "-", "Dead Space": "-"})

                progress_bar.progress((idx + 1) / len(uploaded_files))

            st.divider()
            st.subheader("📋 Ringkasan Hasil")

            import pandas as pd
            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Hasil (.csv)", csv, "hasil_prediksi.csv", "text/csv")


# ══════════════════════════════════════════
#  TAB 3 — INFO MODEL
# ══════════════════════════════════════════
with tab_info:
    st.subheader("🤖 Informasi Model")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Model 1 — UTS**")
        st.markdown("- Algoritma: Random Forest")
        st.markdown("- Fitur: HOG")
        st.metric("Akurasi", "85.42%")

    with col2:
        st.markdown("**Model 2 — UAS**")
        st.markdown("- Algoritma: MobileNetV2 Murni")
        st.markdown("- Transfer Learning: ImageNet")
        st.metric("Akurasi", "96.55%")

    with col3:
        st.markdown("**Model 3 — Inovasi ⭐**")
        st.markdown("- Algoritma: MobileNetV2 + RF")
        st.markdown("- Fitur: 1280 dim (GAP layer)")
        st.metric("Akurasi", "89.66%")

    st.divider()
    st.subheader("📊 Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Gambar",    "144")
    c2.metric("Jumlah Kelas",    "3")
    c3.metric("Setelah Augmentasi", "575")
    c4.metric("Data Testing",    "29")
    st.caption("Augmentasi: flip horizontal, rotasi ±15°, zoom 1.2x, brightness variation")

    st.divider()
    st.subheader("🔄 Alur Prediksi Model 3")
    st.code("""
Input Gambar (224×224)
      ↓
Preprocessing (MobileNetV2 preprocess_input)
      ↓
MobileNetV2 Pretrained (ImageNet weights)
      ↓
Global Average Pooling → Feature Vector (1280 dimensi)
      ↓
Random Forest Classifier (n_estimators=300, max_depth=10)
      ↓
Output: Ukuran Kelas + Probabilitas
      ↓
[Analisis Tambahan] Deteksi Kondisi Pendorong (CLAHE + Otsu)
      ↓
Output: Ditarik / Belum Ditarik + Status Dead Space
    """, language="text")
