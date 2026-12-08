import io
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.io.wavfile import write as wav_write
from audio_pipeline import SR, N_FFT, HOP, MIN_SEG_SEC, extract_segment_features
from scipy.signal import butter, filtfilt

# ==========================================
# KONFIGURASI HALAMAN & CUSTOM CSS (MODERN UI)
# ==========================================
st.set_page_config(page_title="RespiSound — Analisis Suara Pernapasan", page_icon="🫁", layout="wide")

st.markdown("""
<style>
    /* Latar utama abu-abu lembut */
    .stApp {
        background-color: #F6F7F9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    /* Sidebar putih bersih */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #EAECEF;
    }
    /* Kartu KPI Putih & Hijau Utama */
    .kpi-card-primary {
        background: linear-gradient(135deg, #145338 0%, #1E714D 100%);
        color: #FFFFFF;
        padding: 20px 22px;
        border-radius: 16px;
        box-shadow: 0 4px 12px rgba(20, 83, 56, 0.15);
    }
    .kpi-card {
        background-color: #FFFFFF;
        color: #111827;
        padding: 20px 22px;
        border-radius: 16px;
        border: 1px solid #ECEEF2;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.02);
    }
    .kpi-title {
        font-size: 13px;
        font-weight: 500;
        opacity: 0.85;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 32px;
        font-weight: 700;
        line-height: 1.1;
        margin-bottom: 6px;
    }
    .kpi-sub {
        font-size: 12px;
        opacity: 0.75;
    }
    /* Panel Konten Putih Membulat */
    .section-card {
        background-color: #FFFFFF;
        padding: 20px 24px;
        border-radius: 16px;
        border: 1px solid #ECEEF2;
        margin-bottom: 16px;
    }
    /* Badge Status */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .badge-normal { background-color: #DCFCE7; color: #166534; }
    .badge-crackle { background-color: #FEE2E2; color: #991B1B; }
    .badge-wheeze { background-color: #DBEAFE; color: #1E40AF; }
    .badge-both { background-color: #F3E8FF; color: #6B21A8; }
    .badge-abnormal { background-color: #FEE2E2; color: #991B1B; }
</style>
""", unsafe_allow_html=True)

COL_MAP = {
    "normal": "#16A34A",
    "crackle": "#DC2626",
    "wheeze": "#2563EB",
    "both": "#7C3AED",
    "abnormal": "#DC2626"
}

@st.cache_resource
def load_bundle():
    m_bin = joblib.load("artifacts/model_binary.pkl")
    m_four = joblib.load("artifacts/model_four.pkl")
    d = joblib.load("artifacts/icbhi_data_only.pkl")
    return {
        "feature_cols": m_bin["feature_cols"],
        "models": {
            "binary": m_bin["binary"],
            "four": m_four["four"]
        },
        **d
    }

@st.cache_data
def load_eda():
    meta = pd.read_csv("artifacts/eda_meta.csv")
    cyc = pd.read_csv("artifacts/eda_cyc.csv")
    return meta, cyc

def array_to_wav_bytes(y_float, sr=SR):
    y_int16 = np.int16(np.clip(y_float, -1.0, 1.0) * 32767)
    buf = io.BytesIO()
    wav_write(buf, sr, y_int16)
    return buf.getvalue()
    
def predict_proba_safe(model, X_df):
    """Menangani perbedaan versi scikit-learn pada SimpleImputer saat load .pkl lintas environment."""
    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "statistics_") and not hasattr(step, "_fill_dtype"):
                step._fill_dtype = step.statistics_.dtype
    return model.predict_proba(X_df)

bundle = load_bundle()
meta_df, cyc_df = load_eda()
feature_cols = bundle["feature_cols"]
samples_dict = bundle["samples"]

def preprocess_uploaded_audio(file_bytes, sr=SR):
    """Resample ke 4000 Hz, band-pass 100-1800 Hz, dan normalisasi RMS."""
    y_raw, _ = librosa.load(io.BytesIO(file_bytes), sr=sr, mono=True)
    nyq = 0.5 * sr
    b, a = butter(4, [100 / nyq, 1800 / nyq], btype="band")
    y_filt = filtfilt(b, a, y_raw)
    rms = np.sqrt(np.mean(y_filt ** 2))
    if rms > 0:
        y_filt = y_filt / (rms * 10.0)  # skala amplitudo setara sampel ICBHI
    return np.clip(y_filt, -1.0, 1.0)

def parse_uploaded_txt(txt_bytes, total_dur):
    """Parsing file anotasi .txt ICBHI; jika kosong, potong otomatis per 2.5 detik."""
    ann_list = []
    lines = txt_bytes.decode("utf-8").splitlines()
    for idx, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        s, e = float(parts[0]), float(parts[1])
        c, w = int(parts[2]), int(parts[3])
        if (e - s) < MIN_SEG_SEC:
            continue
        lbl4 = "normal" if (c == 0 and w == 0) else ("crackle" if (c == 1 and w == 0) else ("wheeze" if (c == 0 and w == 1) else "both"))
        lbl2 = "normal" if lbl4 == "normal" else "abnormal"
        ann_list.append({"cycle": idx, "s": s, "e": e, "label4": lbl4, "label2": lbl2})
    return ann_list

# ==========================================
# SIDEBAR NAVIGASI (GAYA MODERN)
# ==========================================
with st.sidebar:
    st.markdown("### 🫁 **RespiSound**")
    st.caption("ICBHI 2017 Respiratory Analytics")
    st.markdown("---")
    st.markdown("**MENU**")
    menu = st.radio(
        "Navigasi",
        options=["Dashboard Analisis", "Evaluasi Model (CV)", "Eksplorasi Dataset (EDA)"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**KONFIGURASI MODEL**")
    target_mode = st.selectbox(
        "Tugas Klasifikasi",
        options=["four", "binary"],
        format_func=lambda x: "Empat Kelas (4-Class)" if x == "four" else "Biner (Normal vs Abnormal)"
    )
    model_name = st.selectbox("Algoritma Klasifikasi", options=["RandomForest", "XGBoost", "LogReg"])
    st.markdown("---")
    st.info("Sinyal diproses via Butterworth Band-Pass (100–1800 Hz) & Normalisasi RMS pada 4.000 Hz.")

# ==========================================
# HALAMAN 1: DASHBOARD ANALISIS AUDIO
# ==========================================
if menu == "Dashboard Analisis":
    col_head, col_sel = st.columns([2.0, 1.5])
    with col_head:
        st.markdown("## Dashboard Analisis")
        st.caption("Klasifikasi siklus suara pernapasan berbasis 36 fitur akustik (MFCC, Spektral & Energi).")
    with col_sel:
        sumber_audio = st.radio(
            "Sumber Rekaman Audio:",
            options=["Dataset ICBHI", "Upload Audio (.wav)"],
            horizontal=True
        )

    is_uploaded = False
    if sumber_audio == "Dataset ICBHI":
        selected_rec = st.selectbox(
            "Pilih Rekaman Pasien (Dataset ICBHI):",
            options=list(samples_dict.keys()),
            format_func=lambda k: f"ID: {k} ({samples_dict[k]['meta']['dx']})"
        )
        rec_data = samples_dict[selected_rec]
        y = rec_data["signal"]
        ann_list = rec_data["annotations"]
        rec_meta = rec_data["meta"]
    else:
        up_col1, up_col2 = st.columns(2)
        with up_col1:
            up_wav = st.file_uploader("Upload Rekaman Paru (.wav)", type=["wav"])
        with up_col2:
            up_txt = st.file_uploader("Upload Anotasi Siklus (.txt) — Opsional", type=["txt"])

        if up_wav is None:
            st.info("Silakan unggah file audio `.wav` untuk memulai analisis siklus pernapasan.")
            st.stop()

        is_uploaded = True
        selected_rec = up_wav.name
        y = preprocess_uploaded_audio(up_wav.getvalue(), sr=SR)
        total_dur = len(y) / SR

        if up_txt is not None:
            ann_list = parse_uploaded_txt(up_txt.getvalue(), total_dur)
        else:
            # Segmentasi otomatis per 2.5 detik jika tanpa file anotasi .txt
            step = 2.5
            starts = np.arange(0, max(total_dur - MIN_SEG_SEC, 0.01), step)
            ann_list = [
                {"cycle": i, "s": float(t), "e": float(min(t + step, total_dur)), "label4": "-", "label2": "-"}
                for i, t in enumerate(starts)
                if (min(t + step, total_dur) - t) >= MIN_SEG_SEC
            ]

        rec_meta = {"pid": "Upload", "dx": "Custom Audio", "loc": "User File", "dev": "Uploaded WAV"}

    # Ekstraksi fitur & inferensi per siklus
    model = bundle["models"][target_mode]["estimators"][model_name]
    classes = bundle["models"][target_mode]["classes"]

    feat_list, valid_ann = [], []
    for a in ann_list:
        seg = y[int(a["s"] * SR): int(a["e"] * SR)]
        if len(seg) < MIN_SEG_SEC * SR:
            continue
        feat_list.append(extract_segment_features(seg))
        valid_ann.append(a)

    if len(feat_list) == 0:
        st.warning("Durasi audio terlalu pendek untuk diekstraksi (minimal 0.2 detik per siklus).")
        st.stop()

    X_infer = pd.DataFrame(feat_list)[feature_cols]
    probs = predict_proba_safe(model, X_infer)
    preds = [classes[i] for i in probs.argmax(axis=1)]

    res_df = pd.DataFrame(valid_ann)
    res_df["aktual"] = res_df["label4"] if target_mode == "four" else res_df["label2"]
    res_df["prediksi"] = preds
    res_df["confidence"] = (probs.max(axis=1) * 100).round(1)
    res_df["durasi"] = (res_df["e"] - res_df["s"]).round(2)

    n_siklus = len(res_df)
    n_normal = int((res_df["prediksi"] == "normal").sum())
    n_abnormal = n_siklus - n_normal
    avg_conf = res_df["confidence"].mean()
    acc_text = "Mode tanpa ground-truth" if (is_uploaded and up_txt is None) else f"Kesesuaian label: {(res_df['aktual'] == res_df['prediksi']).mean() * 100:.0f}% ({model_name})"

    # 4 KARTU KPI ATAS (1 Hijau Emerald + 3 Putih bersih)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="kpi-card-primary">
            <div class="kpi-title">Total Siklus Napas ↗</div>
            <div class="kpi-value">{n_siklus}</div>
            <div class="kpi-sub">Pasien #{rec_meta['pid']} • {rec_meta['dx']} ({rec_meta['loc']})</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Siklus Normal</div>
            <div class="kpi-value">{n_normal}</div>
            <div class="kpi-sub">Proporsi: {(n_normal/n_siklus*100):.0f}% dari rekaman</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Siklus Abnormal</div>
            <div class="kpi-value">{n_abnormal}</div>
            <div class="kpi-sub">Crackle / Wheeze terdeteksi</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Rata-rata Confidence</div>
            <div class="kpi-value">{avg_conf:.1f}%</div>
            <div class="kpi-sub">Kesesuaian label: {acc_rec:.0f}% ({model_name})</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

# BARIS TENGAH: Waveform Full-Width
    st.markdown(f"**Analisis Sinyal Audio (`{selected_rec}`)** — Alat Rekam: `{rec_meta['dev']}`")
    st.audio(array_to_wav_bytes(y, SR), format="audio/wav")

    fig, ax = plt.subplots(figsize=(13, 3.0))
    fig.patch.set_facecolor("white")
    t = np.arange(len(y)) / SR
    ax.plot(t, y, lw=0.6, color="#374151")
    for r in res_df.itertuples():
        ax.axvspan(r.s, r.e, color=COL_MAP.get(r.prediksi, "#16A34A"), alpha=0.25)
        ax.text((r.s + r.e) / 2, y.max() * 0.88, f"#{r.cycle + 1}",
                ha="center", va="top", fontsize=8, fontweight="bold", color="#111827")

    handles = [plt.Rectangle((0, 0), 1, 1, color=COL_MAP[c], alpha=0.35) for c in classes]
    ax.legend(handles, [c.capitalize() for c in classes], loc="upper right", ncol=len(classes), frameon=True, fontsize=8)
    ax.set_xlabel("Waktu (detik)", fontsize=9)
    ax.set_ylabel("Amplitudo (RMS)", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # RINCIAN HASIL PER SIKLUS (GRID 5 KOLOM MENYAMPING)
    st.markdown("**Rincian Hasil per Siklus**")
    COLS_PER_ROW = 5  # Ubah ke 4 jika ingin 4 kartu per baris
    records = list(res_df.itertuples())

    for i in range(0, len(records), COLS_PER_ROW):
        row_cols = st.columns(COLS_PER_ROW)
        for col, r in zip(row_cols, records[i:i + COLS_PER_ROW]):
            badge_cls = f"badge-{r.prediksi}"
            with col:
                st.markdown(f"""
                <div style="background:#FFFFFF; padding:12px 14px; border-radius:12px; border:1px solid #ECEEF2; margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-weight:700; font-size:13px; color:#111827;">Siklus #{r.cycle + 1}</span>
                        <span class="badge {badge_cls}">{r.prediksi.capitalize()}</span>
                    </div>
                    <div style="font-size:11px; color:#6B7280; margin-bottom:2px;">Waktu: {r.s:.1f}s – {r.e:.1f}s</div>
                    <div style="display:flex; justify-content:space-between; font-size:11px; color:#6B7280;">
                        <span>Aktual: <b>{r.aktual}</b></span>
                        <span>{r.confidence}% conf.</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

# BARIS BAWAH: Spectrogram Full-Width, lalu Tabel Probabilitas Full-Width di bawahnya
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Inspeksi Spectrogram Siklus**")
    sel_idx = st.selectbox(
        "Pilih Siklus untuk Dilihat Detail Frekuensinya:",
        options=res_df["cycle"].tolist(),
        format_func=lambda c: f"Siklus #{c + 1} ({res_df.loc[res_df['cycle']==c, 's'].values[0]:.1f}s – {res_df.loc[res_df['cycle']==c, 'e'].values[0]:.1f}s) — Prediksi: {res_df.loc[res_df['cycle']==c, 'prediksi'].values[0].upper()}"
    )
    row_sel = res_df[res_df["cycle"] == sel_idx].iloc[0]
    seg_sel = y[int(row_sel["s"] * SR): int(row_sel["e"] * SR)]

    fig_s, ax_s = plt.subplots(figsize=(13, 3.0))
    fig_s.patch.set_facecolor("white")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(seg_sel, n_fft=N_FFT, hop_length=HOP)), ref=np.max)
    img = librosa.display.specshow(S, sr=SR, hop_length=HOP, x_axis="time", y_axis="hz", ax=ax_s, vmin=-80, vmax=0, cmap="viridis")
    ax_s.set_title(f"Spectrogram Siklus #{sel_idx + 1} (Durasi: {row_sel['durasi']} dtk | Aktual: {row_sel['aktual'].upper()} | Prediksi: {row_sel['prediksi'].upper()})", fontsize=10)
    ax_s.set_xlabel("Waktu (detik)", fontsize=9)
    ax_s.set_ylabel("Frekuensi (Hz)", fontsize=9)
    fig_s.colorbar(img, ax=ax_s, format="%+2.0f dB", pad=0.01)
    plt.tight_layout()
    st.pyplot(fig_s)
    plt.close(fig_s)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Tabel Probabilitas Lengkap per Siklus**")
    tbl_show = res_df[["cycle", "s", "e", "durasi", "aktual", "prediksi", "confidence"]].copy()
    tbl_show["cycle"] = tbl_show["cycle"] + 1
    tbl_show.columns = ["Siklus #", "Mulai (s)", "Selesai (s)", "Durasi (s)", "Aktual", "Prediksi", "Confidence (%)"]
    st.dataframe(tbl_show, use_container_width=True, hide_index=True)

# ==========================================
# HALAMAN 2: EVALUASI MODEL (CV PER PASIEN)
# ==========================================
elif menu == "Evaluasi Model (CV)":
    st.markdown("## Evaluasi Validasi Silang (Per Pasien)")
    st.caption("StratifiedGroupKFold (5-Fold × 3 Repeats) tanpa kebocoran data pasien, dilengkapi 95% CI Bootstrap.")

    st.markdown("#### 1. Klasifikasi Biner (`normal` vs `abnormal`)")
    st.dataframe(bundle["cv_tables"]["binary"], use_container_width=True)

    st.markdown("#### 2. Klasifikasi Empat Kelas (`normal`, `crackle`, `wheeze`, `both`)")
    st.dataframe(bundle["cv_tables"]["four"], use_container_width=True)

# ==========================================
# HALAMAN 3: EKSPLORASI DATASET (EDA)
# ==========================================
elif menu == "Eksplorasi Dataset (EDA)":
    st.markdown("## Eksplorasi Dataset ICBHI 2017")
    st.caption("Ringkasan distribusi pasien, rekaman stetoskop, dan proporsi siklus pernapasan.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi-card-primary"><div class="kpi-title">Total Pasien</div><div class="kpi-value">{meta_df["pid"].nunique()}</div><div class="kpi-sub">64 terdiagnosis COPD</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Rekaman</div><div class="kpi-value">{cyc_df["file"].nunique()}</div><div class="kpi-sub">Resampled ke 4.000 Hz</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Siklus Napas</div><div class="kpi-value">{len(cyc_df):,}</div><div class="kpi-sub">4 kategori bunyi napas</div></div>', unsafe_allow_html=True)
    with c4:
        abn_pct = (cyc_df["label2"] == "abnormal").mean() * 100
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Proporsi Abnormal</div><div class="kpi-value">{abn_pct:.1f}%</div><div class="kpi-sub">Normal: {100-abn_pct:.1f}%</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Distribusi Kelas Siklus Napas**")
        st.bar_chart(cyc_df["label4"].value_counts().reindex(["normal", "crackle", "wheeze", "both"]), color="#145338")
    with g2:
        st.markdown("**Distribusi Diagnosis Pasien**")
        st.bar_chart(meta_df["dx"].value_counts(), color="#1E714D")
