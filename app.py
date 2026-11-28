"""
Aplikasi Web Klasifikasi Suara Batuk 3 Kelas (Audio Spectrogram Transformer)
============================================================================
Panduan Singkat File Pendukung (Streamlit Community Cloud / Lokal):

1. Isi file `requirements.txt` (gunakan versi CPU agar ringan & hemat RAM):
   --extra-index-url https://download.pytorch.org/whl/cpu
   streamlit>=1.40.0
   torch
   transformers
   librosa
   soundfile
   numpy
   matplotlib

2. Isi file `packages.txt` (WAJIB ada di GitHub agar format .webm & .mp3 terbaca):
   ffmpeg
   libsndfile1
"""

import hashlib
import io
import os
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification, AutoConfig

# =====================================================================
# UBAH BARIS INI DENGAN ID MODEL HUGGING FACE ANDA SAAT DI GITHUB
# Contoh: DEFAULT_MODEL_SOURCE = "dyahs/skrining-batuk-ast"
# =====================================================================
DEFAULT_MODEL_SOURCE = "dyahs/skrining-batuk-ast"

BASE_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
TARGET_SR = 16000
TARGET_DURATION = 3
TARGET_LENGTH = TARGET_SR * TARGET_DURATION  # 48.000 sampel (3.0 detik)
MAX_SPECTRUM_LEN = 300
MIN_DURATION_SEC = 0.2
MIN_SIGNAL_AMP = 1e-4

ID2LABEL: Dict[int, str] = {
    0: "Non-Cough",
    1: "Dry Cough",
    2: "Wet Cough",
}

CLASS_INFO: Dict[str, Dict[str, object]] = {
    "Non-Cough": {
        "badge_color": "#4B636E",
        "bg_color": "#F1F5F9",
        "ringkasan": "Bukan Suara Batuk (Non-Cough)",
        "penjelasan": (
            "Sinyal audio teridentifikasi sebagai suara latar, percakapan, napas biasa, "
            "atau bunyi lingkungan tanpa pola ledakan akustik khas batuk."
        ),
        "pemicu_umum": (
            "Rekaman belum menangkap fase hentakan batuk yang jelas atau jarak mikrofon terlalu jauh."
        ),
        "perawatan_mandiri": [
            "Jika Anda tidak sedang mengalami keluhan batuk, tidak diperlukan tindakan penanganan khusus.",
            "Jika Anda sebenarnya ingin memeriksa suara batuk, ulangi perekaman di ruangan yang lebih tenang.",
            "Posisikan mikrofon sekitar 15–25 cm dari mulut dan rekam tepat saat batuk berlangsung selama 2–4 detik.",
        ],
        "hindari": [
            "Hindari merekam ulang suara dari speaker perangkat lain karena peredam bising browser dapat mengubah karakter suara.",
        ],
    },
    "Dry Cough": {
        "badge_color": "#9A5212",
        "bg_color": "#FEF3C7",
        "ringkasan": "Batuk Kering (Dry Cough)",
        "penjelasan": (
            "Terdeteksi pola ledakan energi vertikal yang tajam dengan jeda bersih "
            "tanpa resonansi getaran lendir atau dahak sekunder di saluran napas."
        ),
        "pemicu_umum": (
            "Umumnya dipicu oleh iritasi tenggorokan (udara kering/dingin, debu, asap), "
            "fase awal infeksi virus saluran napas atas (flu/radang tenggorokan), alergi, atau naiknya asam lambung (refluks)."
        ),
        "perawatan_mandiri": [
            "Minum air putih hangat secara berkala (atau air hangat dengan sedikit madu bagi dewasa) untuk melembapkan tenggorokan dan meredakan rasa gatal.",
            "Usahakan tidak memaksakan batuk berulang terlalu keras karena gesekan kuat pada pita suara dapat memperparah rasa gatal di tenggorokan.",
            "Gunakan pelembap udara atau hindari paparan AC yang terlalu dingin dan kering secara langsung.",
            "Tinggikan sedikit posisi bantal saat tidur bila batuk kering terasa lebih sering muncul pada malam hari.",
        ],
        "hindari": [
            "Hindari paparan asap rokok, polusi, debu, parfum menyengat, serta makanan berminyak atau terlalu pedas/asam.",
            "Konsultasikan ke apoteker atau dokter bila memerlukan obat pereda batuk kering (antitusif) yang sesuai.",
        ],
    },
    "Wet Cough": {
        "badge_color": "#0D7A8A",
        "bg_color": "#E0F2FE",
        "ringkasan": "Batuk Berdahak (Wet Cough)",
        "penjelasan": (
            "Terdeteksi spektrum energi akustik yang padat dan berlanjut setelah fase ledakan awal, "
            "konsisten dengan getaran lendir atau mukus di saluran pernapasan."
        ),
        "pemicu_umum": (
            "Umumnya berkaitan dengan produksi lendir berlebih akibat infeksi saluran pernapasan "
            "(seperti flu, bronkitis akut, atau pemulihan pasca-infeksi) maupun lendir hidung/sinus yang turun ke tenggorokan (post-nasal drip)."
        ),
        "perawatan_mandiri": [
            "Perbanyak minum air putih hangat sepanjang hari agar lendir/dahak menjadi lebih encer dan mudah dikeluarkan.",
            "Jangan menahan batuk berdahak secara paksa—refleks batuk produktif justru dibutuhkan tubuh untuk membersihkan lendir dari saluran napas.",
            "Hirup uap air hangat (misalnya dari semangkuk air hangat atau saat mandi air hangat) untuk membantu melonggarkan jalan napas.",
            "Buang dahak pada tisu tertutup, terapkan etika batuk, dan cukupkan waktu istirahat.",
        ],
        "hindari": [
            "Jangan mengonsumsi antibiotik tanpa pemeriksaan dan resep dokter karena sebagian besar batuk akut disebabkan oleh virus.",
            "Hindari obat penekan refleks batuk kering tanpa saran tenaga medis; tanyakan opsi pengencer dahak (mukolitik/ekspektoran) ke apoteker atau dokter.",
        ],
    },
}

RED_FLAGS: List[str] = [
    "Batuk berlangsung terus-menerus lebih dari 2–3 minggu tanpa perbaikan.",
    "Disertai sesak napas, napas terasa berat/berbunyi (mengi), atau nyeri dada.",
    "Demam tinggi yang menetap lebih dari 3 hari atau keringat dingin berlebih di malam hari.",
    "Dahak berubah kental berwarna kuning-kehijauan pekat, kecokelatan, atau terdapat bercak darah.",
    "Disertai penurunan berat badan tanpa sebab jelas, sulit menelan, atau tubuh terasa sangat lemas.",
]


def get_configured_model_source() -> str:
    """Membaca sumber model dari Streamlit Secrets, Environment Variable, atau default."""
    try:
        if "AST_MODEL_DIR" in st.secrets and str(st.secrets["AST_MODEL_DIR"]).strip():
            return str(st.secrets["AST_MODEL_DIR"]).strip()
    except Exception:
        pass
    env_val = os.environ.get("AST_MODEL_DIR", "").strip()
    if env_val:
        return env_val
    return DEFAULT_MODEL_SOURCE


def resolve_model_location(custom_path: str = "") -> Tuple[str, str]:
    """Mendeteksi sumber artefak model secara otomatis (folder lokal, file .pt, atau Hugging Face Model Hub)."""
    candidates = []
    if custom_path.strip():
        candidates.append(custom_path.strip())

    candidates.extend([
        "Deploy_AST_3Kelas_TVT",
        ".",
        os.path.join("Deploy_AST_3Kelas_TVT", "deploy_cough_ast_3kelas_murni.pt"),
        "deploy_cough_ast_3kelas_murni.pt",
    ])

    for cand in candidates:
        if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "config.json")):
            return "hf_dir", cand
        if os.path.isfile(cand) and cand.endswith(".pt"):
            return "pt_bundle", cand

    if custom_path.strip() and "/" in custom_path.strip() and not os.path.exists(custom_path.strip()):
        return "hf_hub", custom_path.strip()

    return "missing", custom_path.strip() or DEFAULT_MODEL_SOURCE


@st.cache_resource(show_spinner=False)
def load_ast_pipeline(mode: str, source_path: str):
    """Memuat processor dan model AST satu kali ke RAM secara hemat memori."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if mode in ("hf_dir", "hf_hub"):
        processor = ASTFeatureExtractor.from_pretrained(source_path, max_length=MAX_SPECTRUM_LEN)
        model = ASTForAudioClassification.from_pretrained(source_path, low_cpu_mem_usage=True)
    elif mode == "pt_bundle":
        bundle = torch.load(source_path, map_location=device)
        base_name = bundle.get("base_model_name", BASE_MODEL_NAME)
        max_len = int(bundle.get("max_length", MAX_SPECTRUM_LEN))
        raw_map = bundle.get("id2label", ID2LABEL)
        id2label = {int(k): str(v) for k, v in raw_map.items()}
        label2id = {v: k for k, v in id2label.items()}

        processor = ASTFeatureExtractor.from_pretrained(base_name, max_length=max_len)
        config = AutoConfig.from_pretrained(
            base_name,
            num_labels=int(bundle.get("num_labels", 3)),
            max_length=max_len,
            id2label=id2label,
            label2id=label2id,
        )
        model = ASTForAudioClassification.from_config(config)
        model.load_state_dict(bundle["model_state_dict"])
    else:
        raise FileNotFoundError(f"Artefak model tidak ditemukan di: {source_path}")

    model.to(device)
    model.eval()
    return processor, model, device


def load_audio_robust(tmp_path: str, target_sr: int = TARGET_SR) -> np.ndarray:
    """Mendekode berbagai format audio termasuk .webm/.mp3/.ogg via ffmpeg agar tahan di Python 3.12+."""
    ext = os.path.splitext(tmp_path)[1].lower()
    if ext not in (".wav", ".flac"):
        wav_converted = tmp_path + "_16k.wav"
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    tmp_path,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(target_sr),
                    wav_converted,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode == 0 and os.path.exists(wav_converted):
                y, _ = sf.read(wav_converted, dtype="float32")
                return y
        except FileNotFoundError:
            if ext == ".webm":
                raise ValueError(
                    "Format `.webm` membutuhkan paket sistem `ffmpeg`. Pastikan di GitHub Anda sudah "
                    "ada file bernama persis `packages.txt` berisi baris `ffmpeg`, lalu klik menu "
                    "`Manage app -> ⋮ -> Reboot app` di pojok kanan bawah Streamlit."
                )
        finally:
            if os.path.exists(wav_converted):
                os.remove(wav_converted)

    y, _ = librosa.load(tmp_path, sr=target_sr, mono=True)
    return y.astype(np.float32)


def extract_3s_window(
    y: np.ndarray,
    sr: int = TARGET_SR,
    target_len: int = TARGET_LENGTH,
) -> Tuple[np.ndarray, str]:
    """Memotong atau memberi zero-padding sinyal ke tepat 3.0 detik + Peak Normalization."""
    orig_sec = len(y) / sr

    if len(y) <= target_len:
        y_trim, _ = librosa.effects.trim(y, top_db=35)
        if len(y_trim) >= int(0.4 * sr):
            y = y_trim
            info_seg = f"Durasi awal {orig_sec:.2f}s → Trim hening tepi (top_db=35) & Zero-Pad ke 3.00s"
        else:
            info_seg = f"Durasi awal {orig_sec:.2f}s → Zero-Pad ke 3.00s"
        y_3s = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        win_frames = int(np.ceil(target_len / 512))
        best_frame = int(np.argmax(np.convolve(rms, np.ones(win_frames), mode="valid")))
        start = max(0, min(best_frame * 512 - int(0.2 * sr), len(y) - target_len))
        y_3s = y[start : start + target_len]
        t_start = start / sr
        t_end = (start + target_len) / sr
        info_seg = f"Durasi awal {orig_sec:.2f}s → Diambil jendela RMS Peak-Energy ({t_start:.2f}s – {t_end:.2f}s)"

    max_amp = float(np.max(np.abs(y_3s)))
    if max_amp > 0.05:
        y_3s = (y_3s / max_amp) * 0.95

    return y_3s.astype(np.float32), info_seg


def run_inference(
    audio_bytes: bytes,
    filename: str,
    processor: ASTFeatureExtractor,
    model: ASTForAudioClassification,
    device: torch.device,
) -> Dict:
    """Menjalankan validasi sinyal, preprocessing 3 detik, ekstraksi Log-Mel, dan pure argmax."""
    ext = os.path.splitext(filename)[1].lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        t0 = time.perf_counter()
        y_raw = load_audio_robust(tmp_path, target_sr=TARGET_SR)

        if len(y_raw) < int(MIN_DURATION_SEC * TARGET_SR):
            raise ValueError(
                f"Durasi rekaman terlalu pendek ({len(y_raw) / TARGET_SR:.2f} detik). "
                "Rekam suara minimal 1–3 detik."
            )
        if float(np.max(np.abs(y_raw))) < MIN_SIGNAL_AMP:
            raise ValueError(
                "Sinyal audio terdeteksi kosong atau terlalu hening. "
                "Pastikan mikrofon aktif dan ulangi perekaman lebih dekat ke mikrofon."
            )

        y_3s, segment_note = extract_3s_window(y_raw, sr=TARGET_SR, target_len=TARGET_LENGTH)
        inputs = processor(y_3s, sampling_rate=TARGET_SR, return_tensors="pt")
        input_values = inputs["input_values"].to(device)

        with torch.no_grad():
            logits = model(input_values=input_values).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = ID2LABEL.get(pred_idx, str(pred_idx))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        wav_buf = io.BytesIO()
        sf.write(wav_buf, y_3s, TARGET_SR, format="WAV")
        wav_buf.seek(0)

        return {
            "pred_idx": pred_idx,
            "pred_label": pred_label,
            "confidence": float(probs[pred_idx]),
            "probs": {ID2LABEL[i]: float(probs[i]) for i in range(len(ID2LABEL))},
            "y_3s": y_3s,
            "spec": input_values.squeeze(0).cpu().numpy(),
            "wav_3s_bytes": wav_buf.read(),
            "segment_note": segment_note,
            "elapsed_ms": elapsed_ms,
            "device": str(device).upper(),
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def plot_waveform_and_spectrogram(y_3s: np.ndarray, spec: np.ndarray) -> plt.Figure:
    """Membuat visualisasi Waveform 3 detik dan Log-Mel Spectrogram (300 x 128)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), dpi=140)

    t_axis = np.linspace(0, TARGET_DURATION, len(y_3s))
    axes[0].plot(t_axis, y_3s, color="#0D7A8A", linewidth=0.85)
    axes[0].set_title("Waveform Terproses (16 kHz · 3.0 Detik)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Waktu (detik)", fontsize=9.5)
    axes[0].set_ylabel("Amplitudo", fontsize=9.5)
    axes[0].set_xlim(0, TARGET_DURATION)
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].grid(alpha=0.25, linestyle="--")

    im = axes[1].imshow(
        spec.T,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[0, TARGET_DURATION, 0, spec.shape[1]],
    )
    axes[1].set_title("Input AST: Log-Mel Spectrogram (300 × 128)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Waktu (detik)", fontsize=9.5)
    axes[1].set_ylabel("Mel Frequency Bins", fontsize=9.5)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig


def render_followup_guidance(label: str, meta: Dict[str, object]) -> None:
    """Menampilkan rekomendasi tindak lanjut dan tanda bahaya sesuai kelas hasil deteksi."""
    st.markdown("#### 🩺 Panduan Tindak Lanjut & Penanganan Awal")

    st.markdown(
        f"""
        <div class="info-panel">
            <div style="font-weight:700; color:#0B1F2A; margin-bottom:0.25rem;">Kemungkinan Pemicu Umum</div>
            <div style="font-size:0.93rem; color:#334155;">{meta['pemicu_umum']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if label in ("Dry Cough", "Wet Cough"):
        col_care, col_warn = st.columns(2)

        with col_care:
            care_items = "".join(f"<li>{item}</li>" for item in meta["perawatan_mandiri"])
            avoid_items = "".join(f"<li>{item}</li>" for item in meta["hindari"])
            st.markdown(
                f"""
                <div class="care-box">
                    <div class="box-title" style="color:#0D7A8A;">✅ Perawatan Mandiri Awal</div>
                    <ul class="clean-list">{care_items}</ul>
                    <div class="box-title" style="color:#9A5212; margin-top:0.75rem;">⚠️ Hal yang Sebaiknya Dihindari</div>
                    <ul class="clean-list">{avoid_items}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_warn:
            red_items = "".join(f"<li>{flag}</li>" for flag in RED_FLAGS)
            st.markdown(
                f"""
                <div class="alert-box">
                    <div class="box-title" style="color:#B91C1C;">🚨 Segera Periksa ke Dokter Bila:</div>
                    <ul class="clean-list">{red_items}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        care_items = "".join(f"<li>{item}</li>" for item in meta["perawatan_mandiri"])
        st.markdown(
            f"""
            <div class="care-box">
                <div class="box-title" style="color:#0D7A8A;">💡 Saran Perekaman Ulang</div>
                <ul class="clean-list">{care_items}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main():
    st.set_page_config(
        page_title="CoughAST — Skrining & Klasifikasi Suara Batuk",
        page_icon="🫁",
        layout="centered",
    )

    st.markdown(
        """
        <style>
        .hero-box {
            background: linear-gradient(135deg, #0B1F2A 0%, #0D7A8A 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
        }
        .hero-box h2 { margin: 0 0 0.35rem 0; color: #FFFFFF; font-size: 1.55rem; }
        .hero-box p { margin: 0; opacity: 0.92; font-size: 0.95rem; }
        .result-card {
            padding: 1.2rem 1.4rem;
            border-radius: 12px;
            border-left: 6px solid #0D7A8A;
            margin-top: 0.8rem;
            margin-bottom: 1rem;
        }
        .info-panel {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.85rem;
        }
        .care-box {
            background: #F0FDFA;
            border: 1px solid #CCFBF1;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .alert-box {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .box-title {
            font-size: 0.96rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }
        .clean-list {
            margin: 0;
            padding-left: 1.15rem;
            font-size: 0.9rem;
            color: #1E293B;
            line-height: 1.5;
        }
        .clean-list li {
            margin-bottom: 0.35rem;
        }
        </style>
        <div class="hero-box">
            <h2>🫁 Skrining & Klasifikasi Suara Batuk</h2>
            <p>Identifikasi akustik <b>Non-Cough</b>, <b>Dry Cough</b>, dan <b>Wet Cough</b>
            beserta panduan penanganan awal berbasis <i>Audio Spectrogram Transformer</i></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### 🎙️ Panduan Perekaman")
        st.caption(
            "1. Gunakan ruangan yang relatif tenang.\n"
            "2. Posisikan mikrofon sekitar 15–25 cm dari mulut.\n"
            "3. Rekam suara batuk alami berdurasi 2–4 detik."
        )
        with st.expander("⚙️ Pengaturan Sumber Model"):
            custom_model_dir = st.text_input(
                "Folder Lokal / ID Model Hugging Face",
                value=get_configured_model_source(),
                help="Contoh online: namauser/ast-batuk-3kelas | Contoh lokal: Deploy_AST_3Kelas_TVT",
            )
            mode, resolved_path = resolve_model_location(custom_model_dir)
            if mode == "missing":
                st.error(f"Model belum ditemukan di `{resolved_path}`.")
            else:
                st.success(f"Model siap (`{mode}`)")
                st.caption(f"Target: `{resolved_path}`")

    tab_mic, tab_upload = st.tabs(["🎙️ Rekam Mikrofon Langsung", "📂 Unggah File Audio"])

    audio_payload: Optional[Tuple[bytes, str]] = None

    with tab_mic:
        if hasattr(st, "audio_input"):
            mic_audio = st.audio_input("Klik tombol mikrofon untuk mulai dan menghentikan rekaman")
            if mic_audio is not None:
                audio_payload = (mic_audio.getvalue(), "rekaman_mikrofon.wav")
        else:
            st.warning(
                "Versi Streamlit Anda belum memiliki fitur `st.audio_input`. "
                "Perbarui dengan perintah: `pip install -U streamlit>=1.40.0`"
            )

    with tab_upload:
        uploaded = st.file_uploader(
            "Pilih file rekaman audio (.wav, .webm, .ogg, .mp3, .flac, .m4a, .mp4)",
            type=["wav", "webm", "ogg", "mp3", "flac", "m4a", "mp4", "opus"],
        )
        if uploaded is not None:
            fmt = "audio/webm" if uploaded.name.lower().endswith(".webm") else None
            st.audio(uploaded, format=fmt)
            audio_payload = (uploaded.getvalue(), uploaded.name)

    if audio_payload is not None:
        audio_hash = hashlib.md5(audio_payload[0]).hexdigest()
        if st.session_state.get("last_audio_hash") != audio_hash:
            st.session_state.pop("last_result", None)

        if mode == "missing":
            st.error(
                f"Model belum ditemukan di `{resolved_path}`. Buka menu **⚙️ Pengaturan Sumber Model** di sebelah kiri."
            )
            st.stop()

        analyze_clicked = st.button("🔍 Analisis Suara Batuk", type="primary", use_container_width=True)
        if analyze_clicked:
            try:
                with st.spinner("Memproses sinyal audio 3 detik dan menganalisis karakteristik batuk..."):
                    processor, model, device = load_ast_pipeline(mode, resolved_path)
                    st.session_state["last_result"] = run_inference(
                        audio_bytes=audio_payload[0],
                        filename=audio_payload[1],
                        processor=processor,
                        model=model,
                        device=device,
                    )
                    st.session_state["last_audio_hash"] = audio_hash
            except ValueError as val_err:
                st.warning(str(val_err))
            except Exception as exc:
                st.error(f"Terjadi kendala saat memproses audio: {exc}")

        if "last_result" in st.session_state:
            res = st.session_state["last_result"]
            label = res["pred_label"]
            meta = CLASS_INFO[label]
            conf_pct = res["confidence"] * 100.0

            st.markdown(
                f"""
                <div class="result-card" style="background:{meta['bg_color']}; border-left-color:{meta['badge_color']};">
                    <div style="font-size:0.85rem; font-weight:600; color:{meta['badge_color']}; text-transform:uppercase;">
                        Hasil Identifikasi ({res['elapsed_ms']:.0f} ms · {res['device']})
                    </div>
                    <div style="font-size:1.5rem; font-weight:700; color:#13262F; margin:0.2rem 0;">
                        {meta['ringkasan']} — {conf_pct:.2f}%
                    </div>
                    <div style="font-size:0.94rem; color:#1E293B;">
                        {meta['penjelasan']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            render_followup_guidance(label, meta)

            st.markdown("#### 📊 Rincian Probabilitas Kelas (`Softmax`)")
            for cls_name, prob_val in res["probs"].items():
                col_lbl, col_bar, col_val = st.columns([2.2, 5.5, 1.3])
                col_lbl.markdown(f"**{cls_name}**" if cls_name == label else cls_name)
                col_bar.progress(min(max(prob_val, 0.0), 1.0))
                col_val.markdown(f"`{prob_val * 100:.2f}%`")

            with st.expander("🔬 Lihat Detail Sinyal 3.0 Detik & Log-Mel Spectrogram", expanded=True):
                st.caption(res["segment_note"])
                st.audio(res["wav_3s_bytes"], format="audio/wav")
                fig = plot_waveform_and_spectrogram(res["y_3s"], res["spec"])
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)


if __name__ == "__main__":
    main()
