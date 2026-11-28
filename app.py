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

2. Isi file `packages.txt` (khusus deploy online di share.streamlit.io):
   ffmpeg
   libsndfile1
"""

import io
import os
import tempfile
import time
from typing import Dict, Optional, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification, AutoConfig

# =====================================================================
# UBAH BARIS INI JIKA SUDAH UNGGAH MODEL KE HUGGING FACE MODEL HUB
# Contoh: DEFAULT_MODEL_SOURCE = "budi-skripsi/ast-batuk-3kelas"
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

CLASS_INFO: Dict[str, Dict[str, str]] = {
    "Non-Cough": {
        "badge_color": "#4B636E",
        "bg_color": "#F1F5F9",
        "ringkasan": "Bukan Suara Batuk (Non-Cough)",
        "penjelasan": (
            "Sinyal audio teridentifikasi sebagai suara latar, percakapan, napas biasa, "
            "atau bunyi lingkungan tanpa pola ledakan akustik khas batuk."
        ),
    },
    "Dry Cough": {
        "badge_color": "#9A5212",
        "bg_color": "#FEF3C7",
        "ringkasan": "Batuk Kering (Dry Cough)",
        "penjelasan": (
            "Terdeteksi pola ledakan energi vertikal yang tajam dengan jeda bersih "
            "tanpa resonansi getaran mukus atau dahak sekunder."
        ),
    },
    "Wet Cough": {
        "badge_color": "#0D7A8A",
        "bg_color": "#E0F2FE",
        "ringkasan": "Batuk Berdahak (Wet Cough)",
        "penjelasan": (
            "Terdeteksi spektrum energi yang padat dan berlanjut setelah fase ledakan awal, "
            "konsisten dengan karakter getaran lendir atau mukus di saluran napas."
        ),
    },
}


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
        y_raw, _ = librosa.load(tmp_path, sr=TARGET_SR, mono=True)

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


def main():
    st.set_page_config(
        page_title="CoughAST — Klasifikasi Suara Batuk 3 Kelas",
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
        </style>
        <div class="hero-box">
            <h2>🫁 Klasifikasi Audio Batuk 3 Kelas (AST)</h2>
            <p>Deteksi <b>Non-Cough</b>, <b>Dry Cough</b>, dan <b>Wet Cough</b> berbasis
            <i>Audio Spectrogram Transformer</i> (16 kHz · 3 Detik · Pure Argmax)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("⚙️ Konfigurasi Sistem")
        custom_model_dir = st.text_input(
            "Folder Lokal / ID Model Hugging Face",
            value=get_configured_model_source(),
            help="Contoh online: username-anda/ast-batuk-3kelas | Contoh lokal: Deploy_AST_3Kelas_TVT",
        )
        mode, resolved_path = resolve_model_location(custom_model_dir)
        if mode == "missing":
            st.error(f"Model belum ditemukan di `{resolved_path}`.")
            st.caption(
                "Isi dengan ID Model Hugging Face Anda (contoh: `namauser/ast-batuk-3kelas`) "
                "atau letakkan folder `Deploy_AST_3Kelas_TVT` sejajar dengan `app.py`."
            )
        else:
            st.success(f"Sumber model siap (`{mode}`)")
            st.caption(f"Target: `{resolved_path}`")

        st.markdown("### Panduan Perekaman")
        st.caption(
            "1. Gunakan ruangan yang relatif tenang.\n"
            "2. Posisikan mikrofon sekitar 15–25 cm dari mulut.\n"
            "3. Rekam suara batuk alami berdurasi 2–4 detik."
        )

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
            "Pilih file rekaman audio (.wav, .mp3, .ogg, .flac, .webm)",
            type=["wav", "mp3", "ogg", "flac", "webm"],
        )
        if uploaded is not None:
            st.audio(uploaded)
            audio_payload = (uploaded.getvalue(), uploaded.name)

    if audio_payload is not None:
        if mode == "missing":
            st.stop()

        analyze_clicked = st.button("🔍 Analisis Suara Batuk", type="primary", use_container_width=True)
        if analyze_clicked:
            try:
                with st.spinner("Memuat model AST dan mengekstraksi fitur Log-Mel 3 detik..."):
                    processor, model, device = load_ast_pipeline(mode, resolved_path)
                    res = run_inference(
                        audio_bytes=audio_payload[0],
                        filename=audio_payload[1],
                        processor=processor,
                        model=model,
                        device=device,
                    )

                label = res["pred_label"]
                meta = CLASS_INFO[label]
                conf_pct = res["confidence"] * 100.0

                st.markdown(
                    f"""
                    <div class="result-card" style="background:{meta['bg_color']}; border-left-color:{meta['badge_color']};">
                        <div style="font-size:0.85rem; font-weight:600; color:{meta['badge_color']}; text-transform:uppercase;">
                            Hasil Prediksi (Pure Argmax · {res['elapsed_ms']:.0f} ms · {str(device).upper()})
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

                st.markdown("#### Distribusi Probabilitas Kelas (`Softmax`)")
                for cls_name, prob_val in res["probs"].items():
                    col_lbl, col_bar, col_val = st.columns([2.2, 5.5, 1.3])
                    col_lbl.markdown(f"**{cls_name}**" if cls_name == label else cls_name)
                    col_bar.progress(min(max(prob_val, 0.0), 1.0))
                    col_val.markdown(f"`{prob_val * 100:.2f}%`")

                st.markdown("#### Segmen Audio 3.0 Detik & Representasi Spektrogram")
                st.caption(res["segment_note"])
                st.audio(res["wav_3s_bytes"], format="audio/wav")

                fig = plot_waveform_and_spectrogram(res["y_3s"], res["spec"])
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                st.info(
                    "Catatan: Sistem ini dirancang sebagai alat bantu skrining akustik awal pada penelitian "
                    "skripsi dan tidak menggantikan pemeriksaan klinis oleh tenaga medis profesional."
                )

            except ValueError as val_err:
                st.warning(str(val_err))
            except Exception as exc:
                st.error(f"Terjadi kendala saat memproses audio: {exc}")


if __name__ == "__main__":
    main()
