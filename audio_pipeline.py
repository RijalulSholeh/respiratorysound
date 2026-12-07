import numpy as np
import pandas as pd
import librosa
from scipy.signal import butter, sosfiltfilt

SR = 4000
BAND_HZ = (100, 1800)
MIN_SEG_SEC = 0.2
N_FFT, HOP, N_MFCC, N_MELS = 512, 128, 13, 40
FMIN, FMAX = BAND_HZ

def preprocess_audio(file_obj):
    """Load audio, resample ke 4000 Hz, band-pass 100-1800 Hz, dan normalisasi RMS."""
    y, _ = librosa.load(file_obj, sr=SR)
    if BAND_HZ is not None:
        sos = butter(4, BAND_HZ, btype="bandpass", fs=SR, output="sos")
        y = sosfiltfilt(sos, y)
    rms = np.sqrt(np.mean(y ** 2))
    y_norm = (y / rms).astype(np.float32) if rms > 0 else y.astype(np.float32)
    return y_norm

def extract_segment_features(seg):
    """Ekstraksi 36 fitur akustik per siklus (identik dengan notebook)."""
    f = {}
    mf = librosa.feature.mfcc(
        y=seg, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX
    )
    for i in range(N_MFCC):
        f[f"mfcc{i}_mean"] = float(mf[i].mean())
        f[f"mfcc{i}_std"] = float(mf[i].std())

    for nm, fn in [
        ("centroid", librosa.feature.spectral_centroid),
        ("bandwidth", librosa.feature.spectral_bandwidth),
        ("rolloff", librosa.feature.spectral_rolloff)
    ]:
        v = fn(y=seg, sr=SR, n_fft=N_FFT, hop_length=HOP)
        f[f"{nm}_mean"] = float(v.mean())
        f[f"{nm}_std"] = float(v.std())

    fl = librosa.feature.spectral_flatness(y=seg, n_fft=N_FFT, hop_length=HOP)
    z = librosa.feature.zero_crossing_rate(seg, frame_length=N_FFT, hop_length=HOP)
    r = librosa.feature.rms(y=seg, frame_length=N_FFT, hop_length=HOP)

    f["flatness_mean"], f["flatness_std"] = float(fl.mean()), float(fl.std())
    f["zcr_mean"], f["zcr_std"] = float(z.mean()), float(z.std())
    f["rms_mean"], f["rms_std"] = float(r.mean()), float(r.std())
    return f
