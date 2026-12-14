"""
Binaural speech enhancement objective evaluation metrics:
  - Binaural PESQ (mean of L & R wideband PESQ)
  - Binaural STOI (mean of L & R STOI)
  - Optional MBSTOI (reusing sibling BCCTN/MBSTOI if available)
  - Joint binaural SNR (dB)
  - Masked Delta-ILD (dB) and wrapped Delta-IPD (rad)
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from pesq import pesq
from pystoi import stoi
from scipy.signal import stft as scipy_stft


def _try_import_mbstoi():
    try:
        from MBSTOI.mbstoi import mbstoi as mbstoi_fn
        return mbstoi_fn
    except ImportError:
        sibling = Path(__file__).resolve().parent.parent / "BCCTN"
        if (sibling / "MBSTOI" / "mbstoi.py").exists():
            sys.path.insert(0, str(sibling))
            try:
                from MBSTOI.mbstoi import mbstoi as mbstoi_fn
                return mbstoi_fn
            except Exception:
                return None
    return None


_MBSTOI_FN = _try_import_mbstoi()


def safe_pesq_mono(ref: np.ndarray, deg: np.ndarray, sr: int = 16000) -> Optional[float]:
    try:
        return float(pesq(sr, ref, deg, "wb"))
    except Exception:
        return None


def binaural_pesq(clean_lr: np.ndarray, enh_lr: np.ndarray, sr: int = 16000) -> Optional[float]:
    """clean_lr, enh_lr: (2, L)"""
    pl = safe_pesq_mono(clean_lr[0], enh_lr[0], sr)
    pr = safe_pesq_mono(clean_lr[1], enh_lr[1], sr)
    if pl is None or pr is None:
        return None
    return 0.5 * (pl + pr)


def binaural_stoi(clean_lr: np.ndarray, enh_lr: np.ndarray, sr: int = 16000) -> float:
    sl = float(stoi(clean_lr[0], enh_lr[0], sr, extended=False))
    sr_val = float(stoi(clean_lr[1], enh_lr[1], sr, extended=False))
    return 0.5 * (sl + sr_val)


def binaural_mbstoi(clean_lr: np.ndarray, enh_lr: np.ndarray, sr: int = 16000) -> Optional[float]:
    if _MBSTOI_FN is None:
        return None
    try:
        return float(_MBSTOI_FN(clean_lr[0], clean_lr[1], enh_lr[0], enh_lr[1], gridcoarseness=1))
    except Exception:
        return None


def binaural_snr(clean_lr: np.ndarray, enh_lr: np.ndarray, eps: float = 1e-12) -> float:
    """Joint left+right scale-preserving SNR in dB."""
    c = clean_lr.astype(np.float64)
    e = enh_lr.astype(np.float64)
    p_sig = np.sum(c ** 2)
    p_err = np.sum((e - c) ** 2)
    return float(10.0 * np.log10((p_sig + eps) / (p_err + eps)))


def binaural_ild_ipd_error(
    clean_lr: np.ndarray,
    enh_lr: np.ndarray,
    sr: int = 16000,
    n_fft: int = 512,
    hop_len: int = 256,
    threshold_db: float = 20.0,
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """
    Compute masked Delta-ILD (dB) and wrapped Delta-IPD (rad in [0, pi]) over
    active speech TF bins (both clean ears within `threshold_db` of per-freq peak).
    """
    noverlap = n_fft - hop_len
    _, _, cl = scipy_stft(clean_lr[0], fs=sr, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
    _, _, cr = scipy_stft(clean_lr[1], fs=sr, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
    _, _, el = scipy_stft(enh_lr[0], fs=sr, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
    _, _, er = scipy_stft(enh_lr[1], fs=sr, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)

    pow_l = np.abs(cl) ** 2 + eps
    pow_r = np.abs(cr) ** 2 + eps
    db_l = 10.0 * np.log10(pow_l)
    db_r = 10.0 * np.log10(pow_r)
    mask = (db_l > (db_l.max(axis=-1, keepdims=True) - threshold_db)) & (
        db_r > (db_r.max(axis=-1, keepdims=True) - threshold_db)
    )
    mask_f = mask.astype(np.float64)
    denom = max(float(mask_f.sum()), 1.0)

    # ILD error (dB)
    ild_c = 20.0 * (np.log10(np.abs(cl) + 1e-6) - np.log10(np.abs(cr) + 1e-6))
    ild_e = 20.0 * (np.log10(np.abs(el) + 1e-6) - np.log10(np.abs(er) + 1e-6))
    delta_ild = float(np.sum(np.abs(ild_c - ild_e) * mask_f) / denom)

    # Wrapped IPD error (rad)
    ipd_c = np.angle(cl * np.conj(cr))
    ipd_e = np.angle(el * np.conj(er))
    diff = np.angle(np.exp(1j * (ipd_c - ipd_e)))
    delta_ipd = float(np.sum(np.abs(diff) * mask_f) / denom)

    return delta_ild, delta_ipd


def compute_binaural_metrics(
    clean_lr: np.ndarray,
    enh_lr: np.ndarray,
    sr: int = 16000,
    with_mbstoi: bool = False,
) -> Dict[str, Optional[float]]:
    delta_ild, delta_ipd = binaural_ild_ipd_error(clean_lr, enh_lr, sr=sr)
    out = {
        "pesq": binaural_pesq(clean_lr, enh_lr, sr=sr),
        "stoi": binaural_stoi(clean_lr, enh_lr, sr=sr),
        "snr": binaural_snr(clean_lr, enh_lr),
        "delta_ild": delta_ild,
        "delta_ipd": delta_ipd,
    }
    if with_mbstoi:
        out["mbstoi"] = binaural_mbstoi(clean_lr, enh_lr, sr=sr)
    return out
