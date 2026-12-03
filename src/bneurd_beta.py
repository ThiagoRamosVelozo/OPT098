"""Fachada de compatibilidade em `src/` que delega ao motor centralizado `a.py`.

Mantém as assinaturas utilitárias de `src.bneurd_beta` apontando diretamente para `a.py`,
evitando duplicação de filtros, constantes, extratores de ruído/SNR e seletores ML.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import a as _core
from a import (  # noqa: F401
    BETA_SORTED_FREQS,
    CHANNEL_PRESETS,
    CHEB_SUBBANDS,
    DATA_DIR as RAW_DATA_DIR,
    FS as BETA_SFREQ,
    OCCIPITAL_3,
    OCCIPITAL_5,
    OCCIPITAL_9,
    PROCESSED_DIR as PROCESSED_DATA_DIR,
    analyze,
    butter_bandpass,
    butter_highpass,
    butter_lowpass,
    butter_notch,
    cca_rho,
    chebyshev_subband_filter,
    evaluate_fast_svm,
    evaluate_selectors_and_svm,
    extract_features,
    extract_ml_feature_vectors,
    fbcca_rho_batch as fbcca_rho,
    itr_bpm,
    load_data,
    load_subject,
    mec_inband_noise_variance,
    preprocess,
)
from src.data.denoising import apply_frontal_eog_ssp_mne, extract_explicit_noise_features  # noqa: F401
from src.models.db_afdnet import FBDBAFDNet, precompute_complex_spectrum, run_loso_cross_subject  # noqa: F401

TIME_WINDOWS_SEC: Dict[str, Tuple[float, float]] = {
    "full": (0.0, 3.0),
    "baseline": (0.0, 0.5),
    "stim": (0.5, 2.5),
    "stim_latency": (0.628, 2.628),
    "stim_1s": (0.628, 1.628),
    "rest": (2.5, 3.0),
}


def resolve_channel_indices(
    channels: Union[str, Sequence[int], None] = "all",
    total_channels: int = 64,
) -> List[int]:
    if channels is None or channels == "all":
        return list(range(total_channels))
    if isinstance(channels, str):
        key = channels.lower()
        if key not in CHANNEL_PRESETS:
            raise ValueError(f"Preset desconhecido: {channels}. Use {list(CHANNEL_PRESETS)}.")
        preset = CHANNEL_PRESETS[key]
        return list(range(total_channels)) if preset is None else list(preset)
    return [int(i) for i in channels]


def load_beta_subject(
    subject_id: int = 1,
    channels: Union[str, Sequence[int], None] = "all",
    window: Union[str, Tuple[float, float]] = "full",
    raw_dir: Path = RAW_DATA_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Carrega um participante delegando `load_subject` ao `a.py` e ordenando frequências."""
    eeg_raw, raw_freqs, all_ch_names, suppl = load_subject(Path(raw_dir) / f"S{subject_id}.mat")
    ch_idx = resolve_channel_indices(channels, total_channels=eeg_raw.shape[0])
    t_start, t_end = TIME_WINDOWS_SEC[window] if isinstance(window, str) else (float(window[0]), float(window[1]))
    s0, s1 = int(round(t_start * BETA_SFREQ)), int(round(t_end * BETA_SFREQ))

    order = np.argsort(raw_freqs)
    sorted_freqs = raw_freqs[order]
    eeg_btct = np.transpose(eeg_raw[ch_idx, s0:s1, :, :][:, :, :, order], (2, 3, 0, 1))
    n_b, n_t, n_c, n_s = eeg_btct.shape
    X = eeg_btct.reshape(n_b * n_t, n_c, n_s).astype(np.float32)
    y_class = np.tile(np.arange(n_t, dtype=np.int64), n_b)
    y_freqs = np.tile(sorted_freqs, n_b)
    blocks = np.repeat(np.arange(n_b, dtype=np.int64), n_t)
    meta = {
        "subject_id": f"S{subject_id}",
        "sfreq": BETA_SFREQ,
        "ch_names": [all_ch_names[i] for i in ch_idx],
        "ch_indices": ch_idx,
        "all_ch_names": all_ch_names,
        "freqs": sorted_freqs,
        "window_sec": (t_start, t_end),
        "age": _core._scalar(suppl.get("age")),
        "gender": str(suppl.get("gender", "unknown")),
        "bci_quotient": _core._scalar(suppl.get("bci_quotient")),
        "wide_snr_db": _core._scalar(suppl.get("wide_snr")),
    }
    return X, y_freqs, y_class, blocks, meta
