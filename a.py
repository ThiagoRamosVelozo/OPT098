# -*- coding: utf-8 -*-
"""
Motor Centralizado do Pipeline BETA (SSVEP-BCI) — MNE, Denoising, CCA/FBCCA, Features, ML e Relatórios (01 a 05).

Centraliza em um único módulo todas as rotinas detalhadas de diagnóstico, figuras por canal occipital,
extração de características (incluindo separação explícita dos ruídos em features), seleção/classificação ML,
e a geração separada em 5 etapas (01 a 05) tanto de:
  - Relatórios detalhados em Markdown (`relatorios/01_*.md` a `05_*.md` + figuras em `relatorios/figs/`);
  - Notebooks Jupyter executados (`notebooks/tutoriais_beta/01_*.ipynb` a `05_*.ipynb`).

As 5 Etapas Separadas:
  [01] CARREGAMENTO E ESTRUTURA       .mat -> mne.EpochsArray (160 trials = 4 blocos x 40 alvos), auditoria suppl_info
  [02] PRÉ-PROCESSAMENTO E FILTRAGEM  CAR + Butterworth (6-80 Hz) + Chebyshev Filter Bank (8-64, 16-64, 24-64 Hz) + latência
                                      -> grades 3x3 ANTES x DEPOIS por canal occipital e janelas ruído x estímulo
  [03] VISUALIZAÇÕES, CCA/FBCCA E SNR CCA/FBCCA multi-janela, ITR de Wolpaw, validação exata da SNR contra o .mat
                                      -> espectro 3x3 com 5 harmônicos, barras de rho, hits x misses por canal e alvo
  [04] EXTRAÇÃO E FEATURES DE RUÍDO   FMD, FMN, MMDF, MMNF + ruídos separados (EOG <8Hz, EMG >64Hz, Basal, MEC in-band)
                                      + matrizes SNR/harmônicos por sub-banda -> CSVs e tabelas hit x miss
  [05] POPULAÇÃO, SELEÇÃO E ML (SVM)  Consolidação multi-sujeito, curvas populacionais (ITR x janela, SNR x ITR),
                                      seletores (VarianceThreshold, SelectKBest, SelectPercentile, RFE) + SVM (64/9/5/3 ch)
"""

from __future__ import annotations

import ast
import base64
import contextlib
import gc
import io
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_LOCAL_CACHE = Path(__file__).resolve().parent / "experiments" / "results" / ".cache"
_LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_CACHE))
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(_LOCAL_CACHE))

import matplotlib
if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.time_frequency import psd_array_welch
from scipy import io as sio
from scipy import linalg, signal
from sklearn.decomposition import PCA
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    SelectPercentile,
    VarianceThreshold,
    f_classif,
)
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

mne.set_log_level("WARNING")

# %% [0] Configurações Globais Centralizadas -----------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("BETA_DIR", str(PROJECT_ROOT / "data" / "raw")))
OUT_DIR = Path(os.environ.get("BETA_OUT", str(PROJECT_ROOT / "experiments" / "results" / "beta_out")))
REPORTS_DIR = Path(os.environ.get("BETA_REPORTS", str(PROJECT_ROOT / "relatorios")))
FIG_DIR = REPORTS_DIR / "figs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks" / "tutoriais_beta"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SUBJECTS = list(range(1, 16))                 # S1..S15 (estímulo de 2 s); processa automaticamente os presentes em DATA_DIR
SAMPLE_SUBJECT = 1                            # sujeito demonstrativo passo a passo nas figuras detalhadas
SAMPLE_TRIAL = 0                              # trial demonstrativo nas figuras de amostra (0..159)
OVERWRITE = False                             # False = reutiliza cache salvo se CONFIG_ID for idêntico
SHOW_FIGS = False                             # True ao rodar interativamente em notebook; False em lote
AUTO_DOWNLOAD = os.environ.get("BETA_DOWNLOAD", "0") == "1"

FIGSHARE_API = "https://api.figshare.com/v2/articles/12264401"
KNOWN_FILES = {
    f"S{n}.mat": f"https://ndownloader.figshare.com/files/{fid}"
    for n, fid in zip(
        range(1, 16),
        [
            22620932, 22620938, 22620944, 22620947, 22620950,
            22620956, 22621247, 22618196, 22620971, 22620983,
            22620986, 22620989, 22620992, 22620995, 22620998,
        ],
    )
}
HEADERS = {"User-Agent": "OPT098-BETA-Downloader/1.0"}

# Parâmetros físicos do Dataset BETA (Liu et al., 2020)
FS = 250
PRE_S = 0.5
POST_S = 0.5
LATENCY_SAMPLES = 32                          # 32 amostras = 128 ms (~130 ms estimados na seção 4.3 do artigo)
LATENCY_S = LATENCY_SAMPLES / FS

# Parâmetros de Pré-processamento e Denoising (Artigos BETA e DB-AFDNet)
BP_LOW, BP_HIGH, BP_ORDER = 6.0, 80.0, 4      # passa-banda padrão do artigo BETA (seção 4.4.2) para CCA sem filter bank
CHEB_SUBBANDS = [(8.0, 64.0), (16.0, 64.0), (24.0, 64.0)]  # 3 sub-bandas Chebyshev Tipo I do FB-DB-AFDNet (teto 64 Hz anti-EMG)
APPLY_CAR = True                              # referência de média comum (aplicada apenas quando há >= 32 canais)
ARTIFACT_PTP_UV = 200.0                       # limiar pico-a-pico (µV) para sinalização de artefatos nos occipitais
REJECT_ARTIFACTS = False

# Parâmetros de CCA / FBCCA / ITR / SNR
CCA_NH = 5
CCA_WINDOW_S = 1.0
CCA_WINDOWS = [round(0.2 * k, 1) for k in range(1, 11)]  # 0.2s a 2.0s (compatível com S1-S15 e S16-S70)
GAZE_SHIFT_S = 0.55
SNR_DF = 0.2
BCI_MU, BCI_SIGMA = -13.78, 2.31
FEATURE_BAND = (7.0, 80.0)

FALLBACK_CH_NAMES = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
    "CZ", "C2", "C4", "C6", "T8", "M1", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "TP8", "M2", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3",
    "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
]
OCCIPITAL_9 = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]
OCCIPITAL_5 = ["POZ", "PO3", "PO4", "OZ", "O1"]
OCCIPITAL_3 = ["O1", "OZ", "O2"]

CHANNEL_PRESETS: Dict[str, Optional[List[int]]] = {
    "all": None,
    "9ch": [47, 53, 54, 55, 56, 57, 60, 61, 62],
    "5ch": [55, 54, 56, 61, 60],
    "3ch": [60, 61, 62],
    "oz": [61],
}
BETA_SORTED_FREQS = np.round(np.arange(8.0, 16.0, 0.2), 1)

FALLBACK_FREQS = np.concatenate((
    np.round(np.arange(8.6, 15.8 + 1e-9, 0.2), 1),
    np.round(np.arange(8.0, 8.4 + 1e-9, 0.2), 1),
))

CONFIG_ID = json.dumps(
    {
        "BP_LOW": BP_LOW, "BP_HIGH": BP_HIGH, "BP_ORDER": BP_ORDER,
        "CHEB_SUBBANDS": CHEB_SUBBANDS, "APPLY_CAR": APPLY_CAR,
        "LATENCY_SAMPLES": LATENCY_SAMPLES, "ARTIFACT_PTP_UV": ARTIFACT_PTP_UV,
        "REJECT_ARTIFACTS": REJECT_ARTIFACTS, "CCA_NH": CCA_NH,
        "CCA_WINDOW_S": CCA_WINDOW_S, "CCA_WINDOWS": CCA_WINDOWS,
        "GAZE_SHIFT_S": GAZE_SHIFT_S, "SNR_DF": SNR_DF, "FEATURE_BAND": FEATURE_BAND,
        "VERSION": "centralized_v2",
    },
    sort_keys=True,
)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def _ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# %% [1] ETAPA 1 - CARREGAMENTO E AUDITORIA DA ESTRUTURA -----------------------

def local_index(data_dir: Path = DATA_DIR) -> Dict[int, Path]:
    """Retorna {n: caminho} de todos os S{n}.mat encontrados em `data_dir`."""
    idx: Dict[int, Path] = {}
    if data_dir.exists():
        for p in data_dir.rglob("*.mat"):
            m = re.fullmatch(r"s(\d+)\.mat", p.name.lower())
            if m:
                idx[int(m[1])] = p
    return idx


def _figshare_files() -> Dict[str, Tuple[str, int]]:
    try:
        req = urllib.request.Request(FIGSHARE_API, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as r:
            return {f["name"]: (f["download_url"], f["size"]) for f in json.load(r).get("files", [])}
    except Exception:
        return {}


def _download(name: str, urls: Sequence[str], size: int = 0, data_dir: Path = DATA_DIR) -> bool:
    data_dir.mkdir(parents=True, exist_ok=True)
    dest, part = data_dir / name, data_dir / (name + ".part")
    for url in urls:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            if size and part.stat().st_size != size:
                raise IOError(f"tamanho {part.stat().st_size} != esperado {size}")
            os.replace(part, dest)
            return True
        except Exception:
            part.unlink(missing_ok=True)
    return False


def ensure_data(subjects: Sequence[int], data_dir: Path = DATA_DIR, auto_download: bool = AUTO_DOWNLOAD) -> Dict[int, Path]:
    """Localiza S{n}.mat em `data_dir` e opcionalmente baixa os ausentes se `auto_download=True`."""
    idx = local_index(data_dir)
    missing = [n for n in subjects if n not in idx]
    if missing and auto_download:
        api = _figshare_files()
        for n in missing:
            name = f"S{n}.mat"
            urls = [api[name][0]] if name in api else []
            if name in KNOWN_FILES and KNOWN_FILES[name] not in urls:
                urls.append(KNOWN_FILES[name])
            if urls:
                _download(name, urls, api[name][1] if name in api else 0, data_dir=data_dir)
        idx = local_index(data_dir)
    return idx


def _scalar(v: Any) -> float:
    try:
        arr = np.asarray(v, dtype=float)
        return float(np.nanmean(arr)) if arr.size else float("nan")
    except Exception:
        return float("nan")


def load_subject(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """Lê `S*.mat` (v5 ou HDF5 v7.3). Retorna `(eeg_uV, target_freqs, ch_names, suppl_dict)`."""
    freqs, ch_names, suppl = None, None, {}
    try:
        m = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
        d = m["data"]
        eeg = np.asarray(d.EEG, dtype=np.float64)
        info = getattr(d, "suppl_info", None)
        if info is not None:
            suppl = {k: getattr(info, k) for k in getattr(info, "_fieldnames", [])}
            try:
                freqs = np.asarray(info.freqs, dtype=float).ravel()
            except Exception:
                pass
            try:
                ch_names = [str(r[3]).strip().upper() for r in np.asarray(info.chan, dtype=object)]
            except Exception:
                pass
    except NotImplementedError:
        import h5py
        with h5py.File(path, "r") as f:
            eeg = np.array(f["data"]["EEG"], dtype=np.float64).T
            try:
                freqs = np.array(f["data"]["suppl_info"]["freqs"], dtype=float).ravel()
            except Exception:
                pass

    assert eeg.ndim == 4, f"Esperava tensor 4D (canais, amostras, blocos, alvos), recebeu {eeg.shape}"
    if freqs is None or freqs.size != eeg.shape[3]:
        freqs = FALLBACK_FREQS.copy()
    if ch_names is None or len(ch_names) != eeg.shape[0]:
        ch_names = list(FALLBACK_CH_NAMES)
    if "srate" in suppl:
        assert int(np.ravel(suppl["srate"])[0]) == FS
    return eeg, np.round(np.asarray(freqs, dtype=float), 1), ch_names, suppl


def build_epochs(eeg: np.ndarray, target_freqs: np.ndarray, ch_names: List[str]) -> mne.EpochsArray:
    """Converte `eeg` `(64, T, blocos, alvos)` em µV para `mne.EpochsArray` (em Volts, `tmin=-0.5s`)."""
    n_ch, n_samp, n_blocks, n_targets = eeg.shape
    n_trials = n_blocks * n_targets
    data = np.transpose(eeg, (2, 3, 0, 1)).reshape(n_trials, n_ch, n_samp) * 1e-6
    metadata = pd.DataFrame({
        "trial": np.arange(n_trials),
        "block": np.repeat(np.arange(n_blocks), n_targets),
        "target": np.tile(np.arange(n_targets), n_blocks),
    })
    metadata["freq"] = target_freqs[metadata["target"].to_numpy()]
    info = mne.create_info(ch_names=ch_names, sfreq=FS, ch_types="eeg")
    events = np.column_stack([
        np.arange(n_trials) * n_samp,
        np.zeros(n_trials, int),
        metadata["target"].to_numpy() + 1,
    ])
    event_id = {f"{f:.1f}Hz": k + 1 for k, f in enumerate(target_freqs)}
    return mne.EpochsArray(data, info, events=events, event_id=event_id, tmin=-PRE_S, metadata=metadata, baseline=None)


def load_data(n: int, path: Optional[Path] = None) -> SimpleNamespace:
    """Executa a Etapa 1 completa para o sujeito `S{n}` e retorna o namespace `d`."""
    if path is None:
        idx = ensure_data([n])
        if n not in idx:
            raise FileNotFoundError(f"S{n}.mat não encontrado em {DATA_DIR}")
        path = idx[n]
    eeg, target_freqs, ch_names, suppl = load_subject(path)
    n_ch, n_samp, n_blocks, n_targets = eeg.shape
    stim_s = n_samp / FS - PRE_S - POST_S
    return SimpleNamespace(
        n=n,
        path=path,
        eeg_raw_4d=eeg,
        shape=eeg.shape,
        target_freqs=target_freqs,
        ch_names=ch_names,
        suppl=suppl,
        n_ch=n_ch,
        n_blocks=n_blocks,
        n_targets=n_targets,
        stim_s=stim_s,
        n_stim=int(round(stim_s * FS)),
        occ_idx=[ch_names.index(c) for c in OCCIPITAL_9 if c in ch_names],
        occ5_idx=[ch_names.index(c) for c in OCCIPITAL_5 if c in ch_names],
        occ3_idx=[ch_names.index(c) for c in OCCIPITAL_3 if c in ch_names],
        epochs_raw=build_epochs(eeg, target_freqs, ch_names),
    )


def describe(d: SimpleNamespace, verbose: bool = True) -> str:
    """Formata (e opcionalmente imprime) o diagnóstico estrutural detalhado da Etapa 1."""
    ep = d.epochs_raw
    n_ch, n_samp, n_blocks, n_targets = d.shape
    raw_uV = ep.get_data() * 1e6
    lines = [
        "=" * 66,
        f"S{d.n}: ESTRUTURA DETALHADA DO TENSOR data.EEG E METADADOS",
        "=" * 66,
        f"shape bruto ......... {d.shape}  = (canais, amostras, blocos, alvos)",
        f"canais .............. {n_ch}  (primeiros: {d.ch_names[:4]} ... últimos: {d.ch_names[-3:]})",
        f"amostras/epoch ...... {n_samp}  -> {n_samp / FS:.2f} s a {FS} Hz ({PRE_S:.1f} s pré + {d.stim_s:.1f} s estímulo + {POST_S:.1f} s pós)",
        f"blocos x alvos ...... {n_blocks} blocos x {n_targets} alvos = {len(ep)} trials",
        f"frequências-alvo .... {d.target_freqs.min():.1f} a {d.target_freqs.max():.1f} Hz (ordem nativa: {d.target_freqs[0]:.1f} ... {d.target_freqs[-1]:.1f} Hz)",
        f"faixa amplitude ..... [{raw_uV.min():.2f}, {raw_uV.max():.2f}] µV | NaN={int(np.isnan(raw_uV).sum())} | Inf={int(np.isinf(raw_uV).sum())}",
        f"9 canais occipitais . {[d.ch_names[i] for i in d.occ_idx]} (índices {d.occ_idx})",
        f"idade / gênero ...... {_scalar(d.suppl.get('age')):.1f} anos / {d.suppl.get('gender', 'N/D')}",
        f"suppl_info oficial .. Narrow SNR={_scalar(d.suppl.get('narrow_snr')):.2f} dB | Wide SNR={_scalar(d.suppl.get('wide_snr')):.2f} dB | BCI Quotient={_scalar(d.suppl.get('bci_quotient')):.1f}",
    ]
    txt = "\n".join(lines)
    if verbose:
        print(txt)
    return txt


def plot_stage1_overview(subjects_ns: Sequence[SimpleNamespace], sample_d: SimpleNamespace, show: Optional[bool] = None) -> Path:
    """Figura 1a: Perfil de Quociente BCI / Wide SNR dos voluntários locais e traçado bruto em OZ."""
    _ensure_dirs()
    if show is None:
        show = SHOW_FIGS
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))

    names = [f"S{s.n}" for s in subjects_ns]
    bci_vals = [_scalar(s.suppl.get("bci_quotient")) for s in subjects_ns]
    snr_vals = [_scalar(s.suppl.get("wide_snr")) for s in subjects_ns]

    axes[0].bar(names, bci_vals, color="tab:blue", alpha=0.85)
    axes[0].axhline(100.0, color="tab:red", ls="--", lw=1.0, label="Média Populacional (100)")
    for i, (bq, sw) in enumerate(zip(bci_vals, snr_vals)):
        axes[0].text(i, bq + 1.5, f"{sw:.1f}dB", ha="center", fontsize=7.5)
    axes[0].set_ylabel("BCI Quotient (rótulo = Wide SNR)")
    axes[0].set_title("Qualidade Fisiológica por Voluntário (suppl_info oficial)")
    axes[0].legend(fontsize=8)

    oz_idx = sample_d.ch_names.index("OZ")
    times = sample_d.epochs_raw.times
    sig_oz = sample_d.epochs_raw.get_data()[SAMPLE_TRIAL, oz_idx] * 1e6
    f0 = float(sample_d.epochs_raw.metadata["freq"].iloc[SAMPLE_TRIAL])

    axes[1].plot(times, sig_oz, color="0.2", lw=0.9)
    axes[1].axvspan(-PRE_S, 0.0, color="tab:red", alpha=0.12, label="Pré-estímulo (-0.5 a 0.0s)")
    axes[1].axvspan(0.0, LATENCY_S, color="tab:purple", alpha=0.18, label="Latência visual (0 a 128ms)")
    axes[1].axvspan(LATENCY_S, sample_d.stim_s, color="tab:green", alpha=0.12, label="Janela útil SSVEP")
    axes[1].axvspan(sample_d.stim_s, sample_d.stim_s + POST_S, color="tab:orange", alpha=0.12, label="Pós-estímulo")
    axes[1].axvline(0.0, color="tab:red", ls="--", lw=0.9)
    axes[1].set_xlabel("Tempo (s) — 0 = início do estímulo")
    axes[1].set_ylabel("Amplitude (µV)")
    axes[1].set_title(f"S{sample_d.n}, Trial {SAMPLE_TRIAL} (Alvo {f0:.1f} Hz) — Canal OZ Bruto")
    axes[1].legend(loc="upper right", fontsize=7.5)

    out_path = FIG_DIR / f"S{sample_d.n}_1a_visao_geral_sujeitos.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# %% [2] ETAPA 2 - PRÉ-PROCESSAMENTO, CAR E CHEBYSHEV FILTER BANK --------------

def butter_bandpass(data: np.ndarray, lowcut: float, highcut: float, fs: float = FS, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    sos = signal.butter(order, [lowcut / nyq, highcut / nyq], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def butter_lowpass(data: np.ndarray, highcut: float, fs: float = FS, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    sos = signal.butter(order, highcut / nyq, btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def butter_highpass(data: np.ndarray, lowcut: float, fs: float = FS, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    sos = signal.butter(order, lowcut / nyq, btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def butter_notch(data: np.ndarray, cutoff: float = 50.0, var: float = 1.0, fs: float = FS, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    sos = signal.iirfilter(order, [(cutoff - var) / nyq, (cutoff + var) / nyq], btype="bandstop", ftype="butter", output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def chebyshev_subband_filter(
    X: np.ndarray,
    subbands: Sequence[Tuple[float, float]] = CHEB_SUBBANDS,
    fs: float = FS,
) -> np.ndarray:
    """Banco de filtros Chebyshev Tipo I de corte abrupto (40 dB) usado no FBCCA e FB-DB-AFDNet.

    Entrada:
        X: `(trials, canais, T)` em µV (de preferência o epoch inteiro antes do recorte de borda).
    Saída:
        fb_X: `(trials, n_subbands, canais, T)` em µV.
    """
    nyq = 0.5 * fs
    out = np.zeros((X.shape[0], len(subbands), X.shape[1], X.shape[2]), dtype=np.float64)
    for sb_idx, (f_low, f_high) in enumerate(subbands):
        wp = [f_low / nyq, f_high / nyq]
        ws = [max(0.5, f_low - 2.0) / nyq, min(nyq - 1.0, f_high + 8.0) / nyq]
        n_ord, wn = signal.cheb1ord(wp, ws, gpass=3.0, gstop=40.0)
        sos = signal.cheby1(n_ord, 0.5, wn, btype="bandpass", output="sos")
        out[:, sb_idx, :, :] = signal.sosfiltfilt(sos, X, axis=-1)
    return out


def occ_grid(d: SimpleNamespace, title: str, sharex: bool = True, sharey: bool = False):
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 7.5), sharex=sharex, sharey=sharey, squeeze=False)
    axes_flat = axes.ravel()
    for ax, ci in zip(axes_flat, d.occ_idx):
        ax.set_title(d.ch_names[ci], fontsize=9, fontweight="bold")
    for ax in axes_flat[len(d.occ_idx):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11.5)
    return fig, axes_flat[: len(d.occ_idx)]


def _finish_fig(fig: plt.Figure, name: str, show: Optional[bool] = None) -> Path:
    _ensure_dirs()
    if show is None:
        show = SHOW_FIGS
    out_path = FIG_DIR / f"{name}.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def sample_position(d: SimpleNamespace, trial: int) -> int:
    pos = np.flatnonzero(d.meta["trial"].to_numpy() == trial)
    return int(pos[0]) if len(pos) else 0


def preprocess(d: SimpleNamespace) -> SimpleNamespace:
    """ETAPA 2: CAR + Butterworth (6-80 Hz) + Chebyshev Filter Bank (3 sub-bandas 8-64/16-64/24-64 Hz) + recortes."""
    tmin_c = LATENCY_S
    tmax_c = tmin_c + (d.n_stim - 1) / FS
    epochs_raw = d.epochs_raw

    # (a) Dados nativos (0 a stim_s sem latência) para reproduzir exatamente o cálculo de SNR do artigo BETA
    epochs_nat = epochs_raw.copy().crop(tmin=0.0, tmax=(d.n_stim - 1) / FS)

    # (b) CAR (somente quando temos a touca completa de 64 canais) + passa-banda 6-80 Hz no epoch completo
    epochs_car = epochs_raw.copy()
    if APPLY_CAR and d.n_ch >= 32:
        epochs_car.set_eeg_reference("average", projection=False)

    epochs_filt = epochs_car.copy()
    epochs_filt.filter(
        l_freq=BP_LOW, h_freq=BP_HIGH, method="iir", phase="zero",
        iir_params=dict(order=BP_ORDER, ftype="butter"),
    )
    epochs_stim = epochs_filt.copy().crop(tmin=tmin_c, tmax=tmax_c)

    # (c) Banco de Filtros Chebyshev Tipo I (8-64, 16-64, 24-64 Hz) aplicado antes do recorte para zero efeito de borda
    X_car_full_uV = epochs_car.get_data() * 1e6  # (trials, 64, n_samp)
    s0 = int(round((PRE_S + LATENCY_S) * FS))
    s1 = s0 + d.n_stim
    fb_full_uV = chebyshev_subband_filter(X_car_full_uV, subbands=CHEB_SUBBANDS, fs=FS)
    X_fb_stim = fb_full_uV[:, :, :, s0:s1]       # (trials, 3, 64, n_stim)

    X_raw_full = epochs_raw.get_data() * 1e6
    X_stim = epochs_stim.get_data() * 1e6
    assert X_stim.shape[-1] == d.n_stim

    ptp = np.ptp(X_stim[:, d.occ_idx], axis=-1).max(axis=1)
    bad = ptp > ARTIFACT_PTP_UV
    d.n_bad = int(bad.sum())

    if REJECT_ARTIFACTS and bad.any():
        keep = np.flatnonzero(~bad)
        epochs_raw, epochs_nat, epochs_filt, epochs_stim = (
            e[keep] for e in (epochs_raw, epochs_nat, epochs_filt, epochs_stim)
        )
        X_raw_full, X_car_full_uV = X_raw_full[keep], X_car_full_uV[keep]
        X_stim, X_fb_stim, ptp = X_stim[keep], X_fb_stim[keep], ptp[keep]

    d.epochs_raw, d.epochs_nat, d.epochs_filt, d.epochs_stim = epochs_raw, epochs_nat, epochs_filt, epochs_stim
    d.X_raw_full = X_raw_full
    d.X_car_full = X_car_full_uV
    d.X_stim = X_stim
    d.X_fb_stim = X_fb_stim
    d.X_nat = epochs_nat.get_data() * 1e6
    d.ptp = ptp
    d.meta = epochs_stim.metadata
    d.labels = d.meta["target"].to_numpy()
    d.blocks = d.meta["block"].to_numpy()
    d.tmin_c, d.tmax_c = tmin_c, tmax_c
    return d


def plot_preprocessing(d: SimpleNamespace, trial: int = SAMPLE_TRIAL, show: Optional[bool] = None) -> List[Path]:
    """Gera as figuras 2a (tempo 3x3), 2b (PSD 3x3) e 2c (comparação ruído pré/pós vs estímulo SSVEP)."""
    pos = sample_position(d, trial)
    f0 = float(d.meta["freq"].iloc[pos])
    times = d.epochs_raw.times
    before = d.epochs_raw.get_data()[pos] * 1e6
    after_cheb = chebyshev_subband_filter(d.X_car_full[pos : pos + 1], subbands=[(8.0, 64.0)], fs=FS)[0, 0]
    what = f"S{d.n}, trial {trial}, alvo {f0:.1f} Hz"
    saved: List[Path] = []

    # 2a - Domínio do tempo (grade 3x3 por canal occipital)
    fig, axes = occ_grid(d, f"{what} — ANTES (cinza: bruto) x DEPOIS (azul: CAR + Chebyshev 8-64 Hz) — Tempo")
    for ax, ci in zip(axes, d.occ_idx):
        ax.plot(times, before[ci], color="0.65", lw=0.8, label="Antes (3-100 Hz nativo)")
        ax.plot(times, after_cheb[ci], color="tab:blue", lw=0.85, label="Depois (CAR + Cheb 8-64 Hz)")
        ax.axvspan(d.tmin_c, d.tmax_c, color="orange", alpha=0.10)
        ax.axvline(0.0, color="tab:red", ls="--", lw=0.8)
        ax.set_xlabel("t (s) — 0 = onset", fontsize=8)
        ax.set_ylabel("µV", fontsize=8)
    axes[0].legend(fontsize=7)
    saved.append(_finish_fig(fig, f"S{d.n}_2a_antes_depois_tempo", show=show))

    # 2b - Domínio da frequência (grade 3x3 PSD de Welch antes x depois, destacando corte de EOG <8Hz e EMG >64Hz)
    n_per_seg = min(2 * FS, before.shape[-1])
    kw = dict(sfreq=FS, fmin=0.5, fmax=110.0, n_fft=4 * FS, n_per_seg=n_per_seg, n_overlap=n_per_seg // 2, window="hann", verbose=False)
    psd_b, freqs = psd_array_welch(before[None], **kw)
    psd_a, _ = psd_array_welch(after_cheb[None], **kw)
    fig, axes = occ_grid(d, f"{what} — ANTES (cinza) x DEPOIS (azul: suprime EOG <8Hz e EMG >64Hz) — Espectro")
    for ax, ci in zip(axes, d.occ_idx):
        ax.semilogy(freqs, np.maximum(psd_b[0, ci], 1e-6), color="0.65", lw=1.0, label="Antes")
        ax.semilogy(freqs, np.maximum(psd_a[0, ci], 1e-6), color="tab:blue", lw=1.0, label="Depois (Cheb 8-64 Hz)")
        ax.axvspan(8.0, 64.0, color="tab:green", alpha=0.07)
        for h in range(1, CCA_NH + 1):
            if h * f0 <= 105:
                ax.axvline(h * f0, color="tab:orange", ls=":", lw=0.9)
        ax.set_xlabel("Hz", fontsize=8)
        ax.set_ylabel("µV²/Hz", fontsize=8)
    axes[0].legend(fontsize=7)
    saved.append(_finish_fig(fig, f"S{d.n}_2b_antes_depois_espectro", show=show))

    # 2c - Comparação das janelas sem estímulo (pré e pós-latência) vs janela com estímulo SSVEP (roteiro BNEURD)
    pre_seg = d.X_car_full[:, d.occ_idx, 0:125]
    stim_seg = d.X_fb_stim[:, 0, d.occ_idx, :]
    post_start = int(round((PRE_S + d.stim_s + LATENCY_S) * FS))
    post_seg = d.X_car_full[:, d.occ_idx, post_start:]
    f_demo = 10.0
    k_demo = int(np.argmin(np.abs(d.target_freqs - f_demo)))
    tr_mask = d.labels == k_demo
    f_real = float(d.target_freqs[k_demo])

    fig, axes_w = plt.subplots(1, 3, figsize=(13.5, 3.8), sharey=True)
    for ax, (w_title, seg, col) in zip(
        axes_w,
        [
            ("Pré-estímulo (-0.5 a 0.0s) [Ruído]", pre_seg, "0.45"),
            ("Estímulo Ativo (0.13 a 2.0s) [SSVEP]", stim_seg, "tab:blue"),
            ("Pós-estímulo (2.0 a 2.5s) [Descanso]", post_seg, "0.45"),
        ],
    ):
        sig_avg = seg[tr_mask].mean(axis=(0, 1))
        amps = np.abs(np.fft.rfft(sig_avg, n=1250)) / len(sig_avg) * 2.0
        f_ax = np.fft.rfftfreq(1250, d=1.0 / FS)
        m = (f_ax >= 5.0) & (f_ax <= 45.0)
        ax.plot(f_ax[m], amps[m], color=col, lw=1.2)
        ax.axvline(f_real, color="tab:green", ls="--", lw=1.1, label=f"1f = {f_real:.1f} Hz")
        ax.axvline(2 * f_real, color="tab:orange", ls=":", lw=1.0, label=f"2f = {2*f_real:.1f} Hz")
        ax.set_title(w_title, fontsize=9.5)
        ax.set_xlabel("Frequência (Hz)")
        ax.legend(fontsize=8)
    axes_w[0].set_ylabel("Amplitude FFT Média (µV)")
    fig.suptitle(f"S{d.n} — Comprovação Espectral: Ruído Basal vs. Evocação SSVEP (Alvo {f_real:.1f} Hz)", fontsize=11)
    saved.append(_finish_fig(fig, f"S{d.n}_2c_janelas_ruido_vs_ssvep", show=show))
    return saved


# %% [3] ETAPA 3 - CCA, FBCCA, ITR, VALIDAÇÃO DE SNR E VISUALIZAÇÕES -----------

def build_cca_refs(freqs: Sequence[float], n: int, nh: int = CCA_NH) -> List[np.ndarray]:
    """Base ortonormal (QR) de senos/cossenos harmônicos para cada frequência-alvo."""
    t = np.arange(n) / FS
    bases = []
    for f in freqs:
        Y = np.column_stack([fn(2 * np.pi * h * f * t) for h in range(1, nh + 1) for fn in (np.sin, np.cos)])
        Y -= Y.mean(0)
        bases.append(np.linalg.qr(Y, mode="reduced")[0])
    return bases


def cca_rho(X_tc: np.ndarray, bases: Sequence[np.ndarray]) -> np.ndarray:
    """Maior correlação canônica entre `X_tc` `(T, canais)` e cada base ortonormal."""
    Qx = np.linalg.qr(X_tc - X_tc.mean(0), mode="reduced")[0]
    return np.array([np.linalg.svd(Qx.T @ Q, compute_uv=False)[0] for Q in bases])


def fbcca_rho(X_sb_ct: np.ndarray, bases: Sequence[np.ndarray]) -> np.ndarray:
    """Combinação ponderada das correlações canônicas nas sub-bandas Chebyshev: sum_m w(m) * rho_m^2."""
    n_sb = X_sb_ct.shape[0]
    weights = [math.pow(m, -1.25) + 0.25 for m in range(1, n_sb + 1)]
    combined = np.zeros(len(bases), dtype=np.float64)
    for m_idx in range(n_sb):
        r = cca_rho(X_sb_ct[m_idx].T, bases)
        combined += weights[m_idx] * (r ** 2)
    return combined


def itr_bpm(M: int, P: float, T: float) -> float:
    """ITR de Wolpaw (Eq. 5 do artigo BETA), em bits/min."""
    if P <= 1.0 / M or P <= 0.0:
        return 0.0
    if P >= 1.0:
        return float(60.0 * np.log2(M) / T)
    return float(60.0 * (np.log2(M) + P * np.log2(P) + (1.0 - P) * np.log2((1.0 - P) / (M - 1))) / T)


def fine_psd(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Periodograma retangular com zero-padding até 5s (1250 amostras -> bins exatos de 0,2 Hz)."""
    n_fft = int(round(FS / SNR_DF))
    return psd_array_welch(
        X, sfreq=FS, fmin=0.0, fmax=FS / 2, n_fft=n_fft,
        n_per_seg=X.shape[-1], n_overlap=0, window="boxcar", verbose=False,
    )


def snr_db(psd: np.ndarray, f0: float, nh: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula `(narrow_snr_db, wide_snr_db)` exatos das Eqs. (3) e (4) de Liu et al. (2020)."""
    idx = lambda f: int(round(f / SNR_DF))
    amp = np.sqrt(np.maximum(psd, 1e-20))
    i0 = idx(f0)
    neigh = [i0 + s * k for k in range(1, 6) for s in (-1, 1)]
    narrow = 20.0 * np.log10(amp[:, i0] / np.maximum(amp[:, neigh].mean(-1), 1e-20))
    harm_bins = [idx(h * f0) for h in range(1, nh + 1) if idx(h * f0) < psd.shape[-1]]
    sig = psd[:, harm_bins].sum(-1)
    wide = 10.0 * np.log10(np.maximum(sig, 1e-20) / np.maximum(psd.sum(-1) - sig, 1e-20))
    return narrow, wide


def snr_from_psd(psd: np.ndarray, f0_per_trial: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        res = [snr_db(psd[i], float(f0_per_trial[i])) for i in range(len(psd))]
    return tuple(np.stack(a) for a in zip(*res))  # type: ignore


def analyze(d: SimpleNamespace) -> SimpleNamespace:
    """ETAPA 3: CCA e FBCCA em múltiplas janelas, ITR, hit/miss e validação completa de SNR."""
    Xocc = d.X_stim[:, d.occ_idx]
    Xfb_occ = d.X_fb_stim[:, :, d.occ_idx, :]
    n_tr, M = len(d.labels), len(d.target_freqs)

    acc, itr = {}, {}
    fb_acc, fb_itr = {}, {}
    main_cca, main_fb = None, None

    for w in (w for w in CCA_WINDOWS if int(round(w * FS)) <= d.n_stim):
        nw = int(round(w * FS))
        bases = build_cca_refs(d.target_freqs, nw, CCA_NH)

        rho_w = np.stack([cca_rho(Xocc[i, :, :nw].T, bases) for i in range(n_tr)])
        hit_w = rho_w.argmax(axis=1) == d.labels
        acc[w] = float(hit_w.mean())
        itr[w] = itr_bpm(M, acc[w], w + GAZE_SHIFT_S)

        fb_rho_w = np.stack([fbcca_rho(Xfb_occ[i, :, :, :nw], bases) for i in range(n_tr)])
        fb_hit_w = fb_rho_w.argmax(axis=1) == d.labels
        fb_acc[w] = float(fb_hit_w.mean())
        fb_itr[w] = itr_bpm(M, fb_acc[w], w + GAZE_SHIFT_S)

        if abs(w - CCA_WINDOW_S) < 1e-9:
            main_cca = (rho_w, hit_w)
            main_fb = (fb_rho_w, fb_hit_w)

    assert main_cca is not None and main_fb is not None
    d.rho, d.hit = main_cca
    d.pred = d.rho.argmax(axis=1)
    d.fb_rho, d.fb_hit = main_fb
    d.fb_pred = d.fb_rho.argmax(axis=1)

    d.acc, d.itr = acc, itr
    d.fb_acc, d.fb_itr = fb_acc, fb_itr
    d.best_w = max(itr, key=itr.get)
    d.fb_best_w = max(fb_itr, key=fb_itr.get)

    f0 = d.target_freqs[d.labels]
    d.psd_fine, d.f_fine = fine_psd(d.X_nat)
    d.snr_n, d.snr_w = snr_from_psd(d.psd_fine, f0)
    psd_avg, _ = fine_psd(d.X_nat[:, d.occ_idx].mean(1, keepdims=True))
    d.snr_n_avg, d.snr_w_avg = snr_from_psd(psd_avg, f0)
    d.wide_occ = float(np.nanmean(d.snr_w[:, d.occ_idx]))
    d.bci_q = float(15.0 * (d.wide_occ - BCI_MU) / BCI_SIGMA + 100.0)
    return d


def plot_visualizations(d: SimpleNamespace, trial: int = SAMPLE_TRIAL, show: Optional[bool] = None) -> List[Path]:
    """Gera as 4 figuras ricas da Etapa 3: 3a (espectro 3x3), 3b (rho CCA/FBCCA), 3c (boxplots SNR), 3d (hits/misses)."""
    pos = sample_position(d, trial)
    k_true, k_pred = int(d.labels[pos]), int(d.pred[pos])
    f0 = float(d.target_freqs[k_true])
    what = f"S{d.n}, trial {trial}, alvo {f0:.1f} Hz"
    status = "HIT" if d.hit[pos] else f"MISS (CCA={d.target_freqs[k_pred]:.1f} Hz)"
    saved: List[Path] = []

    # 3a - Espectro de amplitude 3x3 por canal occipital (Fig. 2C do artigo BETA)
    amp = np.sqrt(2.0 * d.psd_fine[pos] * FS / d.n_stim)
    fig, axes = occ_grid(d, f"{what} — Espectro de Amplitude (pontos vermelhos = 1f..5f) — {status}", sharey=False)
    for ax, ci in zip(axes, d.occ_idx):
        ax.plot(d.f_fine, amp[ci], color="0.15", lw=0.8)
        for h in range(1, CCA_NH + 1):
            ax.axvline(h * f0, color="tab:orange", ls=":", lw=0.9)
            b_idx = int(round(h * f0 / SNR_DF))
            if b_idx < amp.shape[-1]:
                ax.plot(h * f0, amp[ci, b_idx], "o", color="tab:red", ms=3.8)
        ax.set_xlim(0, 60)
        ax.set_xlabel("Hz", fontsize=8)
        ax.set_ylabel("Amplitude (µV)", fontsize=8)
        ax.set_title(f"{d.ch_names[ci]} | Estreita {d.snr_n[pos, ci]:.1f} dB, Ampla {d.snr_w[pos, ci]:.1f} dB", fontsize=8)
    saved.append(_finish_fig(fig, f"S{d.n}_3a_espectro_trial", show=show))

    # 3b - Correlação nos 40 alvos: CCA simples vs FBCCA (Chebyshev Filter Bank)
    order = np.argsort(d.target_freqs)
    fig, (ax_cca, ax_fb) = plt.subplots(2, 1, figsize=(11.5, 5.8), sharex=True)
    for ax, scores, pred_k, m_name in (
        (ax_cca, d.rho[pos], k_pred, "CCA (Passa-banda único 6-80 Hz)"),
        (ax_fb, d.fb_rho[pos], int(d.fb_pred[pos]), "FBCCA (3 Sub-bandas Chebyshev 8-64/16-64/24-64 Hz)"),
    ):
        cols = np.array(["0.72"] * len(order), dtype=object)
        cols[np.where(order == k_true)[0][0]] = "tab:green"
        if pred_k != k_true:
            cols[np.where(order == pred_k)[0][0]] = "tab:red"
        ax.bar(np.arange(len(order)), scores[order], color=list(cols))
        st = "HIT" if pred_k == k_true else f"MISS ({d.target_freqs[pred_k]:.1f} Hz)"
        ax.set_ylabel("Score")
        ax.set_title(f"{what} — {m_name} ({CCA_WINDOW_S:.1f}s): {st}", fontsize=9.5)
    ax_fb.set_xticks(np.arange(len(order)))
    ax_fb.set_xticklabels([f"{f:.1f}" for f in d.target_freqs[order]], rotation=90, fontsize=7.5)
    ax_fb.set_xlabel("Frequência-alvo (Hz) | Verde = alvo verdadeiro, Vermelho = erro")
    saved.append(_finish_fig(fig, f"S{d.n}_3b_cca_fbcca_trial", show=show))

    # 3c - Boxplot 3x3 por canal occipital da SNR ampla separando Hits vs Misses
    hit = d.fb_hit
    fig, axes = occ_grid(d, f"S{d.n} — SNR Ampla na Frequência-Alvo (dB): Hits vs Misses (FBCCA {CCA_WINDOW_S:.1f}s)", sharex=False)
    for ax, ci in zip(axes, d.occ_idx):
        groups, names, cols = [d.snr_w[hit, ci]], [f"Hit\n(n={int(hit.sum())})"], ["tab:green"]
        if (~hit).any():
            groups.append(d.snr_w[~hit, ci])
            names.append(f"Miss\n(n={int((~hit).sum())})")
            cols.append("tab:red")
        bp = ax.boxplot(groups, patch_artist=True, widths=0.55)
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("Wide SNR (dB)", fontsize=8)
    saved.append(_finish_fig(fig, f"S{d.n}_3c_snr_hits_misses", show=show))

    # 3d - Hits/misses por alvo + Curva comparativa CCA vs FBCCA no sujeito
    hits_t = np.array([hit[d.labels == k].sum() for k in order])
    tot_t = np.array([(d.labels == k).sum() for k in order])
    x = np.arange(len(order))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.2))
    ax1.bar(x, hits_t, color="tab:green", label="Hit")
    ax1.bar(x, tot_t - hits_t, bottom=hits_t, color="tab:red", label="Miss")
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels([f"{f:.1f}" for f in d.target_freqs[order][::2]], rotation=90, fontsize=7.5)
    ax1.set_xlabel("Frequência-alvo (Hz)")
    ax1.set_ylabel("Nº de trials (de 4 blocos)")
    ax1.set_title(f"S{d.n} — Acertos por Alvo (FBCCA {CCA_WINDOW_S:.1f}s: {hit.mean()*100:.1f}%)")
    ax1.legend()

    ws = sorted(d.acc.keys())
    ax2.plot(ws, [d.acc[w] * 100 for w in ws], "o--", color="0.45", label="CCA Simples (6-80 Hz)")
    ax2.plot(ws, [d.fb_acc[w] * 100 for w in ws], "s-", color="tab:blue", lw=1.8, label="FBCCA (Chebyshev Filter Bank)")
    ax2.set_xlabel("Duração da Janela (s)")
    ax2.set_ylabel("Acurácia (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title(f"S{d.n} — Ganho do Filter Bank Anti-Ruído (CCA vs FBCCA)")
    ax2.legend()
    saved.append(_finish_fig(fig, f"S{d.n}_3d_hits_misses_resumo", show=show))
    return saved


# %% [4] ETAPA 4 - EXTRAÇÃO DE CARACTERÍSTICAS + RUÍDOS SEPARADOS EM FEATURES --

def median_frequency(freqs: np.ndarray, spec: np.ndarray) -> np.ndarray:
    c = np.cumsum(spec, axis=-1)
    return freqs[(c >= c[..., -1:] / 2.0).argmax(axis=-1)]


def mean_frequency(freqs: np.ndarray, spec: np.ndarray) -> np.ndarray:
    return (spec * freqs).sum(-1) / np.maximum(spec.sum(-1), 1e-20)


def mec_inband_noise_variance(X_stim_uV: np.ndarray, f0_per_trial: np.ndarray, nh: int = CCA_NH) -> Tuple[np.ndarray, np.ndarray]:
    """Decomposição ortogonal MEC (Friman et al., 2007, citado no artigo BETA):
    Separa cada trial/canal `X` em Sinal SSVEP Projetado `S_hat` + Ruído In-Band Residual `N_tilde = X - S_hat`.
    Retorna `(ssvep_proj_var, residual_noise_var)` de shape `(trials, canais)` em µV².
    """
    n_tr, n_ch, n_t = X_stim_uV.shape
    t = np.arange(n_t) / FS
    sig_var = np.zeros((n_tr, n_ch), dtype=np.float64)
    noise_var = np.zeros((n_tr, n_ch), dtype=np.float64)

    for i in range(n_tr):
        f0 = float(f0_per_trial[i])
        Y = np.column_stack([fn(2 * np.pi * h * f0 * t) for h in range(1, nh + 1) for fn in (np.sin, np.cos)])
        Y -= Y.mean(0)
        Q, _ = np.linalg.qr(Y, mode="reduced")  # (n_t, 2*nh)
        Xc = X_stim_uV[i].T - X_stim_uV[i].mean(axis=-1, keepdims=True).T  # (n_t, n_ch)
        S_hat = Q @ (Q.T @ Xc)
        N_tilde = Xc - S_hat
        sig_var[i] = np.var(S_hat, axis=0)
        noise_var[i] = np.var(N_tilde, axis=0)
    return sig_var, noise_var


def extract_features(d: SimpleNamespace, band: Tuple[float, float] = FEATURE_BAND) -> Dict[str, np.ndarray]:
    """ETAPA 4: Extrai features espectrais de Phinyomark (`FMD, FMN, MMDF, MMNF`) +
    **Features Explícitas dos Ruídos Retirados** (`NOISE_LOW_EOG_DB`, `NOISE_HIGH_EMG_DB`,
    `NOISE_BASAL_DB`, `NOISE_INBAND_MEC_DB`, `SSVEP_MEC_RATIO_DB`).
    Retorna dicionário de arrays `(trials, 64)`.
    """
    X = d.X_stim
    n = X.shape[-1]
    kw = dict(sfreq=FS, fmin=band[0], fmax=band[1], n_fft=max(4 * FS, n), window="hann", verbose=False)
    psd, f_w = psd_array_welch(X, n_per_seg=min(FS, n), n_overlap=min(FS, n) // 2, **kw)
    psd1, f_a = psd_array_welch(X, n_per_seg=n, n_overlap=0, **kw)
    amp = np.sqrt(np.maximum(psd1, 1e-20))

    # Espectro completo do sinal bruto (com pré/pós) para medir os ruídos fora de banda removidos pela filtragem
    s0 = int(round((PRE_S + LATENCY_S) * FS))
    s1 = s0 + d.n_stim
    raw_win = d.X_raw_full[:, :, s0:s1]
    psd_raw_full, f_full = psd_array_welch(
        raw_win, sfreq=FS, fmin=0.5, fmax=115.0, n_fft=max(4 * FS, n),
        n_per_seg=n, n_overlap=0, window="hann", verbose=False,
    )
    low_eog_mask = (f_full >= 0.5) & (f_full < 8.0)     # Ruído ocular / piscadas / drift lento (< 8 Hz)
    high_emg_mask = (f_full > 64.0) & (f_full <= 100.0) # Ruído muscular EMG (> 64 Hz)

    noise_low_eog_db = 10.0 * np.log10(np.maximum(psd_raw_full[:, :, low_eog_mask].sum(-1), 1e-12))
    noise_high_emg_db = 10.0 * np.log10(np.maximum(psd_raw_full[:, :, high_emg_mask].sum(-1), 1e-12))

    # Ruído basal medido nos trechos sem estímulo (-0.5..0.0s e pós-estímulo)
    pre_var = np.var(d.X_raw_full[:, :, : int(PRE_S * FS)], axis=-1)
    post_var = np.var(d.X_raw_full[:, :, -int(POST_S * FS) :], axis=-1)
    noise_basal_db = 10.0 * np.log10(np.maximum(0.5 * (pre_var + post_var), 1e-12))

    # Ruído residual in-band via projeção ortogonal MEC (separa SSVEP harmônico do ruído Alfa/fundo em 8-64 Hz)
    f0_trials = d.target_freqs[d.labels]
    X_cheb_sb1 = d.X_fb_stim[:, 0, :, :]  # Sub-banda 1 limpa (8-64 Hz)
    sig_mec_var, noise_mec_var = mec_inband_noise_variance(X_cheb_sb1, f0_trials, nh=CCA_NH)
    noise_inband_mec_db = 10.0 * np.log10(np.maximum(noise_mec_var, 1e-12))
    ssvep_mec_ratio_db = 10.0 * np.log10(np.maximum(sig_mec_var, 1e-12) / np.maximum(noise_mec_var, 1e-12))

    return {
        "FMD": median_frequency(f_w, psd),
        "FMN": mean_frequency(f_w, psd),
        "MMDF": median_frequency(f_a, amp),
        "MMNF": mean_frequency(f_a, amp),
        "NOISE_LOW_EOG_DB": noise_low_eog_db,
        "NOISE_HIGH_EMG_DB": noise_high_emg_db,
        "NOISE_BASAL_DB": noise_basal_db,
        "NOISE_INBAND_MEC_DB": noise_inband_mec_db,
        "SSVEP_MEC_RATIO_DB": ssvep_mec_ratio_db,
    }


def extract_ml_feature_vectors(
    d: SimpleNamespace,
    ch_indices: Sequence[int],
    use_denoised_filterbank: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constrói o vetor de características supervisionado `(n_trials, n_features)` para o SVM.

    Compara dois regimes para demonstrar diretamente o pedido do professor:
    - `use_denoised_filterbank=False`: Filtro passa-faixa único simples (Butterworth) sem features de ruído.
    - `use_denoised_filterbank=True`: Banco de Filtros Chebyshev (3 sub-bandas: 8-64, 16-64, 24-64 Hz)
      extraindo Parte Real + Parte Imaginária normalizadas nos 40 alvos + SNRs + as **4 features explícitas
      dos ruídos retirados** (`EOG <8Hz`, `EMG >64Hz`, `Basal` e `Ruído In-Band Residual`).
    """
    eps = 1e-12
    sorted_order = np.argsort(d.target_freqs)
    sorted_freqs = d.target_freqs[sorted_order]
    raw_to_sorted = np.zeros(len(d.target_freqs), dtype=int)
    for new_k, old_k in enumerate(sorted_order):
        raw_to_sorted[old_k] = new_k
    y_sorted = raw_to_sorted[d.labels]

    n_fft = 1250
    f_bins = np.fft.rfftfreq(n_fft, d=1.0 / FS)
    target_bins_1f = [int(np.argmin(np.abs(f_bins - f))) for f in sorted_freqs]
    target_bins_2f = [int(np.argmin(np.abs(f_bins - 2 * f))) for f in sorted_freqs]
    target_bins_3f = [int(np.argmin(np.abs(f_bins - 3 * f))) for f in sorted_freqs]

    if not use_denoised_filterbank:
        # Regime simples do tutorial original: passa-banda simples bruto sem separação de sub-bandas/ruído
        s0 = int(round((PRE_S + LATENCY_S) * FS))
        s1 = s0 + d.n_stim
        X_simple = butter_bandpass(d.X_raw_full[:, ch_indices, :], 6.0, 80.0, fs=FS, order=4)[:, :, s0:s1]
        fft_s = np.fft.rfft(X_simple, n=n_fft, axis=-1) / X_simple.shape[-1]
        psd_s = np.abs(fft_s) ** 2 + eps
        amp_1f = np.sqrt(psd_s[:, :, target_bins_1f])
        tot_p = np.sum(psd_s, axis=-1, keepdims=True) + eps
        snr_simple = 10.0 * np.log10(psd_s[:, :, target_bins_1f] / tot_p)
        X_mat = np.concatenate([amp_1f.reshape(len(y_sorted), -1), snr_simple.reshape(len(y_sorted), -1)], axis=1)
        return X_mat.astype(np.float32), y_sorted, d.blocks

    # Regime Denoised (Artigos BETA + DB-AFDNet + Ruídos explícitos como características):
    X_fb = d.X_fb_stim[:, :, ch_indices, :]  # (trials, 3 sub-bandas, C, n_stim)
    subband_feats = []
    for sb in range(X_fb.shape[1]):
        fft_sb = np.fft.rfft(X_fb[:, sb, :, :], n=n_fft, axis=-1) / X_fb.shape[-1]
        psd_sb = np.abs(fft_sb) ** 2 + eps
        tot_sb = np.sum(psd_sb[:, :, (f_bins >= 8.0) & (f_bins <= 64.0)], axis=-1, keepdims=True) + eps

        # Soma harmônica ponderada em dB + componentes Real e Imaginária desacopladas (DB-AFDNet!)
        harm_psd = psd_sb[:, :, target_bins_1f] + 0.5 * psd_sb[:, :, target_bins_2f] + 0.25 * psd_sb[:, :, target_bins_3f]
        wide_sb = 10.0 * np.log10(harm_psd / np.maximum(tot_sb - harm_psd, eps))
        real_1f = np.real(fft_sb[:, :, target_bins_1f])
        imag_1f = np.imag(fft_sb[:, :, target_bins_1f])
        subband_feats.extend([
            wide_sb.reshape(len(y_sorted), -1),
            real_1f.reshape(len(y_sorted), -1),
            imag_1f.reshape(len(y_sorted), -1),
        ])

    # Extrai e anexa explicitamente os ruídos retirados (EOG <8Hz, EMG >64Hz, Basal e Ruído In-Band residual)
    s0 = int(round((PRE_S + LATENCY_S) * FS))
    s1 = s0 + d.n_stim
    raw_ch = d.X_raw_full[:, ch_indices, s0:s1]
    fft_raw = np.fft.rfft(raw_ch, n=n_fft, axis=-1) / raw_ch.shape[-1]
    psd_raw = np.abs(fft_raw) ** 2 + eps

    eog_noise = 10.0 * np.log10(np.sum(psd_raw[:, :, (f_bins >= 0.5) & (f_bins < 8.0)], axis=-1) + eps)
    emg_noise = 10.0 * np.log10(np.sum(psd_raw[:, :, (f_bins > 64.0) & (f_bins <= 100.0)], axis=-1) + eps)
    basal_noise = 10.0 * np.log10(
        0.5 * (
            np.var(d.X_raw_full[:, ch_indices, : int(PRE_S * FS)], axis=-1)
            + np.var(d.X_raw_full[:, ch_indices, -int(POST_S * FS) :], axis=-1)
        ) + eps
    )
    inband_nonharm_noise = 10.0 * np.log10(
        np.sum(psd_raw[:, :, (f_bins >= 8.0) & (f_bins <= 64.0)], axis=-1)
        - np.max(psd_raw[:, :, target_bins_1f], axis=-1)
        + eps
    )

    X_mat = np.concatenate(
        subband_feats + [eog_noise, emg_noise, basal_noise, inband_nonharm_noise],
        axis=1,
    )
    return X_mat.astype(np.float32), y_sorted, d.blocks


def plot_stage4_features(d: SimpleNamespace, feats: Dict[str, np.ndarray], show: Optional[bool] = None) -> Path:
    """Figura 4a: Decomposição das energias de ruído retiradas por canal occipital + Diagonal SNR 40x40."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))

    occ_names = [d.ch_names[i] for i in d.occ_idx]
    eog_m = feats["NOISE_LOW_EOG_DB"][:, d.occ_idx].mean(axis=0)
    inb_m = feats["NOISE_INBAND_MEC_DB"][:, d.occ_idx].mean(axis=0)
    emg_m = feats["NOISE_HIGH_EMG_DB"][:, d.occ_idx].mean(axis=0)

    x = np.arange(len(occ_names))
    w = 0.26
    ax1.bar(x - w, eog_m, w, label="Ruído Ocular/Drift (<8 Hz)", color="tab:orange")
    ax1.bar(x, inb_m, w, label="Ruído In-Band Residual MEC (8-64 Hz)", color="tab:red")
    ax1.bar(x + w, emg_m, w, label="Ruído Muscular EMG (>64 Hz)", color="tab:purple")
    ax1.set_xticks(x)
    ax1.set_xticklabels(occ_names)
    ax1.set_ylabel("Potência Média do Ruído Retirado (dB)")
    ax1.set_title(f"S{d.n} — Decomposição dos Ruídos Transformados em Features")
    ax1.legend(fontsize=8)

    # Mapa 40x40 da SNR por sub-banda Chebyshev nos 9 canais occipitais
    order = np.argsort(d.target_freqs)
    sorted_freqs = d.target_freqs[order]
    n_fft = 1250
    f_bins = np.fft.rfftfreq(n_fft, d=1.0 / FS)
    t_bins = [int(np.argmin(np.abs(f_bins - f))) for f in sorted_freqs]
    psd_sb = (np.abs(np.fft.rfft(d.X_fb_stim[:, 0, d.occ_idx, :], n=n_fft, axis=-1)) ** 2).mean(axis=1)
    tot = psd_sb[:, (f_bins >= 8.0) & (f_bins <= 64.0)].sum(axis=-1, keepdims=True) + 1e-12

    diag_mat = np.zeros((40, 40))
    for r_idx, orig_cls in enumerate(order):
        tr_m = d.labels == orig_cls
        p_cls = psd_sb[tr_m][:, t_bins]
        t_cls = tot[tr_m]
        diag_mat[r_idx] = (10.0 * np.log10(p_cls / np.maximum(t_cls - p_cls, 1e-12))).mean(axis=0)

    im = ax2.imshow(diag_mat, aspect="auto", origin="lower", cmap="viridis", extent=[8.0, 15.8, 8.0, 15.8])
    ax2.set_xlabel("Frequência Candidata (Hz)")
    ax2.set_ylabel("Frequência Estimulada Real (Hz)")
    ax2.set_title(f"S{d.n} — Matriz 40x40 de SNR Pós-Chebyshev (Diagonal Limpa)")
    plt.colorbar(im, ax=ax2, label="dB")

    return _finish_fig(fig, f"S{d.n}_4a_ruidos_e_diagonal_snr", show=show)


def save_subject(d: SimpleNamespace, feats: Dict[str, np.ndarray]) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Salva CSVs por trial/canal e JSON de resumo do sujeito em `OUT_DIR`."""
    _ensure_dirs()
    n, n_ch, n_tr = d.n, d.n_ch, len(d.labels)
    f0 = d.target_freqs[d.labels]
    df = pd.DataFrame({
        "subject": n,
        "trial": np.repeat(d.meta["trial"].to_numpy(), n_ch),
        "bloco": np.repeat(d.blocks, n_ch),
        "alvo_idx": np.repeat(d.labels, n_ch),
        "freq_alvo_hz": np.repeat(f0, n_ch),
        "hit_cca": np.repeat(d.hit, n_ch),
        "hit_fbcca": np.repeat(d.fb_hit, n_ch),
        "canal": np.tile(d.ch_names, n_tr),
        "SNR_NARROW_DB": d.snr_n.ravel(),
        "SNR_WIDE_DB": d.snr_w.ravel(),
        **{k: v.ravel() for k, v in feats.items()},
    })
    df.to_csv(OUT_DIR / f"S{n}_features.csv.gz", index=False, float_format="%.5g")

    pd.DataFrame({
        "subject": n,
        "trial": d.meta["trial"].to_numpy(),
        "bloco": d.blocks,
        "alvo_idx": d.labels,
        "freq_alvo_hz": f0,
        "pred_cca_hz": d.target_freqs[d.pred],
        "pred_fbcca_hz": d.target_freqs[d.fb_pred],
        "hit_cca": d.hit,
        "hit_fbcca": d.fb_hit,
        "rho_cca_max": d.rho.max(axis=1),
        "rho_fbcca_max": d.fb_rho.max(axis=1),
        "snr_estreita_occ": np.nanmean(d.snr_n[:, d.occ_idx], axis=1),
        "snr_ampla_occ": np.nanmean(d.snr_w[:, d.occ_idx], axis=1),
        "noise_eog_occ_db": np.nanmean(feats["NOISE_LOW_EOG_DB"][:, d.occ_idx], axis=1),
        "noise_emg_occ_db": np.nanmean(feats["NOISE_HIGH_EMG_DB"][:, d.occ_idx], axis=1),
        "noise_inband_mec_occ_db": np.nanmean(feats["NOISE_INBAND_MEC_DB"][:, d.occ_idx], axis=1),
        "ptp_occ_uv": d.ptp,
    }).to_csv(OUT_DIR / f"S{n}_trials.csv", index=False, float_format="%.5g")

    summary = {
        "config_id": CONFIG_ID,
        "subject": n,
        "age": _scalar(d.suppl.get("age")),
        "gender": str(d.suppl.get("gender", "")),
        "stim_s": d.stim_s,
        "n_trials": n_tr,
        "n_artifact_trials": d.n_bad,
        "acc_cca_1s": float(d.hit.mean()),
        "itr_cca_1s_bpm": d.itr[CCA_WINDOW_S],
        "best_cca_itr_bpm": d.itr[d.best_w],
        "best_cca_window_s": d.best_w,
        "acc_fbcca_1s": float(d.fb_hit.mean()),
        "itr_fbcca_1s_bpm": d.fb_itr[CCA_WINDOW_S],
        "best_fbcca_itr_bpm": d.fb_itr[d.fb_best_w],
        "best_fbcca_window_s": d.fb_best_w,
        "snr_narrow_occ": float(np.nanmean(d.snr_n[:, d.occ_idx])),
        "snr_wide_occ": d.wide_occ,
        "snr_narrow_all64": float(np.nanmean(d.snr_n)),
        "snr_wide_all64": float(np.nanmean(d.snr_w)),
        "snr_narrow_avgsig": float(np.nanmean(d.snr_n_avg)),
        "snr_wide_avgsig": float(np.nanmean(d.snr_w_avg)),
        "bci_quotient_calc": d.bci_q,
        "file_snr_narrow": _scalar(d.suppl.get("narrow_snr")),
        "file_snr_wide": _scalar(d.suppl.get("wide_snr")),
        "file_bci_quotient": _scalar(d.suppl.get("bci_quotient")),
        **{f"acc_{w:.1f}s": d.acc.get(w, np.nan) for w in CCA_WINDOWS},
        **{f"itr_{w:.1f}s": d.itr.get(w, np.nan) for w in CCA_WINDOWS},
        **{f"fb_acc_{w:.1f}s": d.fb_acc.get(w, np.nan) for w in CCA_WINDOWS},
        **{f"fb_itr_{w:.1f}s": d.fb_itr.get(w, np.nan) for w in CCA_WINDOWS},
    }
    with open(OUT_DIR / f"S{n}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return summary, df


# %% [5] ETAPA 5 - LOTE POPULACIONAL, SELEÇÃO DE CARACTERÍSTICAS E SVM ---------

def evaluate_selectors_and_svm(
    X_feat: np.ndarray,
    y: np.ndarray,
    blocks: np.ndarray,
    k_best: int = 240,
    percentile: int = 20,
    rfe_features: int = 180,
) -> Dict[str, float]:
    """Avalia VarianceThreshold, SelectKBest, SelectPercentile e RFE + SVM (Leave-One-Block-Out)."""
    cv = LeaveOneGroupOut()
    n_tot = X_feat.shape[1]
    k_eff = min(k_best, n_tot)
    rfe_eff = min(rfe_features, n_tot)

    pipes: Dict[str, Pipeline] = {
        "SVM Puro (Sem Seleção)": Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="linear", C=0.1))]),
        "VarianceThreshold + SVM": Pipeline([("vt", VarianceThreshold(1e-4)), ("sc", StandardScaler()), ("svm", SVC(kernel="linear", C=0.1))]),
        f"SelectKBest (k={k_eff}) + SVM": Pipeline([("sc", StandardScaler()), ("kb", SelectKBest(f_classif, k=k_eff)), ("svm", SVC(kernel="linear", C=0.1))]),
        f"SelectPercentile ({percentile}%) + SVM": Pipeline([("sc", StandardScaler()), ("sp", SelectPercentile(f_classif, percentile=percentile)), ("svm", SVC(kernel="linear", C=0.1))]),
    }
    if n_tot > 400:
        pipes[f"RFE (n={rfe_eff}) + SVM"] = Pipeline([
            ("sc", StandardScaler()),
            ("pre", SelectKBest(f_classif, k=400)),
            ("rfe", RFE(SVC(kernel="linear", C=0.1), n_features_to_select=min(rfe_eff, 400), step=0.25)),
            ("svm", SVC(kernel="linear", C=0.1)),
        ])
    else:
        pipes[f"RFE (n={rfe_eff}) + SVM"] = Pipeline([
            ("sc", StandardScaler()),
            ("rfe", RFE(SVC(kernel="linear", C=0.1), n_features_to_select=rfe_eff, step=0.25)),
            ("svm", SVC(kernel="linear", C=0.1)),
        ])

    return {
        name: float(np.mean(cross_val_score(pipe, X_feat, y, groups=blocks, cv=cv, n_jobs=1)) * 100.0)
        for name, pipe in pipes.items()
    }


def evaluate_fast_svm(X_feat: np.ndarray, y: np.ndarray, blocks: np.ndarray, k_best: int = 240) -> float:
    """Pipeline rápido SelectKBest + SVM linear validado em Leave-One-Block-Out (4 blocos)."""
    k_eff = min(k_best, X_feat.shape[1])
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("kb", SelectKBest(f_classif, k=k_eff)),
        ("svm", SVC(kernel="linear", C=0.1)),
    ])
    return float(np.mean(cross_val_score(pipe, X_feat, y, groups=blocks, cv=LeaveOneGroupOut(), n_jobs=1)) * 100.0)


def run_all_subjects(subjects: Sequence[int] = SUBJECTS) -> Tuple[pd.DataFrame, Dict[int, SimpleNamespace]]:
    """Executa as Etapas 1 a 4 para todos os voluntários disponíveis e avalia ML Antes x Depois do Denoising."""
    _ensure_dirs()
    idx_map = ensure_data(subjects)
    available = [n for n in subjects if n in idx_map]
    rows: List[Dict[str, Any]] = []
    loaded_cache: Dict[int, SimpleNamespace] = {}

    for n in available:
        ts_sub = time.time()
        d = load_data(n, idx_map[n])
        preprocess(d)
        analyze(d)
        feats = extract_features(d)
        summ, _ = save_subject(d, feats)

        # Compara SVM Antes (filtro simples tutorial) vs Depois (Chebyshev Filter Bank + Features de Ruído)
        X_old, y_s, blk = extract_ml_feature_vectors(d, d.occ_idx, use_denoised_filterbank=False)
        X_new_9, _, _ = extract_ml_feature_vectors(d, d.occ_idx, use_denoised_filterbank=True)
        X_new_64, _, _ = extract_ml_feature_vectors(d, list(range(d.n_ch)), use_denoised_filterbank=True)
        X_new_5, _, _ = extract_ml_feature_vectors(d, d.occ5_idx, use_denoised_filterbank=True)
        X_new_3, _, _ = extract_ml_feature_vectors(d, d.occ3_idx, use_denoised_filterbank=True)

        summ["svm_simple_9ch"] = evaluate_fast_svm(X_old, y_s, blk, k_best=180)
        summ["svm_denoised_64ch"] = evaluate_fast_svm(X_new_64, y_s, blk, k_best=360)
        summ["svm_denoised_9ch"] = evaluate_fast_svm(X_new_9, y_s, blk, k_best=360)
        summ["svm_denoised_5ch"] = evaluate_fast_svm(X_new_5, y_s, blk, k_best=300)
        summ["svm_denoised_3ch"] = evaluate_fast_svm(X_new_3, y_s, blk, k_best=240)
        print(
            f"  -> S{n:02d} concluído ({time.time()-ts_sub:.1f}s) | "
            f"CCA={summ['acc_cca_1s']*100:.1f}% -> FBCCA={summ['acc_fbcca_1s']*100:.1f}% | "
            f"SVM 9ch Simples={summ['svm_simple_9ch']:.1f}% -> Denoised={summ['svm_denoised_9ch']:.1f}%",
            flush=True,
        )

        rows.append(summ)
        loaded_cache[n] = d

    df_summary = pd.DataFrame(rows).drop(columns=["config_id"], errors="ignore").sort_values("subject").reset_index(drop=True)
    if len(df_summary):
        done = df_summary["subject"].tolist()
        df_summary.to_csv(OUT_DIR / "summary_subjects.csv", index=False)
        pd.concat([pd.read_csv(OUT_DIR / f"S{n}_trials.csv") for n in done]).to_csv(OUT_DIR / "trials_all.csv", index=False)
        pd.concat([pd.read_csv(OUT_DIR / f"S{n}_features.csv.gz") for n in done]).to_csv(
            OUT_DIR / "features_all.csv.gz", index=False, float_format="%.5g"
        )
    return df_summary, loaded_cache


def population_report_text(s: pd.DataFrame) -> str:
    """Formata o relatório estatístico populacional (Média ± EPM, pico de ITR e erro de validação da SNR)."""
    sem = lambda x: float(x.std(ddof=1) / np.sqrt(max(x.notna().sum(), 1)))
    lines = [
        "=" * 74,
        f"RELATÓRIO POPULACIONAL CONSOLIDADO ({len(s)} sujeitos — Média ± EPM)",
        "=" * 74,
        f"CCA Simples (1.0s) ........ {s.acc_cca_1s.mean()*100:5.2f}% ± {sem(s.acc_cca_1s)*100:4.2f}% | ITR máx individual: {s.best_cca_itr_bpm.mean():6.2f} bpm",
        f"FBCCA Chebyshev (1.0s) .... {s.acc_fbcca_1s.mean()*100:5.2f}% ± {sem(s.acc_fbcca_1s)*100:4.2f}% | ITR máx individual: {s.best_fbcca_itr_bpm.mean():6.2f} bpm",
        f"SVM Filtro Simples (9ch) .. {s.svm_simple_9ch.mean():5.2f}% ± {sem(s.svm_simple_9ch):4.2f}%",
        f"SVM Denoised + Ruído (9ch). {s.svm_denoised_9ch.mean():5.2f}% ± {sem(s.svm_denoised_9ch):4.2f}% (+{(s.svm_denoised_9ch.mean()-s.svm_simple_9ch.mean()):.2f} pts!)",
        f"SVM Denoised (64 / 5 / 3ch) 64ch={s.svm_denoised_64ch.mean():5.2f}% | 5ch={s.svm_denoised_5ch.mean():5.2f}% | 3ch={s.svm_denoised_3ch.mean():5.2f}%",
    ]
    curve_cca = {w: float(s[f"itr_{w:.1f}s"].mean()) for w in CCA_WINDOWS if f"itr_{w:.1f}s" in s}
    curve_fb = {w: float(s[f"fb_itr_{w:.1f}s"].mean()) for w in CCA_WINDOWS if f"fb_itr_{w:.1f}s" in s}
    w_cca = max(curve_cca, key=curve_cca.get)
    w_fb = max(curve_fb, key=curve_fb.get)
    lines.append(f"Pico da curva média ITR ... CCA: {curve_cca[w_cca]:.1f} bpm @{w_cca:.1f}s | FBCCA: {curve_fb[w_fb]:.1f} bpm @{w_fb:.1f}s")
    lines.append("\nValidação da SNR calculada vs. valor oficial gravado em suppl_info (MAE em dB):")
    for var in ("occ", "all64", "avgsig"):
        en = float((s[f"snr_narrow_{var}"] - s.file_snr_narrow).abs().mean())
        ew = float((s[f"snr_wide_{var}"] - s.file_snr_wide).abs().mean())
        lines.append(f"  variante {var:7s} -> erro estreita: {en:5.3f} dB | erro ampla: {ew:5.3f} dB")
    return "\n".join(lines)


def plot_population_figures(s: pd.DataFrame, sample_d: SimpleNamespace, show: Optional[bool] = None) -> List[Path]:
    """Gera A1_populacao.png (curvas CCA vs FBCCA, SNR x ITR, validação .mat) e A2_selecao_svm_canais.png."""
    saved: List[Path] = []
    ws = [w for w in CCA_WINDOWS if f"acc_{w:.1f}s" in s and s[f"acc_{w:.1f}s"].notna().any()]

    # Figura A1: 2x2 Populacional (Acurácia, ITR, Regressão SNR x ITR, Validação suppl_info)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    for ax, pref_c, pref_fb, ylab in (
        (axes[0, 0], "acc", "fb_acc", "Acurácia Média"),
        (axes[0, 1], "itr", "fb_itr", "ITR Médio (bits/min)"),
    ):
        scale = 100.0 if pref_c == "acc" else 1.0
        mu_c = [s[f"{pref_c}_{w:.1f}s"].mean() * scale for w in ws]
        se_c = [s[f"{pref_c}_{w:.1f}s"].std(ddof=1) * scale / np.sqrt(len(s)) for w in ws]
        mu_fb = [s[f"{pref_fb}_{w:.1f}s"].mean() * scale for w in ws]
        se_fb = [s[f"{pref_fb}_{w:.1f}s"].std(ddof=1) * scale / np.sqrt(len(s)) for w in ws]
        ax.errorbar(ws, mu_c, yerr=se_c, marker="o", ms=4, capsize=2, color="0.45", label="CCA (6-80 Hz)")
        ax.errorbar(ws, mu_fb, yerr=se_fb, marker="s", ms=4.5, capsize=2, color="tab:blue", label="FBCCA (Chebyshev)")
        ax.set_xlabel("Janela Temporal (s)")
        ax.set_ylabel(ylab + (" (%)" if pref_c == "acc" else ""))
        ax.set_title(f"{ylab} por Janela ({len(s)} voluntários)")
        ax.legend(fontsize=8)

    ax = axes[1, 0]
    ok = s[["snr_wide_occ", "best_fbcca_itr_bpm"]].dropna()
    ax.scatter(ok.snr_wide_occ, ok.best_fbcca_itr_bpm, color="tab:blue", s=45, alpha=0.85)
    if len(ok) > 2:
        a_sl, b_in = np.polyfit(ok.snr_wide_occ, ok.best_fbcca_itr_bpm, 1)
        xs = np.linspace(ok.snr_wide_occ.min(), ok.snr_wide_occ.max(), 50)
        r2 = np.corrcoef(ok.snr_wide_occ, ok.best_fbcca_itr_bpm)[0, 1] ** 2
        ax.plot(xs, a_sl * xs + b_in, "k--", label=f"Regressão Linear (R² = {r2:.2f})")
        ax.legend(fontsize=8)
    ax.set_xlabel("Wide-band SNR Occipital (dB)")
    ax.set_ylabel("ITR Máximo FBCCA (bpm)")
    ax.set_title("Correlação Fisiológica: Wide SNR x Velocidade BCI (ITR)")

    ax = axes[1, 1]
    ok2 = s[["snr_wide_all64", "file_snr_wide"]].dropna()
    ax.scatter(ok2.file_snr_wide, ok2.snr_wide_all64, color="tab:green", s=45, alpha=0.85, label="64 canais (all64)")
    ax.scatter(s.file_snr_wide, s.snr_wide_occ, color="tab:orange", s=35, alpha=0.75, label="9 occipitais (occ)")
    if len(ok2):
        lim = [float(min(ok2.min().min(), s.snr_wide_occ.min()) - 0.5), float(max(ok2.max().max(), s.snr_wide_occ.max()) + 0.5)]
        ax.plot(lim, lim, "k--", label="Identidade y = x")
    ax.set_xlabel("Wide SNR Oficial no .mat (dB)")
    ax.set_ylabel("Wide SNR Calculada Aqui (dB)")
    ax.set_title("Auditoria de Reprodução Matemática contra suppl_info")
    ax.legend(fontsize=8)
    saved.append(_finish_fig(fig, "A1_populacao", show=show))

    # Figura A2: Comparativo Antes x Depois do Denoising + Redução de Canais (64, 9, 5, 3) + PCA 2D
    X_s1_den, y_s1, _ = extract_ml_feature_vectors(sample_d, sample_d.occ_idx, use_denoised_filterbank=True)
    sorted_freqs = np.sort(sample_d.target_freqs)
    y_hz = sorted_freqs[y_s1]
    demo_hz = [8.0, 9.6, 11.2, 12.8, 14.4, 15.8]
    m_pca = np.isin(np.round(y_hz, 1), demo_hz)
    pts_2d = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(X_s1_den[m_pca]))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.0, 4.8))
    for f_v in demo_hz:
        sub_pts = pts_2d[np.isclose(y_hz[m_pca], f_v)]
        ax_l.scatter(sub_pts[:, 0], sub_pts[:, 1], s=55, alpha=0.85, label=f"{f_v:.1f} Hz")
    ax_l.set_xlabel("PC1")
    ax_l.set_ylabel("PC2")
    ax_l.set_title(f"S{sample_d.n} — Separação PCA 2D com Features Limpas + Ruído")
    ax_l.legend(fontsize=8, title="Estímulo")

    cols_bar = [
        ("Filtro Simples\n(9ch Sem Denoise)", s.svm_simple_9ch, "0.6"),
        ("Denoised+Ruído\n64 Canais", s.svm_denoised_64ch, "#4a5568"),
        ("Denoised+Ruído\n9 Canais", s.svm_denoised_9ch, "tab:blue"),
        ("Denoised+Ruído\n5 Canais", s.svm_denoised_5ch, "tab:cyan"),
        ("Denoised+Ruído\n3 Canais", s.svm_denoised_3ch, "tab:orange"),
    ]
    means = [float(c[1].mean()) for c in cols_bar]
    sems = [float(c[1].std(ddof=1) / np.sqrt(len(s))) for c in cols_bar]
    bars = ax_r.bar([c[0] for c in cols_bar], means, yerr=sems, capsize=4, color=[c[2] for c in cols_bar], alpha=0.9)
    ax_r.axhline(2.5, color="tab:red", ls="--", lw=1.0, label="Chance (2.5%)")
    for b, m_val in zip(bars, means):
        ax_r.text(b.get_x() + b.get_width() / 2, m_val + 2.5, f"{m_val:.1f}%", ha="center", fontweight="bold", fontsize=8.5)
    ax_r.set_ylim(0, 105)
    ax_r.set_ylabel("Acurácia SVM 4-Bloco (%)")
    ax_r.set_title(f"Ganho da Remoção/Features de Ruído e Efeito dos Canais (n={len(s)})")
    ax_r.legend(fontsize=8)
    saved.append(_finish_fig(fig, "A2_selecao_svm_canais", show=show))
    return saved


# %% [6] GERADORES CENTRALIZADOS DOS 5 RELATÓRIOS (.MD) E 5 NOTEBOOKS (.IPYNB) -

def _df_to_md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body)


def generate_separated_reports(
    summary_df: pd.DataFrame,
    sample_d: SimpleNamespace,
    sample_feats: Dict[str, np.ndarray],
    sample_df: pd.DataFrame,
    sel_64: Dict[str, float],
    sel_9_simple: Dict[str, float],
    sel_9_denoised: Dict[str, float],
) -> List[Path]:
    """Gera os 5 relatórios detalhados em Markdown (`relatorios/01_*.md` a `05_*.md` + `README.md`)."""
    _ensure_dirs()
    written: List[Path] = []
    n_sub = len(summary_df)

    # ---- RELATÓRIO 01: Carregamento e Estrutura ----
    sub_tab = summary_df[["subject", "age", "gender", "stim_s", "file_snr_narrow", "file_snr_wide", "file_bci_quotient"]].copy()
    sub_tab.columns = ["Sujeito", "Idade", "Gênero", "Estímulo (s)", "Narrow SNR .mat (dB)", "Wide SNR .mat (dB)", "BCI Quotient"]
    sub_tab["Sujeito"] = sub_tab["Sujeito"].map(lambda x: f"S{int(x)}")

    r01 = f"""# Relatório 01 — Carregamento, Metadados e Auditoria Estrutural (Dataset BETA)

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 1.**

## 1. Diagnóstico Estrutural da Amostra de Referência (`S{sample_d.n}`)

```text
{describe(sample_d, verbose=False)}
```

## 2. Perfil Demográfico e Fisiológico dos Voluntários Locais (`n = {n_sub}`)

{_df_to_md_table(sub_tab)}

## 3. Figura de Auditoria Inicial (`S{sample_d.n}`)

![Visão Geral dos Voluntários e Traçado Bruto em OZ](figs/S{sample_d.n}_1a_visao_geral_sujeitos.png)

## 4. Notas Técnicas da Etapa 1
* Os sinais do BETA já vêm amostrados a **{FS} Hz**, com filtro de hardware `0,15–200 Hz`, *notch* em `50 Hz` e FIR `3–100 Hz` de fase zero (referência física em `Cz`).
* Cada arquivo `S1..S15` armazena o tensor 4D `(64 canais, 750 amostras, 4 blocos, 40 alvos)` em microvolts (`µV`), convertido para `mne.EpochsArray` em Volts (`1e-6 V`) com `tmin = -0.5 s` (`0.0 s` = início exato da cintilação).
* Todos os **{n_sub} arquivos** passaram na checagem de integridade com **0 valores `NaN` e 0 valores `Inf`**.
"""
    p01 = REPORTS_DIR / "01_relatorio_carregamento_beta.md"
    p01.write_text(r01, encoding="utf-8")
    written.append(p01)

    # ---- RELATÓRIO 02: Pré-processamento e Filtragem ----
    art_tab = summary_df[["subject", "n_trials", "n_artifact_trials"]].copy()
    art_tab["pct"] = 100.0 * art_tab["n_artifact_trials"] / art_tab["n_trials"]
    art_tab["subject"] = art_tab["subject"].map(lambda x: f"S{int(x)}")
    art_tab.columns = ["Sujeito", "Total Trials", "Trials > 200 µV (Occipitais)", "% com Artefato Forte"]

    r02 = f"""# Relatório 02 — Pré-processamento, CAR e Banco de Filtros Chebyshev Anti-Ruído

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 2.**

## 1. Por que evoluímos os filtros simples para o Banco Chebyshev Tipo I?
Conforme diagnosticado na apresentação e documentado nos artigos do **BETA** (*Liu et al., 2020*) e do **DB-AFDNet** (*Yang et al., 2026*):
1. **CAR (*Common Average Reference*) nos 64 canais:** Remove potenciais elétricos comuns de modo comum captados simultaneamente em todo o escalpo.
2. **Teto estrito em `64 Hz`:** Acima de `60–64 Hz`, a condução volumétrica craniana atenua o SSVEP e resta predominantemente **ruído muscular (EMG)** de pescoço e mandíbula.
3. **Banco de 3 Sub-bandas Chebyshev Tipo I (`40 dB` de rejeição):**
   * **Sub-banda 1 (`8–64 Hz`):** Fundamental + harmônicos;
   * **Sub-banda 2 (`16–64 Hz`):** Suprime completamente o **ritmo Alfa espontâneo (`8–13 Hz`)** e artefatos oculares lentos;
   * **Sub-banda 3 (`24–64 Hz`):** Isola harmônicos superiores ($2f, 3f, 4f$) livres de ruído de baixa frequência.
4. **Filtragem antes do recorte + Latência de `{LATENCY_SAMPLES}` amostras (`{LATENCY_S*1000:.0f} ms`):** O filtro fase-zero atua no epoch completo (`3,0 s`) antes do recorte da janela útil, jogando os transientes de borda para fora do trecho analisado.

## 2. Auditoria de Artefatos Pico-a-Pico (`> {ARTIFACT_PTP_UV:.0f} µV` nos 9 Canais Occipitais)

{_df_to_md_table(art_tab)}

## 3. Comparação ANTES × DEPOIS nos 9 Canais Occipitais (`S{sample_d.n}`, Trial `{SAMPLE_TRIAL}`)

### 3.1. Domínio do Tempo
![Antes x Depois no Tempo](figs/S{sample_d.n}_2a_antes_depois_tempo.png)

### 3.2. Domínio da Frequência (PSD de Welch — Supressão de EOG `<8 Hz` e EMG `>64 Hz`)
![Antes x Depois no Espectro](figs/S{sample_d.n}_2b_antes_depois_espectro.png)

### 3.3. Comprovação Espectral: Janelas sem Estímulo (Ruído) vs. Janela Estimulada (SSVEP)
![Ruído Basal vs Estímulo SSVEP](figs/S{sample_d.n}_2c_janelas_ruido_vs_ssvep.png)
"""
    p02 = REPORTS_DIR / "02_relatorio_preprocessamento_beta.md"
    p02.write_text(r02, encoding="utf-8")
    written.append(p02)

    # ---- RELATÓRIO 03: Visualizações, CCA vs FBCCA, ITR e Validação SNR ----
    cca_tab = summary_df[[
        "subject", "acc_cca_1s", "itr_cca_1s_bpm", "acc_fbcca_1s", "itr_fbcca_1s_bpm",
        "best_fbcca_itr_bpm", "best_fbcca_window_s", "snr_wide_occ", "file_snr_wide"
    ]].copy()
    cca_tab["subject"] = cca_tab["subject"].map(lambda x: f"S{int(x)}")
    cca_tab["acc_cca_1s"] *= 100.0
    cca_tab["acc_fbcca_1s"] *= 100.0
    cca_tab.columns = [
        "Sujeito", "CCA 1.0s (%)", "ITR CCA (bpm)", "FBCCA 1.0s (%)", "ITR FBCCA (bpm)",
        "Melhor ITR FBCCA", "Janela Pico (s)", "Wide SNR Occ (dB)", "Wide SNR .mat (dB)"
    ]

    r03 = f"""# Relatório 03 — Visualizações por Canal, CCA vs. FBCCA, ITR e Validação da SNR

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 3.**

## 1. Desempenho por Voluntário (`1,0 s`) e Validação da SNR contra `suppl_info`

{_df_to_md_table(cca_tab)}

> **Ganho médio imediato do Banco de Filtros Chebyshev (`FBCCA` vs `CCA` em `1,0 s`):**
> * **CCA Simples (`6–80 Hz`):** `{summary_df.acc_cca_1s.mean()*100:.2f}%` (`{summary_df.itr_cca_1s_bpm.mean():.1f} bpm`)
> * **FBCCA (`3 sub-bandas Chebyshev`):** **`{summary_df.acc_fbcca_1s.mean()*100:.2f}%`** (**`{summary_df.itr_fbcca_1s_bpm.mean():.1f} bpm`**) — salto médio de **`+{(summary_df.acc_fbcca_1s.mean()-summary_df.acc_cca_1s.mean())*100:.2f}` pontos percentuais** apenas isolando o ruído Alfa das sub-bandas harmônicas!

## 2. Diagnóstico Visual Detalhado da Amostra (`S{sample_d.n}`, Trial `{SAMPLE_TRIAL}`)

### 2.1. Espectro de Amplitude nos 9 Canais Occipitais (Estilo Fig. 2C do Artigo BETA)
![Espectro 3x3 do Trial](figs/S{sample_d.n}_3a_espectro_trial.png)

### 2.2. Pontuação nos 40 Alvos: CCA Simples vs. FBCCA Chebyshev
![Correlação CCA vs FBCCA](figs/S{sample_d.n}_3b_cca_fbcca_trial.png)

### 2.3. Distribuição de SNR Ampla em `Hits` vs. `Misses` por Canal Occipital
![SNR Hits vs Misses](figs/S{sample_d.n}_3c_snr_hits_misses.png)

### 2.4. Acertos por Frequência-Alvo e Curva de Ganho por Janela Temporal
![Resumo Hits Misses e Janelas](figs/S{sample_d.n}_3d_hits_misses_resumo.png)
"""
    p03 = REPORTS_DIR / "03_relatorio_visualizacoes_cca_snr_beta.md"
    p03.write_text(r03, encoding="utf-8")
    written.append(p03)

    # ---- RELATÓRIO 04: Extração de Características + Ruídos Separados ----
    occ_names = [sample_d.ch_names[i] for i in sample_d.occ_idx]
    feat_cols = [
        "FMD", "FMN", "MMDF", "MMNF",
        "NOISE_LOW_EOG_DB", "NOISE_HIGH_EMG_DB", "NOISE_INBAND_MEC_DB", "SSVEP_MEC_RATIO_DB"
    ]
    grp = (
        sample_df[sample_df["canal"].isin(occ_names)]
        .groupby(["canal", "hit_fbcca"])[feat_cols]
        .mean()
        .reset_index()
    )
    grp["hit_fbcca"] = grp["hit_fbcca"].map({True: "HIT", False: "MISS"})
    grp.columns = ["Canal", "Resultado", "FMD (Hz)", "FMN (Hz)", "MMDF (Hz)", "MMNF (Hz)", "Ruído EOG <8Hz (dB)", "Ruído EMG >64Hz (dB)", "Ruído MEC In-Band (dB)", "Razão MEC SSVEP/Ruído (dB)"]

    r04 = f"""# Relatório 04 — Extração de Características Espectrais e Ruídos Separados em Features

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 4.**

## 1. Como Separamos os Ruídos e os Transformamos em Características?
Atendendo diretamente à recomendação da banca/professor, cada tentativa $X$ é decomposta em **componentes espectrais de sinal** e **4 características explícitas dos ruídos removidos**:

1. **`NOISE_LOW_EOG_DB` (`0,5 – 8,0 Hz`):** Energia em dB removida abaixo da banda SSVEP (captura piscadas, movimentos oculares de troca de olhar e flutuação lenta de linha de base).
2. **`NOISE_HIGH_EMG_DB` (`64,0 – 100,0 Hz`):** Energia em dB removida acima de `64 Hz` (captura contração muscular cervical/facial).
3. **`NOISE_BASAL_DB` (`Pré + Pós-estímulo`):** Nível de ruído de fundo do voluntário medido nos intervalos sem cintilação (`-0,5 a 0,0 s` e descanso pós-estímulo).
4. **`NOISE_INBAND_MEC_DB` e `SSVEP_MEC_RATIO_DB` (*Minimum Energy Combination*, Friman et al., 2007):**
   * Projeta o sinal de cada canal no subespaço ortonormal das senoides harmônicas ($1f..5f$) da frequência-alvo: $\\hat{{S}} = Q Q^T X$;
   * Isola matematicamente o **ruído cerebral *in-band* puro** $\\tilde{{N}} = X - \\hat{{S}}$ (que contém o ritmo Alfa espontâneo não sincronizado ao estímulo!) e grava tanto sua potência quanto a razão `Sinal Projetado / Ruído Residual` em dB!
5. **`FMD, FMN, MMDF, MMNF` (*Phinyomark et al., 2012*):** Frequências mediana e média ponderadas pela potência (Welch) e pela amplitude espectral em `7–80 Hz`.

## 2. Tabela Comparativa `HIT` × `MISS` por Canal Occipital (`S{sample_d.n}`)

{_df_to_md_table(grp)}

## 3. Visualização das Bandas de Ruído Extraídas e Matriz Diagonal `40×40` Pós-Chebyshev

![Decomposição dos Ruídos e Diagonal SNR](figs/S{sample_d.n}_4a_ruidos_e_diagonal_snr.png)

## 4. Arquivos Gerados na Etapa 4
* `experiments/results/beta_out/S{{n}}_features.csv.gz` (`{len(sample_df)}` linhas por sujeito = `160 trials × 64 canais`)
* `experiments/results/beta_out/S{{n}}_trials.csv` (`160` linhas por sujeito com scores CCA/FBCCA, SNRs e ruídos occipitais)
"""
    p04 = REPORTS_DIR / "04_relatorio_extracao_caracteristicas_ruido_beta.md"
    p04.write_text(r04, encoding="utf-8")
    written.append(p04)

    # ---- RELATÓRIO 05: População, Seleção de Características e Classificação SVM ----
    sel_df = pd.DataFrame({
        "Pipeline de Seleção + SVM (4-Bloco Leave-One-Out)": list(sel_9_denoised.keys()),
        "9ch Filtro Simples (%)": [sel_9_simple[k] for k in sel_9_denoised.keys()],
        "64ch Denoised + Ruído (%)": [sel_64[k] for k in sel_9_denoised.keys()],
        "9ch Denoised + Ruído (%)": [sel_9_denoised[k] for k in sel_9_denoised.keys()],
    })

    ml_sub_tab = summary_df[[
        "subject", "svm_simple_9ch", "svm_denoised_64ch", "svm_denoised_9ch", "svm_denoised_5ch", "svm_denoised_3ch"
    ]].copy()
    ml_sub_tab["ganho_9ch"] = ml_sub_tab["svm_denoised_9ch"] - ml_sub_tab["svm_simple_9ch"]
    ml_sub_tab["subject"] = ml_sub_tab["subject"].map(lambda x: f"S{int(x)}")
    ml_sub_tab.columns = [
        "Sujeito", "SVM Simples 9ch (%)", "SVM Denoised 64ch (%)", "SVM Denoised 9ch (%)",
        "SVM Denoised 5ch (%)", "SVM Denoised 3ch (%)", "Ganho Denoising 9ch (pts)"
    ]

    r05 = f"""# Relatório 05 — Consolidação Populacional, Seleção de Características e Classificação ML (`SVM`)

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 5.**

## 1. Sumário Estatístico Populacional (`n = {n_sub}` Voluntários)

```text
{population_report_text(summary_df)}
```

## 2. Efeito dos Seletores de Características (`S{sample_d.n}` — 40 Alvos, Chance = 2,50%)

{_df_to_md_table(sel_df)}

## 3. Comparativo Antes × Depois da Limpeza/Features de Ruído e Redução de Canais (`n = {n_sub}`)

{_df_to_md_table(ml_sub_tab)}

## 4. Figuras Populacionais e de Seleção/Canais

### 4.1. Curvas Populacionais (`CCA` vs. `FBCCA`), Regressão `SNR × ITR` e Auditoria contra `.mat`
![Relatório Populacional A1](figs/A1_populacao.png)

### 4.2. Projeção PCA 2D e Ganho do Denoising + Redução Espacial (`64 vs 9 vs 5 vs 3 Canais`)
![Seleção SVM e Canais A2](figs/A2_selecao_svm_canais.png)
"""
    p05 = REPORTS_DIR / "05_relatorio_populacao_selecao_svm_beta.md"
    p05.write_text(r05, encoding="utf-8")
    written.append(p05)

    # ---- Índice README.md em relatorios/ ----
    idx_md = """# Relatórios Detalhados do Pipeline BETA (Etapas 01 a 05)

Todos os relatórios abaixo são gerados centralizadamente a partir do motor [`a.py`](../a.py):

1. [**01 — Carregamento, Metadados e Auditoria Estrutural**](./01_relatorio_carregamento_beta.md)
2. [**02 — Pré-processamento, CAR e Banco de Filtros Chebyshev Anti-Ruído**](./02_relatorio_preprocessamento_beta.md)
3. [**03 — Visualizações por Canal, CCA vs. FBCCA, ITR e Validação da SNR**](./03_relatorio_visualizacoes_cca_snr_beta.md)
4. [**04 — Extração de Características Espectrais e Ruídos Separados em Features**](./04_relatorio_extracao_caracteristicas_ruido_beta.md)
5. [**05 — Consolidação Populacional, Seleção de Características e Classificação SVM**](./05_relatorio_populacao_selecao_svm_beta.md)
"""
    p_idx = REPORTS_DIR / "README.md"
    p_idx.write_text(idx_md, encoding="utf-8")
    written.append(p_idx)
    return written


def _md_cell(text: str) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code_cell(code: str) -> Dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code.strip("\n").splitlines(keepends=True)}


def _execute_cells(cells: List[Dict[str, Any]], nb_name: str) -> None:
    ns: Dict[str, Any] = {"__name__": "__main__"}
    exec_count = 1
    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        raw_src = "".join(cell["source"])
        code_str = "\n".join(ln for ln in raw_src.splitlines() if not ln.strip().startswith("%"))
        stdout_buf = io.StringIO()
        captured_pngs: List[bytes] = []
        outputs: List[Dict[str, Any]] = []
        plt.close("all")

        def _grab_figs() -> None:
            for num in list(plt.get_fignums()):
                fig = plt.figure(num)
                b = io.BytesIO()
                fig.savefig(b, format="png", dpi=115, bbox_inches="tight")
                captured_pngs.append(b.getvalue())
            plt.close("all")

        orig_show = plt.show
        plt.show = lambda *a, **kw: _grab_figs()
        try:
            tree = ast.parse(code_str, filename=f"{nb_name}_c{idx}")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(tree.body.pop().value)
            with contextlib.redirect_stdout(stdout_buf):
                if tree.body:
                    exec(compile(tree, filename=f"{nb_name}_c{idx}", mode="exec"), ns)
                res_val = eval(compile(last_expr, filename=f"{nb_name}_c{idx}", mode="eval"), ns) if last_expr else None
            if plt.get_fignums():
                _grab_figs()
        except Exception as exc:
            plt.show = orig_show
            raise RuntimeError(f"Falha ao executar {nb_name} célula {idx}:\n{code_str}\n\n{traceback.format_exc()}") from exc
        finally:
            plt.show = orig_show

        txt = stdout_buf.getvalue()
        if txt:
            outputs.append({"name": "stdout", "output_type": "stream", "text": txt.splitlines(keepends=True)})
        for png in captured_pngs:
            outputs.append({
                "data": {"image/png": base64.b64encode(png).decode("ascii"), "text/plain": ["<Figure>"]},
                "metadata": {},
                "output_type": "display_data",
            })
        if res_val is not None:
            outputs.append({
                "data": {"text/plain": repr(res_val).splitlines(keepends=True)},
                "execution_count": exec_count,
                "metadata": {},
                "output_type": "execute_result",
            })
        cell["execution_count"] = exec_count
        cell["outputs"] = outputs
        exec_count += 1


def _save_nb(cells: List[Dict[str, Any]], path: Path) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


_NB_BOOT = """\
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().resolve()
while PROJECT_ROOT != PROJECT_ROOT.parent and not (PROJECT_ROOT / "a.py").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import a as beta_pipe
"""


def generate_separated_notebooks() -> List[Path]:
    """Constrói e executa os 5 notebooks `.ipynb` (`01` a `05`) delegando diretamente ao `a.py`."""
    _ensure_dirs()
    specs: List[Tuple[str, List[Dict[str, Any]]]] = [
        (
            "01_intro_e_carregamento_beta.ipynb",
            [
                _md_cell(
                    "# 01 — Carregamento, Metadados e Auditoria Estrutural (Dataset BETA)\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) (Etapa 1) | **Relatório detalhado correspondente:** [`relatorios/01_relatorio_carregamento_beta.md`](../../relatorios/01_relatorio_carregamento_beta.md)\n\n"
                    "| Característica | AVI SSVEP (`bneurd/tutoriais`) | Dataset BETA (Nosso Pipeline) |\n"
                    "| :--- | :--- | :--- |\n"
                    "| **Eletrodos** | 1 canal (`Oz`) | **64 canais** (foco nos 9 parieto-occipitais: `PZ, PO5, PO3, POZ, PO4, PO6, O1, OZ, O2`) |\n"
                    "| **Taxa de Amostragem** | 512 Hz | **250 Hz** |\n"
                    "| **Alvos** | 7 frequências | **40 alvos** (`8,0` a `15,8 Hz`, passo `0,2 Hz`) |\n"
                    "| **Estrutura** | Sessões isoladas | **4 blocos × 40 alvos = 160 trials** (`0,5s` pré + `2,0s` estímulo + `0,5s` pós em `S1–S15`) |"
                ),
                _code_cell(_NB_BOOT + """
idx_map = beta_pipe.ensure_data(beta_pipe.SUBJECTS)
print("Sujeitos disponíveis localmente:", sorted(idx_map.keys()))

d_sample = beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT, idx_map[beta_pipe.SAMPLE_SUBJECT])
beta_pipe.describe(d_sample)

# Salva tensores padronizados de S1 em data/processed/ (compatibilidade com roteiro BNEURD)
X_s1_uV = d_sample.epochs_raw.get_data() * 1e6
np.save(beta_pipe.PROCESSED_DIR / "beta_s1_data.npy", X_s1_uV.astype(np.float32))
np.save(beta_pipe.PROCESSED_DIR / "beta_s1_labels_freq.npy", d_sample.epochs_raw.metadata["freq"].to_numpy())
np.save(beta_pipe.PROCESSED_DIR / "beta_s1_blocks.npy", d_sample.epochs_raw.metadata["block"].to_numpy())
"""),
                _md_cell("### Perfil Demográfico/Fisiológico de Todos os Voluntários Locais e Figura `1a`"),
                _code_cell("""
subjects_loaded = [beta_pipe.load_data(n, idx_map[n]) for n in sorted(idx_map.keys())]
rows_s1 = [{
    "Sujeito": f"S{s.n}",
    "Shape": str(s.shape),
    "Idade": beta_pipe._scalar(s.suppl.get("age")),
    "Gênero": str(s.suppl.get("gender", "")),
    "Narrow_SNR_mat_dB": round(beta_pipe._scalar(s.suppl.get("narrow_snr")), 2),
    "Wide_SNR_mat_dB": round(beta_pipe._scalar(s.suppl.get("wide_snr")), 2),
    "BCI_Quotient": round(beta_pipe._scalar(s.suppl.get("bci_quotient")), 1),
} for s in subjects_loaded]
print(pd.DataFrame(rows_s1).to_string(index=False))

beta_pipe.plot_stage1_overview(subjects_loaded, d_sample, show=True);
"""),
            ],
        ),
        (
            "02_preprocessamento_e_mne_beta.ipynb",
            [
                _md_cell(
                    "# 02 — Pré-processamento, CAR e Banco de Filtros Chebyshev Anti-Ruído\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) (Etapa 2) | **Relatório detalhado correspondente:** [`relatorios/02_relatorio_preprocessamento_beta.md`](../../relatorios/02_relatorio_preprocessamento_beta.md)\n\n"
                    "Implementa as melhorias de filtragem fundamentadas nos artigos **BETA** (*Liu et al., 2020*) e **DB-AFDNet** (*Yang et al., 2026*):\n"
                    "1. **CAR (`Common Average Reference`)** nos 64 canais;\n"
                    "2. **Banco de Filtros Chebyshev Tipo I (`40 dB` stopband)** em 3 sub-bandas (`8–64`, `16–64`, `24–64 Hz`) com teto em `64 Hz` contra EMG;\n"
                    "3. **Filtragem antes do recorte** + compensação da latência visual (`32 amostras = 128 ms`)."
                ),
                _code_cell(_NB_BOOT + """
d = beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT)
d = beta_pipe.preprocess(d)
print(f"S{d.n}: trials com pico-a-pico > {beta_pipe.ARTIFACT_PTP_UV:.0f} µV nos 9 canais occipitais: {d.n_bad} de {len(d.labels)}")
print(f"Shape X_stim (Butterworth 6-80Hz): {d.X_stim.shape} | Shape X_fb_stim (Chebyshev 3 sub-bandas): {d.X_fb_stim.shape}")

fif_out = beta_pipe.PROCESSED_DIR / "beta_s1_filtered-epo.fif"
d.epochs_stim.save(fif_out, overwrite=True, verbose=False)
print("Objeto MNE filtrado salvo em:", fif_out)
"""),
                _md_cell("### Figuras ANTES × DEPOIS por Canal Occipital (`3×3`) e Janelas Ruído vs. SSVEP (`2a`, `2b`, `2c`)"),
                _code_cell("""
beta_pipe.plot_preprocessing(d, trial=beta_pipe.SAMPLE_TRIAL, show=True);
"""),
            ],
        ),
        (
            "03_classificador_por_frequencia_beta.ipynb",
            [
                _md_cell(
                    "# 03 — Visualizações por Canal, CCA vs. FBCCA, ITR e Validação da SNR\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) (Etapa 3) | **Relatório detalhado correspondente:** [`relatorios/03_relatorio_visualizacoes_cca_snr_beta.md`](../../relatorios/03_relatorio_visualizacoes_cca_snr_beta.md)"
                ),
                _code_cell(_NB_BOOT + """
d = beta_pipe.preprocess(beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT))
d = beta_pipe.analyze(d)

print(f"S{d.n} (Janela 1.0s) | CCA Simples: {d.hit.mean()*100:.2f}% ({d.itr[1.0]:.1f} bpm) -> FBCCA Chebyshev: {d.fb_hit.mean()*100:.2f}% ({d.fb_itr[1.0]:.1f} bpm)")
print(f"Melhor ITR FBCCA: {d.fb_itr[d.fb_best_w]:.1f} bpm na janela de {d.fb_best_w:.1f}s")
print(f"Validação SNR Ampla (64 canais vs .mat): calculada={float(np.nanmean(d.snr_w)):.2f} dB | arquivo .mat={beta_pipe._scalar(d.suppl.get('wide_snr')):.2f} dB")

win_df = pd.DataFrame({
    "Janela_s": list(d.acc.keys()),
    "CCA_Acc_%": [d.acc[w] * 100 for w in d.acc],
    "FBCCA_Acc_%": [d.fb_acc[w] * 100 for w in d.acc],
    "CCA_ITR_bpm": [d.itr[w] for w in d.acc],
    "FBCCA_ITR_bpm": [d.fb_itr[w] for w in d.acc],
}).round(2)
print("\\nEvolução por janela temporal em S1:")
print(win_df.to_string(index=False))
"""),
                _md_cell("### Diagnóstico Visual Completo (`3a` Espectro `3×3`, `3b` Scores 40 Alvos, `3c` Boxplot Hits×Misses, `3d` Resumo)"),
                _code_cell("""
beta_pipe.plot_visualizations(d, trial=beta_pipe.SAMPLE_TRIAL, show=True);
"""),
            ],
        ),
        (
            "04_extracao_caracteristicas_snr_beta.ipynb",
            [
                _md_cell(
                    "# 04 — Extração de Características (`FMD, FMN, MMDF, MMNF`) + Ruídos Separados em Features\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) (Etapa 4) | **Relatório detalhado correspondente:** [`relatorios/04_relatorio_extracao_caracteristicas_ruido_beta.md`](../../relatorios/04_relatorio_extracao_caracteristicas_ruido_beta.md)\n\n"
                    "Extrai as métricas espectrais clássicas e transforma os **4 tipos de ruído removidos** em características explícitas:\n"
                    "* `NOISE_LOW_EOG_DB` (`< 8 Hz`), `NOISE_HIGH_EMG_DB` (`> 64 Hz`), `NOISE_BASAL_DB` (pré/pós-estímulo) e `NOISE_INBAND_MEC_DB` / `SSVEP_MEC_RATIO_DB` (projeção ortogonal MEC $\\tilde{N} = X - Q Q^T X$)."
                ),
                _code_cell(_NB_BOOT + """
d = beta_pipe.analyze(beta_pipe.preprocess(beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT)))
feats = beta_pipe.extract_features(d)
summary_s1, df_s1 = beta_pipe.save_subject(d, feats)

X_ml_9, y_ml, _ = beta_pipe.extract_ml_feature_vectors(d, d.occ_idx, use_denoised_filterbank=True)
print(f"Tabela S{d.n}_features.csv.gz: {df_s1.shape} | Vetor ML Denoised+Ruído (9ch): {X_ml_9.shape} | NaNs: {int(np.isnan(X_ml_9).sum())}")

occ_names = [d.ch_names[i] for i in d.occ_idx]
cols = ["FMD", "FMN", "MMDF", "MMNF", "NOISE_LOW_EOG_DB", "NOISE_HIGH_EMG_DB", "NOISE_INBAND_MEC_DB", "SSVEP_MEC_RATIO_DB"]
print("\\nMédia das features por canal occipital (HIT x MISS no FBCCA):")
print(df_s1[df_s1.canal.isin(occ_names)].groupby(["canal", "hit_fbcca"])[cols].mean().round(2).to_string())
"""),
                _md_cell("### Decomposição dos Ruídos Retirados por Canal e Matriz Diagonal `40×40` (`4a`)"),
                _code_cell("""
beta_pipe.plot_stage4_features(d, feats, show=True);
"""),
            ],
        ),
        (
            "05_selecao_tunning_svm_beta.ipynb",
            [
                _md_cell(
                    "# 05 — Consolidação Populacional, Seleção de Características e Classificação `SVM`\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) (Etapa 5) | **Relatório detalhado correspondente:** [`relatorios/05_relatorio_populacao_selecao_svm_beta.md`](../../relatorios/05_relatorio_populacao_selecao_svm_beta.md)"
                ),
                _code_cell(_NB_BOOT + """
summary_df = pd.read_csv(beta_pipe.OUT_DIR / "summary_subjects.csv")
print(beta_pipe.population_report_text(summary_df))
print("\\nResumo individual por sujeito (CCA, FBCCA e SVM Antes vs Depois do Denoising):")
cols_show = ["subject", "acc_cca_1s", "acc_fbcca_1s", "svm_simple_9ch", "svm_denoised_64ch", "svm_denoised_9ch", "svm_denoised_5ch", "svm_denoised_3ch"]
print(summary_df[cols_show].round(3).to_string(index=False))
"""),
                _md_cell("### Comparação de Seletores (`VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `RFE`) + `SVM` em `S1`"),
                _code_cell("""
d_s1 = beta_pipe.analyze(beta_pipe.preprocess(beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT)))
X_simp_9, y_s1, blk_s1 = beta_pipe.extract_ml_feature_vectors(d_s1, d_s1.occ_idx, use_denoised_filterbank=False)
X_den_64, _, _ = beta_pipe.extract_ml_feature_vectors(d_s1, list(range(d_s1.n_ch)), use_denoised_filterbank=True)
X_den_9, _, _ = beta_pipe.extract_ml_feature_vectors(d_s1, d_s1.occ_idx, use_denoised_filterbank=True)

res_simp = beta_pipe.evaluate_selectors_and_svm(X_simp_9, y_s1, blk_s1)
res_64 = beta_pipe.evaluate_selectors_and_svm(X_den_64, y_s1, blk_s1)
res_den = beta_pipe.evaluate_selectors_and_svm(X_den_9, y_s1, blk_s1)

print("Comparação de Seletores em S1 (40 Alvos — Validação Leave-One-Block-Out):")
for k in res_den:
    print(f"  {k:34s} | 9ch Simples: {res_simp[k]:6.2f}% | 64ch Denoised: {res_64[k]:6.2f}% | 9ch Denoised+Ruído: {res_den[k]:6.2f}%")
"""),
                _md_cell("### Curvas Populacionais (`A1`) e Ganho do Denoising / Redução de Canais (`A2`)"),
                _code_cell("""
beta_pipe.plot_population_figures(summary_df, d_s1, show=True);
"""),
            ],
        ),
    ]

    written_nbs: List[Path] = []
    for fname, cells in specs:
        _execute_cells(cells, fname)
        out_p = NOTEBOOKS_DIR / fname
        _save_nb(cells, out_p)
        written_nbs.append(out_p)
    return written_nbs


def run_complete_pipeline_and_reports(subjects: Sequence[int] = SUBJECTS) -> Dict[str, Any]:
    """Ponto de entrada único: executa o pipeline sobre todos os sujeitos locais e gera os 5 `.md` e os 5 `.ipynb`."""
    _ensure_dirs()
    t0 = time.time()
    print("[1/4] Processando sujeitos locais (Etapas 1 a 5)...")
    summary_df, cache = run_all_subjects(subjects)
    if SAMPLE_SUBJECT not in cache:
        raise RuntimeError(f"Sujeito de amostra S{SAMPLE_SUBJECT} não encontrado em {DATA_DIR}.")

    d_sample = cache[SAMPLE_SUBJECT]
    feats_sample = extract_features(d_sample)
    _, df_sample = save_subject(d_sample, feats_sample)

    print("[2/4] Gerando figuras detalhadas de diagnóstico em relatorios/figs/ ...")
    ordered_ns = [cache[n] for n in sorted(cache.keys())]
    plot_stage1_overview(ordered_ns, d_sample, show=False)
    plot_preprocessing(d_sample, trial=SAMPLE_TRIAL, show=False)
    plot_visualizations(d_sample, trial=SAMPLE_TRIAL, show=False)
    plot_stage4_features(d_sample, feats_sample, show=False)
    plot_population_figures(summary_df, d_sample, show=False)

    print("[3/4] Calculando comparativo de seletores + SVM e gerando os 5 relatórios .md ...")
    X_s9_simp, y_s, blk_s = extract_ml_feature_vectors(d_sample, d_sample.occ_idx, use_denoised_filterbank=False)
    X_s64_den, _, _ = extract_ml_feature_vectors(d_sample, list(range(d_sample.n_ch)), use_denoised_filterbank=True)
    X_s9_den, _, _ = extract_ml_feature_vectors(d_sample, d_sample.occ_idx, use_denoised_filterbank=True)

    sel_9_simple = evaluate_selectors_and_svm(X_s9_simp, y_s, blk_s)
    sel_64 = evaluate_selectors_and_svm(X_s64_den, y_s, blk_s)
    sel_9_denoised = evaluate_selectors_and_svm(X_s9_den, y_s, blk_s)

    md_paths = generate_separated_reports(
        summary_df, d_sample, feats_sample, df_sample, sel_64, sel_9_simple, sel_9_denoised
    )

    print("[4/4] Gerando e executando os 5 notebooks Jupyter (.ipynb) conectados ao a.py ...")
    nb_paths = generate_separated_notebooks()
    gc.collect()

    elapsed = time.time() - t0
    print(f"\nConcluído em {elapsed:.1f}s!")
    print(f" - {len(md_paths)} arquivos de relatório gerados em: {REPORTS_DIR}")
    print(f" - {len(nb_paths)} notebooks executados gerados em: {NOTEBOOKS_DIR}")
    return {
        "summary_df": summary_df,
        "md_paths": md_paths,
        "nb_paths": nb_paths,
        "sel_9_simple": sel_9_simple,
        "sel_9_denoised": sel_9_denoised,
        "sel_64": sel_64,
    }


if __name__ == "__main__":
    run_complete_pipeline_and_reports()
