# -*- coding: utf-8 -*-
"""
OPT098 — Pipeline BETA SSVEP-BCI — VERSÃO GOOGLE COLAB (arquivo único)
=======================================================================
GERADO AUTOMATICAMENTE por `scripts/build_colab_version.py` a partir de
`a.py` + `src/data/denoising.py` + `src/models/db_afdnet.py`. Não edite à mão:
altere os arquivos originais e rode o gerador de novo.

O que este script faz sozinho no Colab:
  1. Instala o que falta (`mne`);
  2. Baixa S1..SN.mat do Figshare oficial do BETA (DOI 10.6084/m9.figshare.12264401);
  3. Roda as Etapas 01 a 06 (carregamento, pré-processamento, visualizações,
     extração de características, seleção e classificação SVM + FB-DB-AFDNet LOSO);
  4. Gera os 6 relatórios .md, as figuras e os 6 notebooks executados;
  5. Compacta tudo em `OPT098_resultados_colab.zip` e oferece o download.

Configuração por variáveis de ambiente (defina ANTES de rodar):
  BETA_N_SUBJECTS   quantos sujeitos baixar/usar (padrão 10; máx. 70)
  BETA_USE_DRIVE    "1" = salva dados e cache no Google Drive (sobrevive à sessão)
  BETA_SKIP_LOSO    "1" = pula a rede neural LOSO (bem mais rápido)
  BETA_RETRAIN_LOSO "1" = força retreinar a rede mesmo com cache salvo

Dica: em "Ambiente de execução > Alterar o tipo de ambiente de execução",
escolha GPU (T4) para acelerar o treino LOSO da FB-DB-AFDNet.
"""

from __future__ import annotations

# ============================================================================
# [COLAB 0] AMBIENTE, PASTAS, DEPENDÊNCIAS E DOWNLOAD DOS DADOS
# ============================================================================
import json as _json
import os as _os
import subprocess as _sp
import sys as _sys
import time as _time
import urllib.request as _ur
from pathlib import Path as _Path

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

N_SUBJECTS = max(1, min(70, int(_os.environ.get("BETA_N_SUBJECTS", "10"))))
USE_DRIVE = _os.environ.get("BETA_USE_DRIVE", "0") == "1"


def _colab_root() -> _Path:
    if _os.environ.get("BETA_ROOT"):
        return _Path(_os.environ["BETA_ROOT"])
    if USE_DRIVE and IN_COLAB:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            return _Path("/content/drive/MyDrive/OPT098_BETA")
        except Exception as exc:  # p.ex. rodando via `!python`, sem janela de autorização
            print(f"[AVISO] Não foi possível montar o Google Drive ({exc}). Usando /content.")
    if _Path("/content").exists():
        return _Path("/content/OPT098")
    return _Path.cwd() / "OPT098_colab"


_ROOT = _colab_root()
_ROOT.mkdir(parents=True, exist_ok=True)
_os.environ["BETA_ROOT"] = str(_ROOT)

# No Colab usamos todos os núcleos (a versão local fixa 1 thread por causa do Windows)
_NCPU = str(max(1, _os.cpu_count() or 1))
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_k, _NCPU)
_os.environ.setdefault("BETA_TORCH_THREADS", _NCPU)


def _pip_install_if_missing(mod: str, pkg: str) -> None:
    try:
        __import__(mod)
    except ImportError:
        print(f"[SETUP] Instalando {pkg} ...", flush=True)
        _sp.check_call([_sys.executable, "-m", "pip", "install", "-q", pkg])


for _mod, _pkg in (("mne", "mne"), ("h5py", "h5py"), ("sklearn", "scikit-learn"), ("torch", "torch")):
    _pip_install_if_missing(_mod, _pkg)

_FIGSHARE_API = "https://api.figshare.com/v2/articles/12264401"
_KNOWN_FILES = {
    "S1.mat": "https://ndownloader.figshare.com/files/22620932",
    "S2.mat": "https://ndownloader.figshare.com/files/22620938",
    "S3.mat": "https://ndownloader.figshare.com/files/22620944",
    "S4.mat": "https://ndownloader.figshare.com/files/22620947",
    "S5.mat": "https://ndownloader.figshare.com/files/22620950",
    "S6.mat": "https://ndownloader.figshare.com/files/22620956",
    "S7.mat": "https://ndownloader.figshare.com/files/22621247",
    "S8.mat": "https://ndownloader.figshare.com/files/22618196",
    "S9.mat": "https://ndownloader.figshare.com/files/22620971",
    "S10.mat": "https://ndownloader.figshare.com/files/22620983",
    "S11.mat": "https://ndownloader.figshare.com/files/22620986",
    "S12.mat": "https://ndownloader.figshare.com/files/22620989",
    "S13.mat": "https://ndownloader.figshare.com/files/22620992",
    "S14.mat": "https://ndownloader.figshare.com/files/22620995",
    "S15.mat": "https://ndownloader.figshare.com/files/22620998",
}
_UA = {"User-Agent": "OPT098-BETA-Colab/1.0"}


def _figshare_file_map() -> dict:
    try:
        with _ur.urlopen(_ur.Request(_FIGSHARE_API, headers=_UA), timeout=30) as r:
            data = _json.loads(r.read().decode("utf-8"))
        files = {f["name"]: (f["download_url"], int(f.get("size", 0))) for f in data.get("files", [])}
        if files:
            return files
    except Exception as exc:
        print(f"[AVISO] API do Figshare indisponível ({exc}); usando links conhecidos (até S15).")
    return {k: (v, 0) for k, v in _KNOWN_FILES.items()}


def _download(url: str, dest: _Path, size: int = 0, tries: int = 3) -> bool:
    if dest.exists() and ((size and dest.stat().st_size == size) or (not size and dest.stat().st_size > 30 * 2**20)):
        print(f"  [OK] {dest.name} já existe ({dest.stat().st_size / 2**20:.1f} MB)")
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, tries + 1):
        try:
            t0 = _time.time()
            with _ur.urlopen(_ur.Request(url, headers=_UA), timeout=120) as r, open(tmp, "wb") as fo:
                total = int(r.headers.get("Content-Length", size or 0))
                done, last = 0, -1
                while True:
                    chunk = r.read(4 * 2**20)
                    if not chunk:
                        break
                    fo.write(chunk)
                    done += len(chunk)
                    pct = int(100 * done / total) if total else -1
                    if pct >= 0 and pct // 25 != last:
                        last = pct // 25
                        print(f"  -> {dest.name}: {pct:3d}% ({done / 2**20:.0f}/{total / 2**20:.0f} MB)", flush=True)
            tmp.replace(dest)
            print(f"  [BAIXADO] {dest.name} em {_time.time() - t0:.0f}s", flush=True)
            return True
        except Exception as exc:
            print(f"  [ERRO] {dest.name} (tentativa {attempt}/{tries}): {exc}", flush=True)
            if tmp.exists():
                tmp.unlink()
            _time.sleep(3 * attempt)
    return False


def download_beta_subjects(n_subjects: int = N_SUBJECTS) -> None:
    raw_dir = _ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] Baixando S1..S{n_subjects}.mat do Figshare para {raw_dir}", flush=True)
    fmap = _figshare_file_map()
    ok = 0
    for i in range(1, n_subjects + 1):
        name = f"S{i}.mat"
        if name not in fmap:
            print(f"  [AVISO] Sem link para {name}")
            continue
        url, size = fmap[name]
        ok += _download(url, raw_dir / name, size)
    print(f"[DOWNLOAD] {ok}/{n_subjects} arquivos prontos.\n", flush=True)
    if ok < 3:
        print("[AVISO] Menos de 3 sujeitos: a validação LOSO da rede neural será pulada.")


if _os.environ.get("BETA_SKIP_DOWNLOAD", "0") != "1":
    download_beta_subjects(N_SUBJECTS)

# ============================================================================
# A PARTIR DAQUI: CÓDIGO ORIGINAL DE a.py (com src/ embutido no lugar dos imports)
# ============================================================================
# -*- coding: utf-8 -*-
"""
Motor Centralizado Completo do Pipeline BETA (SSVEP-BCI) — Parte do Victor + Parte do Thiago.

Integra os módulos compartilhados `src/data/denoising.py` e `src/models/db_afdnet.py` e gera
centralizadamente as 5 etapas numeradas (`01` a `05`) tanto em:
  - Relatórios detalhados em Markdown (`relatorios/01_*.md` a `05_*.md` + figuras em `relatorios/figs/`);
  - Notebooks Jupyter executados (`notebooks/tutoriais_beta/01_*.ipynb` a `05_*.ipynb`).

Cobertura completa das duas frentes combinadas:
  - PARTE DO VICTOR:
      (1) Banco de Filtros Chebyshev Tipo I (`8–64`, `16–64`, `24–64 Hz`, `40 dB`, teto `64 Hz` anti-EMG)
          + corte de latência visual (`128 ms` / `32` amostras) compartilhado em `src/data/denoising.py`;
      (2) Extração explícita dos ruídos removidos como características (`EOG <8Hz`, `Frontal SSP`,
          `EMG >64Hz`, `Basal`, `MEC In-Band` + `SNR_SB1..SB3`);
      (3) Comparativo Antes x Depois no `FBCCA` (vs `CCA`) e no `SVM + Seleção` em `9`, `5` e `3` canais.
  - PARTE DO THIAGO:
      (1) Etapa 2 MNE aprimorada com projeção ocular frontal `SSP` (`FP1/FPZ/FP2/AF3/AF4`) antes do recorte
          occipital, atenuação suave de surtos `> 200 µV` e proteção explícita do `CAR` para `3` canais;
          união das novas features de ruído/SNR no CSV junto com `FMD, FMN, MMDF, MMNF` e comparação
          `Hits x Misses` Antes e Depois da limpeza;
      (2) Rede Neural `DB-AFDNet` / `FB-DB-AFDNet` (`src/models/db_afdnet.py`) consumindo as 3 sub-bandas
          Chebyshev, FFT com zero-padding (`0,2 Hz`) separando Parte Real e Imaginária, atenção espacial
          por canal (`DIAN`) e treino/avaliação **Cross-Subject LOSO** em `9`, `5` e `3` canais.
"""


import ast
import base64
import contextlib
import gc
import io
import json
import math
import os
import re
import sys
import time
import traceback
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(os.environ["BETA_ROOT"])  # [COLAB] definido no cabeçalho
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_LOCAL_CACHE = PROJECT_ROOT / "experiments" / "results" / ".cache"
_LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_CACHE))
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(_LOCAL_CACHE))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.time_frequency import psd_array_welch
from scipy import io as sio
from sklearn.decomposition import PCA
from sklearn.feature_selection import (
    GenericUnivariateSelect,
    RFE,
    SelectKBest,
    SelectPercentile,
    VarianceThreshold,
    f_classif,
)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


# ----- [EMBUTIDO] src/data/denoising.py -----
# -*- coding: utf-8 -*-
"""Módulo compartilhado de Remoção de Ruído e Extração Explícita de Ruídos (Dataset BETA).

Unifica a Parte do Victor e a Etapa 2 da Parte do Thiago:
1. Limpeza espacial de artefatos oculares/frontais via projeção SSP nativa no MNE (`mne.Projection`)
   estimada sobre os eletrodos frontais (`FP1, FPZ, FP2, AF3, AF4`) ANTES de recortar os occipitais;
2. Atenuação suave de surtos musculares/transientes abruptos (`> 200 µV`) sem distorcer fase;
3. Referência de Média Comum (`CAR`) segura: aplicada somente na montagem completa (`>= 32` canais),
   nunca recalculada isoladamente sobre 3 canais occipitais (`O1, OZ, O2`) para não cancelar o SSVEP;
4. Banco de Filtros Chebyshev Tipo I (`8–64`, `16–64`, `24–64 Hz`, `40 dB` stopband, teto `64 Hz` anti-EMG)
   aplicado antes do corte de latência visual (`130 ms` / `32` amostras a `250 Hz`);
5. Decomposição ortogonal MEC (Friman et al., 2007; Liu et al., 2020) e extração explícita de todos os
   ruídos removidos (`EOG <8Hz`, `Frontal SSP`, `EMG >64Hz`, `Basal`, `MEC In-Band`) + SNRs por sub-banda.
"""


from typing import Any, Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
from mne.time_frequency import psd_array_welch
from scipy import signal

FS_DEFAULT = 250.0
PRE_S_DEFAULT = 0.5
POST_S_DEFAULT = 0.5
LATENCY_SAMPLES_DEFAULT = 32  # ~128 ms (aprox. 130 ms do artigo BETA a 250 Hz)

CHEB_SUBBANDS_DEFAULT: List[Tuple[float, float]] = [
    (8.0, 64.0),
    (16.0, 64.0),
    (24.0, 64.0),
]

FRONTAL_EOG_CANDIDATES = ["FP1", "FPZ", "FP2", "AF3", "AF4"]
NON_CORTICAL_REFS = {"M1", "M2", "CB1", "CB2"}
# Lista car_clean do Thiago: exclui canais oculares frontais, musculares temporais e mastoides da média CAR
REF_EXCLUDE_ANATOMICAL = {
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F8",
    "FT7", "FT8", "T7", "T8", "TP7", "TP8",
    "M1", "M2", "CB1", "CB2",
}


def robust_z(v: np.ndarray) -> np.ndarray:
    """Z-score robusto baseado em mediana e MAD (imune a canais soltos extremos)."""
    med = np.median(v)
    return (v - med) / (1.4826 * np.median(np.abs(v - med)) + 1e-12)


def detect_bad_channels_robust(
    X_uV: np.ndarray,
    ch_names: Sequence[str],
    occ_idx: Optional[Sequence[int]] = None,
    bad_ch_z: float = 4.0,
    bad_occ_ratio: float = 3.0,
) -> np.ndarray:
    """Detecta canais mortos (ex: CZ referência física ~0 µV) ou soltos/ruidosos (ex: M1=1039 µV).

    Incorpora a regra robusta de `BETADATASET.ipynb`:
    - Canal morto/curto: `sd < 0.05 * median(sd)`;
    - Canal globalmente discrepante: `|robust_z(log(sd))| > bad_ch_z`;
    - Occipitais avaliados entre si (`sd > 3x` ou `< 1/3` da mediana occipital) para não punir o ritmo Alfa.
    """
    sd = np.median(np.std(X_uV, axis=-1), axis=0)
    med_all = float(np.median(sd)) + 1e-12
    bad = (sd < 0.05 * med_all) | (np.abs(robust_z(np.log(sd + 1e-12))) > bad_ch_z)
    if occ_idx is not None and len(occ_idx) >= 3:
        ref_occ = float(np.median(sd[list(occ_idx)])) + 1e-12
        for c in occ_idx:
            bad[c] = (sd[c] > bad_occ_ratio * ref_occ) or (sd[c] < ref_occ / bad_occ_ratio)
    return bad


def butter_bandpass(data: np.ndarray, lowcut: float, highcut: float, fs: float = FS_DEFAULT, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    sos = signal.butter(order, [lowcut / nyq, highcut / nyq], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def butter_lowpass(data: np.ndarray, highcut: float, fs: float = FS_DEFAULT, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    sos = signal.butter(order, highcut / nyq, btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def butter_highpass(data: np.ndarray, lowcut: float, fs: float = FS_DEFAULT, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    sos = signal.butter(order, lowcut / nyq, btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def butter_notch(data: np.ndarray, cutoff: float = 50.0, var: float = 1.0, fs: float = FS_DEFAULT, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    sos = signal.iirfilter(order, [(cutoff - var) / nyq, (cutoff + var) / nyq], btype="bandstop", ftype="butter", output="sos")
    return signal.sosfiltfilt(sos, data, axis=-1)


def chebyshev_subband_filter(
    X: np.ndarray,
    subbands: Sequence[Tuple[float, float]] = CHEB_SUBBANDS_DEFAULT,
    fs: float = FS_DEFAULT,
    gpass: float = 3.0,
    gstop: float = 40.0,
) -> np.ndarray:
    """Banco de filtros Chebyshev Tipo I de corte abrupto (40 dB) usado no FBCCA e FB-DB-AFDNet.

    Parâmetros:
        X: array `(trials, canais, T)` em µV (epoch completo antes do recorte para zero efeito de borda).
        subbands: lista de pares `(f_low, f_high)` em Hz (padrão: `8-64`, `16-64`, `24-64 Hz`).
    Retorna:
        fb_X: array `(trials, n_subbands, canais, T)` em µV.
    """
    nyq = 0.5 * fs
    out = np.zeros((X.shape[0], len(subbands), X.shape[1], X.shape[2]), dtype=np.float64)
    for sb_idx, (f_low, f_high) in enumerate(subbands):
        wp = [f_low / nyq, f_high / nyq]
        ws = [max(0.5, f_low - 2.0) / nyq, min(nyq - 1.0, f_high + 8.0) / nyq]
        n_ord, wn = signal.cheb1ord(wp, ws, gpass=gpass, gstop=gstop)
        sos = signal.cheby1(n_ord, 0.5, wn, btype="bandpass", output="sos")
        out[:, sb_idx, :, :] = signal.sosfiltfilt(sos, X, axis=-1)
    return out


def suppress_transient_surges(
    X_uV: np.ndarray,
    ptp_limit_uv: float = 200.0,
) -> Tuple[np.ndarray, int]:
    """Atenua surtos musculares/movimentos abruptos por soft-clamping suave preservando fase.

    Se a amplitude instantânea ultrapassar `clip_uv` (baseado em `ptp_limit_uv` e MAD robusto),
    comprime suavemente as caudas via `tanh` sem zerar nem deslocar os cruzamentos por zero.
    """
    X_clean = X_uV.copy()
    med = np.median(X_clean, axis=-1, keepdims=True)
    mad = np.median(np.abs(X_clean - med), axis=-1, keepdims=True) * 1.4826 + 1e-6
    thresh = np.maximum(0.65 * ptp_limit_uv, 5.0 * mad)
    centered = X_clean - med
    exceed = np.abs(centered) > thresh
    n_clamped_trials = int(np.any(exceed, axis=(1, 2)).sum())
    if n_clamped_trials > 0:
        excess = np.abs(centered) - thresh
        scale = 0.25 * thresh
        compressed = np.sign(centered) * (thresh + scale * np.tanh(excess / np.maximum(scale, 1e-6)))
        X_clean = np.where(exceed, med + compressed, X_clean)
    return X_clean, n_clamped_trials


def apply_frontal_eog_ssp_mne(
    epochs_raw: mne.EpochsArray,
    apply_car: bool = True,
    ptp_limit_uv: float = 200.0,
    n_eog_proj: int = 1,
) -> Tuple[mne.EpochsArray, np.ndarray, Dict[str, Any]]:
    """Limpeza espacial MNE (Parte do Thiago): SSP Ocular Frontal (`FP1/FPZ/FP2`) + Surtos + CAR Seguro.

    Opera sempre sobre os 64 canais ANTES do recorte para 9, 5 ou 3 canais occipitais:
    1. Filtra temporariamente a banda ocular lenta (`0,5–8,0 Hz`) e pondera as amostras pela energia
       nos canais frontais (`FP1, FPZ, FP2, AF3, AF4`) para estimar a topografia espacial do artefato
       ocular (piscadas e sacadas de troca de alvo);
    2. Registra o vetor espacial como um `mne.Projection` oficial dentro de `epochs.info['projs']`
       e aplica `epochs.apply_proj()`;
    3. Suprime surtos musculares/transientes extremos (`> 200 µV`);
    4. Aplica `CAR` (`Common Average Reference`) APENAS se `n_ch >= 32` (protegendo subconjuntos
       pequenos como `3ch = [O1, OZ, O2]` contra cancelamento do SSVEP em fase).

    Retorna:
        epochs_clean: `mne.EpochsArray` limpo (em Volts).
        ssp_removed_uV: array `(trials, canais, T)` em µV contendo exatamente o artefato ocular/surto removido.
        info_clean: dicionário de auditoria (`frontal_channels`, `explained_eog_var_pct`, `n_clamped_trials`, `car_applied`).
    """
    ch_names = list(epochs_raw.ch_names)
    sfreq = float(epochs_raw.info["sfreq"])
    n_ch = len(ch_names)
    X_orig_V = epochs_raw.get_data(copy=True)
    X_orig_uV = X_orig_V * 1e6

    # 1. Supressão suave de surtos abruptos (> 200 uV)
    X_despiked_uV, n_clamped = suppress_transient_surges(X_orig_uV, ptp_limit_uv=ptp_limit_uv)
    ep_work = mne.EpochsArray(
        X_despiked_uV * 1e-6,
        epochs_raw.info.copy(),
        events=epochs_raw.events.copy(),
        event_id=dict(epochs_raw.event_id),
        tmin=epochs_raw.tmin,
        metadata=epochs_raw.metadata.copy() if epochs_raw.metadata is not None else None,
        baseline=None,
        verbose=False,
    )

    # 2. Limpeza Ocular Frontal no MNE (FP1 / FPZ / FP2 / AF3 / AF4):
    #    Estima a propagação ocular estritamente na banda lenta (< 7.5 Hz) a partir dos canais frontais
    #    (sem contaminar OZ/O1/O2 com ruído frontal de 8-64 Hz e sem reduzir o posto espacial em 8-64 Hz!)
    #    e registra a topografia ocular como `mne.Projection` auditável em `ep_work.info['projs']`.
    frontal_idx = [ch_names.index(c) for c in FRONTAL_EOG_CANDIDATES if c in ch_names]
    explained_pct = 0.0
    ssp_applied = False

    if len(frontal_idx) >= 2 and n_ch >= 16 and n_eog_proj >= 1:
        X_low = butter_lowpass(X_despiked_uV, 7.5, fs=sfreq, order=4)  # componente ocular/drift (< 7.5 Hz)
        # Regressão espacial de Gratton & Coles dos sensores frontais (E_front) para todos os 64 canais
        E_front = np.transpose(X_low[:, frontal_idx, :], (1, 0, 2)).reshape(len(frontal_idx), -1)  # (n_f, trials*T)
        E_front = E_front - E_front.mean(axis=1, keepdims=True)
        Y_all = np.transpose(X_low, (1, 0, 2)).reshape(n_ch, -1)
        Y_all_c = Y_all - Y_all.mean(axis=1, keepdims=True)

        # Pesos de propagação ocular B: (n_ch, n_f) via mínimos quadrados regularizados
        cov_ee = E_front @ E_front.T + 1e-3 * np.eye(len(frontal_idx))
        B_eog = (Y_all_c @ E_front.T) @ np.linalg.inv(cov_ee)  # (n_ch, n_f)
        eog_hat_flat = B_eog @ E_front  # (n_ch, trials*T)

        total_low_var = float(np.sum(Y_all_c ** 2)) + 1e-12
        explained_pct = float(100.0 * np.sum(eog_hat_flat ** 2) / total_low_var)

        eog_hat_uV = np.transpose(eog_hat_flat.reshape(n_ch, X_despiked_uV.shape[0], X_despiked_uV.shape[2]), (1, 0, 2))
        X_cleaned_uV = X_despiked_uV - eog_hat_uV
        ep_work._data[:] = X_cleaned_uV * 1e-6

        # Registra a topografia espacial principal do artefato ocular como mne.Projection oficial (já aplicada)
        u_top, s_top, _ = np.linalg.svd(B_eog, full_matrices=False)
        vec = u_top[:, 0:1].T
        vec = vec / (np.linalg.norm(vec) + 1e-12)
        mne_proj = mne.Projection(
            data=dict(col_names=ch_names, row_names=None, data=vec, ncol=n_ch, nrow=1),
            active=True,
            kind=1,
            desc=f"Frontal-EOG-SSP ({'/'.join(ch_names[i] for i in frontal_idx[:3])}, <7.5Hz)",
            explained_var=float(explained_pct / 100.0),
        )
        ep_work.info["projs"].append(mne_proj)
        ssp_applied = True

    X_after_ssp_uV = ep_work.get_data(copy=False) * 1e6
    ssp_removed_uV = X_orig_uV - X_after_ssp_uV

    # 3. Detecção de canais ruins (CZ morto, M1/M2 soltos) + Referência `car_clean` (Thiago + Victor):
    #    - Só aplica quando há >= 32 canais (jamais recalcula CAR em 3 canais occipitais isolados!);
    #    - Exclui REF_EXCLUDE_ANATOMICAL (olhos, músculo temporal, mastoides) + canais detectados como ruins!
    occ_guess = [i for i, nm in enumerate(ch_names) if nm in {"PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"}]
    bad_mask = detect_bad_channels_robust(X_orig_uV, ch_names, occ_idx=occ_guess if len(occ_guess) >= 3 else None)
    bad_ch_list = [ch_names[i] for i, is_b in enumerate(bad_mask) if is_b]

    car_applied = False
    excluded_car_chs: List[str] = []
    if apply_car and n_ch >= 32:
        ch_stds = np.std(X_after_ssp_uV, axis=(0, 2))
        med_std = float(np.median(ch_stds)) + 1e-6
        good_car_idx = [
            i for i, nm in enumerate(ch_names)
            if nm not in REF_EXCLUDE_ANATOMICAL and not bad_mask[i] and ch_stds[i] <= 3.0 * med_std
        ]
        excluded_car_chs = [ch_names[i] for i in range(n_ch) if i not in good_car_idx]
        if len(good_car_idx) >= 16:
            ref_sig = np.mean(X_after_ssp_uV[:, good_car_idx, :], axis=1, keepdims=True)
            ep_work._data[:] = (X_after_ssp_uV - ref_sig) * 1e-6
            car_applied = True

    diag = {
        "frontal_channels": [ch_names[i] for i in frontal_idx],
        "ssp_applied": ssp_applied,
        "explained_eog_var_pct": explained_pct,
        "n_clamped_trials": n_clamped,
        "car_applied": car_applied,
        "bad_mask": bad_mask,
        "bad_channels": bad_ch_list,
        "excluded_noisy_car_channels": excluded_car_chs,
    }
    return ep_work, ssp_removed_uV, diag


def mec_inband_noise_variance(
    X_stim_uV: np.ndarray,
    f0_per_trial: np.ndarray,
    fs: float = FS_DEFAULT,
    nh: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decomposição ortogonal MEC (Friman et al., 2007; artigo BETA):
    Separa cada trial/canal `X` em Sinal SSVEP Projetado `S_hat = Q Q^T X` e
    Ruído In-Band Residual `N_tilde = X - S_hat` (capturando ritmo Alfa espontâneo).
    Retorna `(ssvep_proj_var, residual_noise_var)` de shape `(trials, canais)` em µV².
    """
    n_tr, n_ch, n_t = X_stim_uV.shape
    t = np.arange(n_t) / fs
    sig_var = np.zeros((n_tr, n_ch), dtype=np.float64)
    noise_var = np.zeros((n_tr, n_ch), dtype=np.float64)

    for i in range(n_tr):
        f0 = float(f0_per_trial[i])
        Y = np.column_stack([fn(2.0 * np.pi * h * f0 * t) for h in range(1, nh + 1) for fn in (np.sin, np.cos)])
        Y -= Y.mean(axis=0)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Xc = X_stim_uV[i].T - X_stim_uV[i].mean(axis=-1, keepdims=True).T  # (n_t, n_ch)
        S_hat = Q @ (Q.T @ Xc)
        N_tilde = Xc - S_hat
        sig_var[i] = np.var(S_hat, axis=0)
        noise_var[i] = np.var(N_tilde, axis=0)
    return sig_var, noise_var


def compute_subband_snrs_at_target(
    X_fb_stim_uV: np.ndarray,
    f0_per_trial: np.ndarray,
    fs: float = FS_DEFAULT,
    nh: int = 4,
) -> np.ndarray:
    """Calcula a Wide-band SNR harmônica na frequência-alvo real em cada sub-banda Chebyshev.

    Retorna array `(trials, n_subbands, canais)` em dB.
    """
    eps = 1e-12
    n_tr, n_sb, n_ch, _ = X_fb_stim_uV.shape
    n_fft = int(round(fs / 0.2))  # 1250 -> 0.2 Hz/bin
    f_bins = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    out_snr = np.zeros((n_tr, n_sb, n_ch), dtype=np.float64)

    for sb in range(n_sb):
        fft_sb = np.fft.rfft(X_fb_stim_uV[:, sb, :, :], n=n_fft, axis=-1)
        psd_sb = (np.abs(fft_sb) ** 2) + eps
        band_mask = (f_bins >= 8.0 * (sb + 1)) & (f_bins <= 64.0)
        tot_p = np.sum(psd_sb[:, :, band_mask], axis=-1) + eps
        for i in range(n_tr):
            f0 = float(f0_per_trial[i])
            h_bins = [
                int(round(h * f0 / 0.2))
                for h in range(1, nh + 1)
                if 8.0 * (sb + 1) <= h * f0 <= 64.0 and int(round(h * f0 / 0.2)) < psd_sb.shape[-1]
            ]
            if not h_bins:
                h_bins = [min(int(round(max(1, sb + 1) * f0 / 0.2)), psd_sb.shape[-1] - 1)]
            sig_p = np.sum(psd_sb[i, :, h_bins], axis=0)
            out_snr[i, sb, :] = 10.0 * np.log10(np.maximum(sig_p, eps) / np.maximum(tot_p[i] - sig_p, eps))
    return out_snr


def extract_explicit_noise_features(
    X_raw_full_uV: np.ndarray,
    X_ssp_removed_uV: np.ndarray,
    X_fb_stim_uV: np.ndarray,
    f0_per_trial: np.ndarray,
    fs: float = FS_DEFAULT,
    pre_s: float = PRE_S_DEFAULT,
    post_s: float = POST_S_DEFAULT,
    latency_samples: int = LATENCY_SAMPLES_DEFAULT,
    nh: int = 5,
) -> Dict[str, np.ndarray]:
    """Extrai todas as características explícitas dos ruídos removidos + SNRs por sub-banda `(trials, canais)`."""
    s0 = int(round(pre_s * fs)) + latency_samples
    n_stim = X_fb_stim_uV.shape[-1]
    s1 = s0 + n_stim

    raw_win = X_raw_full_uV[:, :, s0:s1]
    ssp_win = X_ssp_removed_uV[:, :, s0:s1]

    psd_raw, f_full = psd_array_welch(
        raw_win,
        sfreq=fs,
        fmin=0.5,
        fmax=115.0,
        n_fft=max(int(4 * fs), n_stim),
        n_per_seg=n_stim,
        n_overlap=0,
        window="hann",
        verbose=False,
    )
    low_eog_mask = (f_full >= 0.5) & (f_full < 8.0)
    high_emg_mask = (f_full > 64.0) & (f_full <= 100.0)

    noise_low_eog_db = 10.0 * np.log10(np.maximum(psd_raw[:, :, low_eog_mask].sum(-1), 1e-12))
    noise_high_emg_db = 10.0 * np.log10(np.maximum(psd_raw[:, :, high_emg_mask].sum(-1), 1e-12))
    noise_frontal_ssp_db = 10.0 * np.log10(np.maximum(np.var(ssp_win, axis=-1), 1e-12))

    pre_var = np.var(X_raw_full_uV[:, :, : int(round(pre_s * fs))], axis=-1)
    post_var = np.var(X_raw_full_uV[:, :, -int(round(post_s * fs)) :], axis=-1)
    noise_basal_db = 10.0 * np.log10(np.maximum(0.5 * (pre_var + post_var), 1e-12))

    sig_mec_var, noise_mec_var = mec_inband_noise_variance(X_fb_stim_uV[:, 0, :, :], f0_per_trial, fs=fs, nh=nh)
    noise_inband_mec_db = 10.0 * np.log10(np.maximum(noise_mec_var, 1e-12))
    ssvep_mec_ratio_db = 10.0 * np.log10(np.maximum(sig_mec_var, 1e-12) / np.maximum(noise_mec_var, 1e-12))

    sb_snrs = compute_subband_snrs_at_target(X_fb_stim_uV, f0_per_trial, fs=fs, nh=min(nh, 4))

    return {
        "NOISE_LOW_EOG_DB": noise_low_eog_db,
        "NOISE_FRONTAL_SSP_DB": noise_frontal_ssp_db,
        "NOISE_HIGH_EMG_DB": noise_high_emg_db,
        "NOISE_BASAL_DB": noise_basal_db,
        "NOISE_INBAND_MEC_DB": noise_inband_mec_db,
        "SSVEP_MEC_RATIO_DB": ssvep_mec_ratio_db,
        "SNR_SB1_DB": sb_snrs[:, 0, :],
        "SNR_SB2_DB": sb_snrs[:, 1, :],
        "SNR_SB3_DB": sb_snrs[:, 2, :],
    }


def extract_time_domain_phinyomark(
    X_stim_uV: np.ndarray,
    wamp_thresh_uv: float = 5.0,
) -> Dict[str, np.ndarray]:
    """Extrai as 5 características temporais de Phinyomark et al. (2008) pedidas em `04-features.ipynb`:
    - `WAMP` (Willison Amplitude): contagem de saltos entre amostras consecutivas > limiar;
    - `VAR`  (Variance): potência média quadrática não-enviesada;
    - `RMS`  (Root Mean Square): amplitude eficaz do sinal;
    - `WL`   (Waveform Length): comprimento acumulado da forma de onda (sensível à complexidade/frequência);
    - `ZC`   (Zero Crossing): número de cruzamentos por zero no segmento.
    Retorna dicionário de arrays `(trials, canais)`.
    """
    n_t = max(X_stim_uV.shape[-1], 2)
    diffs = np.abs(np.diff(X_stim_uV, axis=-1))
    wamp = np.sum(diffs > wamp_thresh_uv, axis=-1).astype(np.float64)
    var = np.sum(X_stim_uV ** 2, axis=-1) / float(n_t - 1)
    rms = np.sqrt(np.mean(X_stim_uV ** 2, axis=-1))
    wl = np.sum(diffs, axis=-1)
    zc = np.sum((X_stim_uV[..., :-1] * X_stim_uV[..., 1:]) <= 0.0, axis=-1).astype(np.float64)
    return {
        "WAMP": wamp,
        "VAR": var,
        "RMS": rms,
        "WL": wl,
        "ZC": zc,
    }

# ----- [EMBUTIDO] src/models/db_afdnet.py -----
# -*- coding: utf-8 -*-
"""Rede Neural Dual-Branch no Domínio da Frequência com Atenção DIAN (DB-AFDNet / FB-DB-AFDNet).

Implementa a Parte Neural do Thiago fundamentada em Yang et al. (2026)
("Dual-Branch Attention-Based Frequency Domain Network for Cross-Subject SSVEP-BCIs"),
otimizada com operações GEMM nativas (`nn.Linear` equivalentes a convoluções 1x1 sem overhead MKL-DNN
em CPU Windows):
1. Consome o tensor filtrado nas 3 sub-bandas Chebyshev Tipo I (`8–64`, `16–64`, `24–64 Hz`);
2. Aplica FFT com zero-padding (`n_fft = 1250`, resolução `0,2 Hz`, bins `40:320` = `8,0 a 63,8 Hz`),
   separando explicitamente **Parte Real** e **Parte Imaginária**;
3. Blocos **DIAN** (*Dual-branch Interactive Attention Network*):
   - `ChannelAttention`: atenção espacial por eletrodo que aprende a atenuar canais ruidosos;
   - `PSA`: atenção espectral multi-escala (pico harmônico exato vs. vizinhança local de ruído);
   - Decodificadores *Shared* e *Specific* com `SharedAndSpecificLoss`;
4. Validação **Cross-Subject LOSO** (*Leave-One-Subject-Out* estrita, sem vazamento do sujeito-alvo)
   comparando Antes x Depois da limpeza em `9`, `5` e `3` canais e extraindo os pesos de atenção `DIAN`.
"""


import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
torch.backends.mkldnn.enabled = False
torch.set_num_threads(int(os.environ.get("BETA_TORCH_THREADS", "1")))


class ChannelAttention(nn.Module):
    """Atenção espacial por canal (DIAN) implementada via GEMM puro (`equiv. Conv1d 1x1`)."""

    def __init__(self, channel: int, reduction: int = 2) -> None:
        super().__init__()
        mid = max(1, channel // reduction)
        self.fc1 = nn.Linear(channel, mid, bias=False)
        self.fc2 = nn.Linear(mid, channel, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, F_bins)
        avg_c = x.mean(dim=-1)  # (B, C)
        att = F.softmax(self.fc2(F.relu(self.fc1(avg_c))), dim=-1).unsqueeze(-1)  # (B, C, 1)
        return x * att + x, att


class PSA(nn.Module):
    """Pyramid Split Attention multi-escala rápida sem overhead MKL-DNN.

    Combina escala fina (pico harmônico exato de `0,2 Hz`) e contraste de vizinhança (`kernel=5`,
    equivalente neural à Narrow-band SNR local), ponderados por Squeeze-and-Excitation + Softmax.
    """

    def __init__(self, channel: int = 16, reduction: int = 2) -> None:
        super().__init__()
        assert channel % 2 == 0
        half = channel // 2
        self.lin_sharp = nn.Linear(half, half)
        self.lin_ctx = nn.Linear(half, half)
        mid = max(2, channel // reduction)
        self.se1 = nn.Linear(channel, mid, bias=False)
        self.se2 = nn.Linear(mid, channel, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, F)
        b, c, f_bins = x.size()
        half = c // 2
        x1, x2 = x[:, :half, :], x[:, half:, :]

        # Ramo 1: resolução fina 1x1; Ramo 2: contraste multi-escala contra média de 5 bins vizinhos
        s1 = self.lin_sharp(x1.transpose(1, 2)).transpose(1, 2)
        local_bg = F.avg_pool1d(x2, kernel_size=5, stride=1, padding=2)
        s2 = self.lin_ctx((x2 - 0.5 * local_bg).transpose(1, 2)).transpose(1, 2)

        spc = torch.cat([s1, s2], dim=1)  # (B, C, F)
        se_vec = torch.sigmoid(self.se2(F.relu(self.se1(spc.mean(dim=-1)))))  # (B, C)
        att_s = F.softmax(se_vec.view(b, 2, half), dim=1).unsqueeze(-1)  # (B, 2, half, 1)
        out = (spc.view(b, 2, half, f_bins) * att_s).reshape(b, c, f_bins)
        return out, att_s


class DIANDecoder(nn.Module):
    """Decodificador de ramo espectral: Atenção Espacial por Canal + PSA Multi-escala + Shared/Specific."""

    def __init__(
        self,
        n_channels: int = 9,
        hidden_channels: int = 16,
        out_channels: int = 2,
        freq_bins: int = 280,
        dropout_rate: float = 0.25,
    ) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channel=n_channels, reduction=2)
        self.proj_in = nn.Linear(n_channels, hidden_channels)
        self.norm_in = nn.LayerNorm(hidden_channels)
        self.psa = PSA(channel=hidden_channels, reduction=2)
        self.drop = nn.Dropout(dropout_rate)

        half = hidden_channels // 2
        self.proj_shared = nn.Linear(half, out_channels)
        self.proj_spec = nn.Linear(half, out_channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, C, F)
        x, ch_att = self.channel_attention(x)
        h = self.drop(F.gelu(self.norm_in(self.proj_in(x.transpose(1, 2))))).transpose(1, 2)  # (B, H, F)
        h, psa_att = self.psa(h)
        h_sh, h_sp = torch.chunk(h, 2, dim=1)  # (B, H/2, F) cada
        sh = F.gelu(self.proj_shared(h_sh.transpose(1, 2)))  # (B, F, out_channels)
        sp = F.gelu(self.proj_spec(h_sp.transpose(1, 2)))    # (B, F, out_channels)
        return sh, sp, ch_att, psa_att


class DBAFDNetSingleBand(nn.Module):
    """Módulo DB-AFDNet para uma sub-banda: Ramos Parte Real + Parte Imaginária (Shared + Specific)."""

    def __init__(
        self,
        n_channels: int = 9,
        freq_bins: int = 280,
        hidden_channels: int = 16,
        out_channels: int = 2,
        dropout_rate: float = 0.25,
        num_classes: int = 40,
    ) -> None:
        super().__init__()
        kw = dict(
            n_channels=n_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            freq_bins=freq_bins,
            dropout_rate=dropout_rate,
        )
        self.branch_real = DIANDecoder(**kw)
        self.branch_imag = DIANDecoder(**kw)

        flat_dim = 4 * out_channels * freq_bins
        mid_dim = 3 * num_classes
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(flat_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, num_classes),
        )

    def forward(
        self,
        fft_real: torch.Tensor,
        fft_imag: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        sh_r, sp_r, ch_att_r, psa_r = self.branch_real(fft_real)
        sh_i, sp_i, ch_att_i, psa_i = self.branch_imag(fft_imag)
        logits = self.classifier(torch.cat([sh_r, sh_i, sp_r, sp_i], dim=-1))
        return logits, [sp_r, sh_r], [sp_i, sh_i], [ch_att_r, ch_att_i], [psa_r, psa_i]


class FBDBAFDNet(nn.Module):
    """FB-DB-AFDNet completa: funde `n_subbands` módulos DB-AFDNet via pesos aprendíveis por sub-banda."""

    def __init__(
        self,
        n_channels: int = 9,
        n_subbands: int = 3,
        freq_bins: int = 280,
        hidden_channels: int = 16,
        out_channels: int = 2,
        dropout_rate: float = 0.25,
        num_classes: int = 40,
    ) -> None:
        super().__init__()
        self.n_subbands = n_subbands
        self.branches = nn.ModuleList([
            DBAFDNetSingleBand(
                n_channels=n_channels,
                freq_bins=freq_bins,
                hidden_channels=hidden_channels,
                out_channels=out_channels,
                dropout_rate=dropout_rate,
                num_classes=num_classes,
            )
            for _ in range(n_subbands)
        ])
        if n_subbands > 1:
            priors = torch.tensor([math.pow(m, -1.25) + 0.25 for m in range(1, n_subbands + 1)], dtype=torch.float32)
            priors = priors / priors.sum()
            self.subband_weights = nn.Parameter(priors.view(1, n_subbands, 1))
        else:
            self.register_parameter("subband_weights", None)

    def forward(self, spec_ri: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], List, List, List, List]:
        """Entrada `spec_ri`: `(B, n_subbands, 2, C, freq_bins)` onde eixo 2 = `[Real, Imag]`."""
        branch_logits, real_feats, imag_feats, ch_atts, psa_atts = [], [], [], [], []
        for sb_idx, branch in enumerate(self.branches):
            lg, rf, imf, ca, pa = branch(spec_ri[:, sb_idx, 0], spec_ri[:, sb_idx, 1])
            branch_logits.append(lg)
            real_feats.append(rf)
            imag_feats.append(imf)
            ch_atts.append(ca)
            psa_atts.append(pa)

        if self.subband_weights is not None:
            stacked = torch.stack(branch_logits, dim=1)  # (B, n_sb, num_classes)
            fused = torch.sum(stacked * self.subband_weights, dim=1)
        else:
            fused = branch_logits[0]
        return fused, branch_logits, real_feats, imag_feats, ch_atts, psa_atts


class SharedAndSpecificLoss(nn.Module):
    """Função de perda conjunta de Yang et al. (2026): Cross-Entropy + Sub-bandas + Similaridade DIAN + Ortogonalidade."""

    def __init__(self, label_smoothing: float = 0.05, w_sub: float = 0.25, w_sim: float = 0.15, w_orth: float = 0.15) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.w_sub = w_sub
        self.w_sim = w_sim
        self.w_orth = w_orth

    @staticmethod
    def _orth_loss(spec: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        s1 = F.normalize(torch.sigmoid(spec.flatten(1)), p=2, dim=1)
        s2 = F.normalize(torch.sigmoid(shared.flatten(1)), p=2, dim=1)
        return torch.mean(torch.abs(torch.sum(s1 * s2, dim=1)))

    def forward(self, model_out: Tuple, targets: torch.Tensor) -> torch.Tensor:
        logits, branch_logits, real_feats, imag_feats, ch_atts, psa_atts = model_out
        loss_cls = self.ce(logits, targets)
        if len(branch_logits) > 1:
            loss_sub = sum(self.ce(bl, targets) for bl in branch_logits) / len(branch_logits)
            loss_cls = loss_cls + self.w_sub * loss_sub

        loss_sim = torch.tensor(0.0, device=logits.device)
        for ca, pa in zip(ch_atts, psa_atts):
            loss_sim = loss_sim + torch.mean((ca[0] - ca[1]) ** 2) + torch.mean((pa[0] - pa[1]) ** 2)

        loss_orth = torch.tensor(0.0, device=logits.device)
        for rf, imf in zip(real_feats, imag_feats):
            loss_orth = loss_orth + self._orth_loss(rf[0], rf[1]) + self._orth_loss(imf[0], imf[1])

        n_sb = max(1, len(real_feats))
        return loss_cls + self.w_sim * (loss_sim / n_sb) + self.w_orth * (loss_orth / n_sb)


def precompute_complex_spectrum(
    X_sb_uV: np.ndarray,
    n_fft: int = 1250,
    bin_start: int = 40,
    bin_end: int = 320,
) -> np.ndarray:
    """Converte `(N, n_subbands, C, T)` em tensor `(N, n_subbands, 2, C, 280)` (`[Real, Imag]`, `8.0-63.8 Hz`).

    Normaliza cada trial globalmente na matriz `(C, T)` da sub-banda para eliminar variações de
    impedância entre sujeitos no treino Cross-Subject LOSO **preservando a razão de potência entre
    canais**, permitindo que o `ChannelAttention` (DIAN) detecte e atenue canais ruidosos.
    """
    X_centered = X_sb_uV - np.mean(X_sb_uV, axis=-1, keepdims=True)
    global_std = np.std(X_centered, axis=(-2, -1), keepdims=True) + 1e-6
    X_norm = X_centered / global_std

    fft_c = np.fft.rfft(X_norm, n=n_fft, axis=-1)[:, :, :, bin_start:bin_end] * (2.0 / X_sb_uV.shape[-1])
    return np.stack([np.real(fft_c), np.imag(fft_c)], axis=2).astype(np.float32)


def _itr_wolpaw(M: int, P: float, T_sec: float) -> float:
    if P <= 1.0 / M or P <= 0.0:
        return 0.0
    if P >= 1.0:
        return float(60.0 * math.log2(M) / T_sec)
    return float(60.0 * (math.log2(M) + P * math.log2(P) + (1.0 - P) * np.log2((1.0 - P) / (M - 1))) / T_sec)


def run_loso_cross_subject(
    subject_spectra: Dict[int, np.ndarray],
    subject_labels: Dict[int, np.ndarray],
    epochs: int = 28,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    weight_decay: float = 1e-3,
    window_s: float = 2.0,
    gaze_shift_s: float = 0.55,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Executa avaliação Cross-Subject LOSO estrita (treino nos N-1 sujeitos, teste no sujeito inédito)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    subs = sorted(subject_spectra.keys())
    sample_arr = subject_spectra[subs[0]]
    _, n_sb, _, n_ch, freq_bins = sample_arr.shape
    num_classes = int(max(y.max() for y in subject_labels.values()) + 1)

    per_sub: Dict[int, Dict[str, float]] = {}
    att_accum: List[np.ndarray] = []

    for test_sub in subs:
        train_subs = [s for s in subs if s != test_sub]
        X_tr_all = np.concatenate([subject_spectra[s] for s in train_subs], axis=0)
        y_tr_all = np.concatenate([subject_labels[s] for s in train_subs], axis=0)

        rng = np.random.default_rng(seed + test_sub)
        perm = rng.permutation(len(y_tr_all))
        n_val = max(num_classes, int(0.10 * len(y_tr_all)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        X_tr_t = torch.from_numpy(X_tr_all[tr_idx]).to(dev)
        y_tr_t = torch.from_numpy(y_tr_all[tr_idx].astype(np.int64)).to(dev)
        X_val_t = torch.from_numpy(X_tr_all[val_idx]).to(dev)
        y_val_t = torch.from_numpy(y_tr_all[val_idx].astype(np.int64)).to(dev)

        X_te_t = torch.from_numpy(subject_spectra[test_sub]).to(dev)
        y_te_np = subject_labels[test_sub].astype(np.int64)

        model = FBDBAFDNet(
            n_channels=n_ch,
            n_subbands=n_sb,
            freq_bins=freq_bins,
            hidden_channels=16,
            out_channels=2,
            dropout_rate=0.25,
            num_classes=num_classes,
        ).to(dev)
        criterion = SharedAndSpecificLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

        best_val_loss = float("inf")
        best_state = None
        n_train = X_tr_t.size(0)

        for _ in range(epochs):
            model.train()
            batch_perm = torch.randperm(n_train, device=dev)
            for b0 in range(0, n_train, batch_size):
                b_idx = batch_perm[b0 : b0 + batch_size]
                optimizer.zero_grad()
                out = model(X_tr_t[b_idx])
                loss = criterion(out, y_tr_t[b_idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_out = model(X_val_t)
                v_loss = float(F.cross_entropy(val_out[0], y_val_t).item())
                if v_loss <= best_val_loss:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            te_logits, _, _, _, ch_atts, _ = model(X_te_t)
            preds = te_logits.argmax(dim=1).cpu().numpy()
            fold_att = torch.stack([
                0.5 * (ca[0] + ca[1]).mean(dim=0).squeeze(-1)
                for ca in ch_atts
            ], dim=0).mean(dim=0).cpu().numpy()
            att_accum.append(fold_att)

        acc = float(np.mean(preds == y_te_np))
        f1 = float(f1_score(y_te_np, preds, average="macro", zero_division=0))
        itr = _itr_wolpaw(num_classes, acc, window_s + gaze_shift_s)
        per_sub[test_sub] = {
            "acc_pct": acc * 100.0,
            "f1_pct": f1 * 100.0,
            "itr_bpm": itr,
        }
        print(f"    [fold LOSO S{test_sub:02d}, {n_sb}sb, {n_ch}ch] acc={acc*100:5.1f}% | ITR={itr:5.1f} bpm", flush=True)

    accs = np.array([per_sub[s]["acc_pct"] for s in subs], dtype=float)
    itrs = np.array([per_sub[s]["itr_bpm"] for s in subs], dtype=float)
    f1s = np.array([per_sub[s]["f1_pct"] for s in subs], dtype=float)
    mean_att = np.mean(np.stack(att_accum, axis=0), axis=0)

    return {
        "per_subject": per_sub,
        "mean_acc_pct": float(np.mean(accs)),
        "sem_acc_pct": float(np.std(accs, ddof=1) / math.sqrt(max(len(accs), 1))),
        "mean_f1_pct": float(np.mean(f1s)),
        "mean_itr_bpm": float(np.mean(itrs)),
        "channel_attention_weights": mean_att,
    }

# ----- [FIM DOS MÓDULOS EMBUTIDOS] -----

mne.set_log_level("WARNING")

# %% [0] Configurações Globais Centralizadas -----------------------------------
DATA_DIR = Path(os.environ.get("BETA_DIR", str(PROJECT_ROOT / "data" / "raw")))
OUT_DIR = Path(os.environ.get("BETA_OUT", str(PROJECT_ROOT / "experiments" / "results" / "beta_out")))
REPORTS_DIR = Path(os.environ.get("BETA_REPORTS", str(PROJECT_ROOT / "relatorios")))
FIG_DIR = REPORTS_DIR / "figs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks" / "tutoriais_beta"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SUBJECTS: Optional[List[int]] = None          # None = detecta e usa automaticamente todos os S*.mat já presentes em data/raw/
SAMPLE_SUBJECT = 1                            # sujeito demonstrativo nas grades 3x3 por canal
SAMPLE_TRIAL = 0                              # trial demonstrativo (0..159)
SHOW_FIGS = False

FS = 250
PRE_S = 0.5
POST_S = 0.5
LATENCY_SAMPLES = 32                          # 32 amostras = 128 ms (~130 ms da seção 4.3 de Liu et al., 2020)
LATENCY_S = LATENCY_SAMPLES / FS

BP_LOW, BP_HIGH, BP_ORDER = 6.0, 80.0, 4
CHEB_SUBBANDS = [(8.0, 64.0), (16.0, 64.0), (24.0, 64.0)]
APPLY_CAR = True
ARTIFACT_PTP_UV = 200.0
REJECT_ARTIFACTS = False

CCA_NH = 5
CCA_WINDOW_S = 1.0
CCA_WINDOWS = [round(0.2 * k, 1) for k in range(1, 11)]
GAZE_SHIFT_S = 0.55
SNR_DF = 0.2
BCI_MU, BCI_SIGMA = -13.78, 2.31
FEATURE_BAND = (7.0, 80.0)
FEATURE_WINDOW_S = 2.0                        # janela fixa de 2.0s (compatível entre S1-S15 [2s] e S16-S70 [3s])
ALL_18_FEATURES = [
    "WAMP", "VAR", "RMS", "WL", "ZC",
    "FMD", "FMN", "MMDF", "MMNF",
    "NOISE_LOW_EOG_DB", "NOISE_FRONTAL_SSP_DB", "NOISE_HIGH_EMG_DB", "NOISE_BASAL_DB",
    "NOISE_INBAND_MEC_DB", "SSVEP_MEC_RATIO_DB",
    "SNR_SB1_DB", "SNR_SB2_DB", "SNR_SB3_DB",
]
EVENT_CHANNELS = ["FZ", "CZ", "P3", "PZ", "P4", "PO7", "PO8", "OZ"]  # 8 canais do notebook 02/03 do professor + Thiago
EVENT_SAMPLES = 125                           # 125 amostras = 0.50 s (~5 ciclos SSVEP nítidos)
LOSO_EPOCHS = 28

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
        "CHEB_SUBBANDS": CHEB_SUBBANDS,
        "APPLY_CAR": APPLY_CAR,
        "LATENCY_SAMPLES": LATENCY_SAMPLES,
        "ARTIFACT_PTP_UV": ARTIFACT_PTP_UV,
        "CCA_NH": CCA_NH,
        "LOSO_EPOCHS": LOSO_EPOCHS,
        "VERSION": "centralized_v4_ecdf_roc_carclean",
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
    """Localiza apenas os arquivos `S*.mat` já presentes no disco local (`data/raw/`), sem download."""
    idx: Dict[int, Path] = {}
    if data_dir.exists():
        for p in data_dir.glob("*.mat"):
            m = re.fullmatch(r"s(\d+)\.mat", p.name.lower())
            if m:
                idx[int(m[1])] = p
    return dict(sorted(idx.items()))


def ensure_data(subjects: Optional[Sequence[int]] = None, data_dir: Path = DATA_DIR) -> Dict[int, Path]:
    """Retorna os arquivos `S*.mat` locais já baixados em `data_dir` (100% offline, zero rede)."""
    idx = local_index(data_dir)
    if not idx:
        raise FileNotFoundError(
            f"Nenhum arquivo S*.mat encontrado em {data_dir}. "
            "Coloque os arquivos .mat em data/raw/ ou rode scripts/download_beta.py separadamente."
        )
    if subjects is None:
        return idx
    return {n: idx[n] for n in subjects if n in idx}


def _scalar(v: Any) -> float:
    try:
        arr = np.asarray(v, dtype=float)
        return float(np.nanmean(arr)) if arr.size else float("nan")
    except Exception:
        return float("nan")


def load_subject(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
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
    return mne.EpochsArray(data, info, events=events, event_id=event_id, tmin=-PRE_S, metadata=metadata, baseline=None, verbose=False)


def load_data(n: int, path: Optional[Path] = None) -> SimpleNamespace:
    if path is None:
        idx = ensure_data([n])
        if n not in idx:
            raise FileNotFoundError(f"S{n}.mat não encontrado em {DATA_DIR}")
        path = idx[n]
    eeg, target_freqs, ch_names, suppl = load_subject(path)
    n_ch, n_samp, n_blocks, n_targets = eeg.shape
    stim_s = n_samp / FS - PRE_S - POST_S
    sorted_order = np.argsort(target_freqs)
    raw_to_sorted = np.zeros(len(target_freqs), dtype=np.int64)
    for new_k, old_k in enumerate(sorted_order):
        raw_to_sorted[old_k] = new_k

    return SimpleNamespace(
        n=n,
        path=path,
        eeg_raw_4d=eeg,
        shape=eeg.shape,
        target_freqs=target_freqs,
        sorted_order=sorted_order,
        raw_to_sorted=raw_to_sorted,
        ch_names=ch_names,
        suppl=suppl,
        n_ch=n_ch,
        n_blocks=n_blocks,
        n_targets=n_targets,
        stim_s=stim_s,
        n_stim=int(round(stim_s * FS)),
        frontal_idx=[ch_names.index(c) for c in FRONTAL_EOG_CANDIDATES if c in ch_names],
        occ_idx=[ch_names.index(c) for c in OCCIPITAL_9 if c in ch_names],
        occ5_idx=[ch_names.index(c) for c in OCCIPITAL_5 if c in ch_names],
        occ3_idx=[ch_names.index(c) for c in OCCIPITAL_3 if c in ch_names],
        epochs_raw=build_epochs(eeg, target_freqs, ch_names),
    )


def describe(d: SimpleNamespace, verbose: bool = True) -> str:
    ep = d.epochs_raw
    n_ch, n_samp, n_blocks, n_targets = d.shape
    raw_uV = ep.get_data(copy=False) * 1e6
    lines = [
        "=" * 68,
        f"S{d.n}: ESTRUTURA DETALHADA DO TENSOR data.EEG E METADADOS",
        "=" * 68,
        f"shape bruto ......... {d.shape}  = (canais, amostras, blocos, alvos)",
        f"canais .............. {n_ch}  (frontais EOG: {[d.ch_names[i] for i in d.frontal_idx]})",
        f"amostras/epoch ...... {n_samp}  -> {n_samp / FS:.2f} s a {FS} Hz ({PRE_S:.1f} s pré + {d.stim_s:.1f} s estímulo + {POST_S:.1f} s pós)",
        f"blocos x alvos ...... {n_blocks} blocos x {n_targets} alvos = {len(ep)} trials",
        f"frequências-alvo .... {d.target_freqs.min():.1f} a {d.target_freqs.max():.1f} Hz (ordem nativa: {d.target_freqs[0]:.1f} ... {d.target_freqs[-1]:.1f} Hz)",
        f"faixa amplitude ..... [{raw_uV.min():.2f}, {raw_uV.max():.2f}] µV | NaN={int(np.isnan(raw_uV).sum())} | Inf={int(np.isinf(raw_uV).sum())}",
        f"9 canais occipitais . {[d.ch_names[i] for i in d.occ_idx]} (índices {d.occ_idx})",
        f"5 / 3 occipitais .... 5ch={[d.ch_names[i] for i in d.occ5_idx]} | 3ch={[d.ch_names[i] for i in d.occ3_idx]}",
        f"idade / gênero ...... {_scalar(d.suppl.get('age')):.1f} anos / {d.suppl.get('gender', 'N/D')}",
        f"suppl_info oficial .. Narrow SNR={_scalar(d.suppl.get('narrow_snr')):.2f} dB | Wide SNR={_scalar(d.suppl.get('wide_snr')):.2f} dB | BCI Quotient={_scalar(d.suppl.get('bci_quotient')):.1f}",
    ]
    txt = "\n".join(lines)
    if verbose:
        print(txt)
    return txt


def plot_stage1_overview(summary_df: pd.DataFrame, sample_d: SimpleNamespace, show: Optional[bool] = None) -> Path:
    _ensure_dirs()
    if show is None:
        show = SHOW_FIGS
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))

    names = [f"S{int(n)}" for n in summary_df["subject"]]
    bci_vals = summary_df["file_bci_quotient"].to_numpy(dtype=float)
    snr_vals = summary_df["file_snr_wide"].to_numpy(dtype=float)

    axes[0].bar(names, bci_vals, color="tab:blue", alpha=0.85)
    axes[0].axhline(100.0, color="tab:red", ls="--", lw=1.0, label="Média Populacional (100)")
    for i, (bq, sw) in enumerate(zip(bci_vals, snr_vals)):
        axes[0].text(i, bq + 1.5, f"{sw:.1f}dB", ha="center", fontsize=7.5)
    axes[0].set_ylabel("BCI Quotient (rótulo = Wide SNR)")
    axes[0].set_title("Qualidade Fisiológica por Voluntário (suppl_info oficial)")
    axes[0].legend(fontsize=8)

    oz_idx = sample_d.ch_names.index("OZ")
    fpz_idx = sample_d.ch_names.index("FPZ")
    times = sample_d.epochs_raw.times
    sig_oz = sample_d.epochs_raw.get_data(copy=False)[SAMPLE_TRIAL, oz_idx] * 1e6
    sig_fpz = sample_d.epochs_raw.get_data(copy=False)[SAMPLE_TRIAL, fpz_idx] * 1e6
    f0 = float(sample_d.epochs_raw.metadata["freq"].iloc[SAMPLE_TRIAL])

    axes[1].plot(times, sig_fpz, color="tab:red", alpha=0.45, lw=0.8, label="FPZ Bruto (Referência Ocular Frontal)")
    axes[1].plot(times, sig_oz, color="0.15", lw=0.95, label="OZ Bruto (Occipital)")
    axes[1].axvspan(-PRE_S, 0.0, color="tab:red", alpha=0.08)
    axes[1].axvspan(0.0, LATENCY_S, color="tab:purple", alpha=0.15, label="Latência visual (128ms)")
    axes[1].axvspan(LATENCY_S, sample_d.stim_s + LATENCY_S, color="tab:green", alpha=0.10, label="Janela SSVEP (2.0s)")
    axes[1].axvline(0.0, color="tab:red", ls="--", lw=0.9)
    axes[1].set_xlabel("Tempo (s) — 0 = início do estímulo")
    axes[1].set_ylabel("Amplitude (µV)")
    axes[1].set_title(f"S{sample_d.n}, Trial {SAMPLE_TRIAL} (Alvo {f0:.1f} Hz) — OZ vs. FPZ")
    axes[1].legend(loc="upper right", fontsize=7.5)

    out_path = FIG_DIR / f"S{sample_d.n}_1a_visao_geral_sujeitos.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# %% [2] ETAPA 2 - MNE FRONTAL SSP + CAR SEGURO + CHEBYSHEV FILTER BANK --------

def occ_grid(d: SimpleNamespace, title: str, sharex: bool = True, sharey: bool = False):
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 7.5), sharex=sharex, sharey=sharey, squeeze=False)
    axes_flat = axes.ravel()
    for ax, ci in zip(axes_flat, d.occ_idx):
        ax.set_title(d.ch_names[ci], fontsize=9, fontweight="bold")
    for ax in axes_flat[len(d.occ_idx):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11.0)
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
    """ETAPA 2 (Victor + Thiago):
    1. Sinal ANTES da limpeza espacial/sub-bandas (`X_simple_stim`: apenas Butterworth 6-80 Hz sem SSP/CAR);
    2. Limpeza MNE de Thiago: Projeção Ocular Frontal SSP (`FP1/FPZ/FP2/AF3/AF4`) + supressão suave de surtos
       `> 200 µV` + `CAR` seguro nos 64 canais (nunca recalculado isoladamente em 3 canais!);
    3. Banco de Filtros Chebyshev Tipo I de Victor (`8-64`, `16-64`, `24-64 Hz`, `40 dB`) antes do corte
       de latência visual (`32` amostras = `128 ms`).
    """
    tmin_c = LATENCY_S
    tmax_c = tmin_c + (d.n_stim - 1) / FS
    epochs_raw = d.epochs_raw
    X_raw_full = epochs_raw.get_data(copy=False) * 1e6

    # (a) Dados nativos (0 a stim_s sem latência) para auditoria matemática exata da SNR do .mat
    epochs_nat = epochs_raw.copy().crop(tmin=0.0, tmax=(d.n_stim - 1) / FS)

    # (b) Baseline "ANTES da limpeza" (como no tutorial bruto: sem corte de latência, sem SSP/CAR e filtro largo 3-90 Hz)
    s0_raw = int(round(PRE_S * FS))
    s1_raw = s0_raw + d.n_stim
    X_simple_full = butter_bandpass(X_raw_full, 3.0, 90.0, fs=FS, order=3)
    X_simple_stim = X_simple_full[:, :, s0_raw:s1_raw]  # (160, 64, 500)

    # (c) Limpeza MNE completa (Parte do Thiago): SSP Ocular Frontal (FP1/FPZ/FP2) + Surtos + CAR Seguro
    s0 = int(round((PRE_S + LATENCY_S) * FS))
    s1 = s0 + d.n_stim
    epochs_clean_car, X_ssp_removed_uV, ssp_diag = apply_frontal_eog_ssp_mne(
        epochs_raw,
        apply_car=APPLY_CAR,
        ptp_limit_uv=ARTIFACT_PTP_UV,
        n_eog_proj=1,
    )

    epochs_filt = epochs_clean_car.copy()
    epochs_filt.filter(
        l_freq=BP_LOW, h_freq=BP_HIGH, method="iir", phase="zero",
        iir_params=dict(order=BP_ORDER, ftype="butter"), verbose=False,
    )
    epochs_stim = epochs_filt.copy().crop(tmin=tmin_c, tmax=tmax_c)

    # (d) Banco de Filtros Chebyshev Tipo I (Parte do Victor: 8-64, 16-64, 24-64 Hz) sobre o epoch limpo
    X_clean_full_uV = epochs_clean_car.get_data(copy=False) * 1e6
    fb_full_uV = chebyshev_subband_filter(X_clean_full_uV, subbands=CHEB_SUBBANDS, fs=FS)
    X_fb_stim = fb_full_uV[:, :, :, s0:s1]  # (160, 3, 64, 500)

    X_stim = epochs_stim.get_data(copy=False) * 1e6
    assert X_stim.shape[-1] == d.n_stim

    # Auditoria pico-a-pico e canais ruins (car_clean do Thiago: detecta CZ morto, M1/M2 soltos e trials c/ artefato)
    ptp_before = np.ptp(X_raw_full[:, d.occ_idx, s0:s1], axis=-1).max(axis=1)
    ptp_after = np.ptp(X_fb_stim[:, 0, d.occ_idx, :], axis=-1).max(axis=1)
    d.bad_mask = np.asarray(ssp_diag["bad_mask"], dtype=bool)
    d.bad_channels = list(ssp_diag["bad_channels"])
    d.occ_ok = [c for c in d.occ_idx if not d.bad_mask[c]]
    if len(d.occ_ok) < 3:
        d.occ_ok = list(d.occ_idx)
    Xo_after = X_fb_stim[:, 0, d.occ_ok, :]
    d.artifact_flag = (robust_z(np.log(Xo_after.std(axis=-1).max(axis=1) + 1e-12)) > 3.5) | (np.abs(Xo_after).max(axis=(1, 2)) > 100.0)
    d.n_bad_before = int((ptp_before > ARTIFACT_PTP_UV).sum())
    d.n_bad = int(d.artifact_flag.sum())

    d.epochs_raw, d.epochs_nat, d.epochs_filt, d.epochs_stim = epochs_raw, epochs_nat, epochs_filt, epochs_stim
    d.epochs_clean_car = epochs_clean_car
    d.ssp_diag = ssp_diag
    d.X_raw_full = X_raw_full
    d.X_ssp_removed = X_ssp_removed_uV
    d.X_car_full = X_clean_full_uV
    d.X_simple_stim = X_simple_stim
    d.X_stim = X_stim
    d.X_fb_stim = X_fb_stim
    d.X_nat = epochs_nat.get_data(copy=False) * 1e6
    d.ptp_before = ptp_before
    d.ptp = ptp_after
    d.meta = epochs_stim.metadata
    d.labels = d.meta["target"].to_numpy()
    d.y_sorted = d.raw_to_sorted[d.labels]
    d.blocks = d.meta["block"].to_numpy()
    d.tmin_c, d.tmax_c = tmin_c, tmax_c
    return d


def plot_preprocessing(d: SimpleNamespace, trial: int = SAMPLE_TRIAL, show: Optional[bool] = None) -> List[Path]:
    """Gera 2a (tempo 3x3), 2b (espectro 3x3) e 2c (SSP frontal + janelas ruído vs estímulo SSVEP)."""
    pos = sample_position(d, trial)
    f0 = float(d.meta["freq"].iloc[pos])
    times = d.epochs_raw.times
    before = d.X_raw_full[pos]
    after_cheb = chebyshev_subband_filter(d.X_car_full[pos : pos + 1], subbands=[(8.0, 64.0)], fs=FS)[0, 0]
    what = f"S{d.n}, trial {trial}, alvo {f0:.1f} Hz"
    saved: List[Path] = []

    # 2a - Domínio do tempo (grade 3x3 por canal occipital)
    fig, axes = occ_grid(d, f"{what} — ANTES (cinza: bruto) x DEPOIS (azul: SSP Frontal + CAR + Chebyshev 8-64 Hz)")
    for ax, ci in zip(axes, d.occ_idx):
        ax.plot(times, before[ci], color="0.68", lw=0.8, label="Antes (bruto)")
        ax.plot(times, after_cheb[ci], color="tab:blue", lw=0.85, label="Depois (SSP+CAR+Cheb)")
        ax.axvspan(d.tmin_c, d.tmax_c, color="orange", alpha=0.10)
        ax.axvline(0.0, color="tab:red", ls="--", lw=0.8)
        ax.set_xlabel("t (s) — 0 = onset", fontsize=8)
        ax.set_ylabel("µV", fontsize=8)
    axes[0].legend(fontsize=7)
    saved.append(_finish_fig(fig, f"S{d.n}_2a_antes_depois_tempo", show=show))

    # 2b - Domínio da frequência (grade 3x3 PSD de Welch antes x depois)
    n_per_seg = min(2 * FS, before.shape[-1])
    kw = dict(sfreq=FS, fmin=0.5, fmax=110.0, n_fft=4 * FS, n_per_seg=n_per_seg, n_overlap=n_per_seg // 2, window="hann", verbose=False)
    psd_b, freqs = psd_array_welch(before[None], **kw)
    psd_a, _ = psd_array_welch(after_cheb[None], **kw)
    fig, axes = occ_grid(d, f"{what} — Espectro ANTES vs. DEPOIS (Suprime EOG Frontal <8 Hz e EMG >64 Hz)")
    for ax, ci in zip(axes, d.occ_idx):
        ax.semilogy(freqs, np.maximum(psd_b[0, ci], 1e-6), color="0.65", lw=1.0, label="Antes")
        ax.semilogy(freqs, np.maximum(psd_a[0, ci], 1e-6), color="tab:blue", lw=1.0, label="Depois (SSP+Cheb 8-64 Hz)")
        ax.axvspan(8.0, 64.0, color="tab:green", alpha=0.07)
        for h in range(1, CCA_NH + 1):
            if h * f0 <= 105:
                ax.axvline(h * f0, color="tab:orange", ls=":", lw=0.9)
        ax.set_xlabel("Hz", fontsize=8)
        ax.set_ylabel("µV²/Hz", fontsize=8)
    axes[0].legend(fontsize=7)
    saved.append(_finish_fig(fig, f"S{d.n}_2b_antes_depois_espectro", show=show))

    # 2c - Comparação das janelas sem estímulo (pré e pós) vs janela com estímulo SSVEP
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
            ("Estímulo Limpo (0.13 a 2.13s) [SSVEP]", stim_seg, "tab:blue"),
            ("Pós-estímulo (2.13 a 2.50s) [Descanso]", post_seg, "0.45"),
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
    fig.suptitle(f"S{d.n} — Comprovação Espectral Pós-SSP+Chebyshev: Ruído Basal vs. SSVEP (Alvo {f_real:.1f} Hz)", fontsize=10.5)
    saved.append(_finish_fig(fig, f"S{d.n}_2c_janelas_ruido_vs_ssvep", show=show))

    # 2d - Único Evento ('hit') em 8 Canais Isolados (estilo 02_preprocessing.ipynb do professor + BETADATASET.ipynb do Thiago)
    ev_chs = [c for c in EVENT_CHANNELS if c in d.ch_names]
    s0_ev = int(round((PRE_S + LATENCY_S) * FS))
    t_ev = np.arange(EVENT_SAMPLES) / FS
    fig, axes_ev = plt.subplots(4, 2, figsize=(12.0, 8.8), sharex=True)
    for idx_c, (ax, c_nm) in enumerate(zip(axes_ev.ravel(), ev_chs)):
        ci = d.ch_names.index(c_nm)
        ax.plot(t_ev, before[ci, s0_ev : s0_ev + EVENT_SAMPLES], color="0.62", ls="--", lw=1.0, label="Antes (bruto)")
        ax.plot(t_ev, after_cheb[ci, s0_ev : s0_ev + EVENT_SAMPLES], color="tab:red", lw=1.35, label="Depois (SSP+car_clean+Cheb)")
        bad_tag = " [canal_ruim/ref]" if d.bad_mask[ci] else ""
        ax.set_title(f"Canal: {c_nm}{bad_tag}", fontsize=9.5)
        ax.grid(True, ls="--", alpha=0.45)
        if idx_c % 2 == 0:
            ax.set_ylabel("Amplitude (µV)")
        if idx_c >= 6:
            ax.set_xlabel("Tempo na janela SSVEP (s)")
    axes_ev.ravel()[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Único Evento — 8 Canais Isolados (Antes vs. Depois) — S{d.n}, Trial {trial}, Alvo {f0:.1f} Hz", fontsize=11.5)
    saved.append(_finish_fig(fig, f"S{d.n}_2d_evento_8canais_antes_depois", show=show))
    return saved


# %% [3] ETAPA 3 - CCA vs FBCCA (9, 5, 3 CANAIS), ITR, SNR E HITS x MISSES -----

def build_cca_refs(
    freqs: Sequence[float],
    n: int,
    nh: int = CCA_NH,
    min_harm: int = 1,
    f_max: float = 90.0,
) -> np.ndarray:
    """Retorna tensor 3D `(n_freqs, n_samples, 2*nh)` de bases ortonormais QR (padded c/ zeros)."""
    t = np.arange(n) / FS
    max_cols = 2 * nh
    bases = np.zeros((len(freqs), n, max_cols), dtype=np.float64)
    for idx_f, f in enumerate(freqs):
        hs = [h for h in range(min_harm, nh + 1) if h * f <= f_max]
        if not hs:
            hs = [min_harm]
        Y = np.column_stack([fn(2 * np.pi * h * f * t) for h in hs for fn in (np.sin, np.cos)])
        Y -= Y.mean(0)
        Q = np.linalg.qr(Y, mode="reduced")[0]
        bases[idx_f, :, : Q.shape[1]] = Q
    return bases


def cca_rho_batch(X_nct: np.ndarray, bases_3d: np.ndarray) -> np.ndarray:
    """Calcula a maior correlação canônica em lote para todos os trials `(N, C, T)` -> `(N, n_freqs)`."""
    X_ntc = np.transpose(X_nct, (0, 2, 1))
    X_ntc = X_ntc - X_ntc.mean(axis=1, keepdims=True)
    Qx = np.array([np.linalg.qr(X_ntc[i], mode="reduced")[0] for i in range(X_ntc.shape[0])])  # (N, T, r)
    # Produto interno em lote (N, T, r) x (K, T, 2*nh) -> (N, K, r, 2*nh)
    M = np.einsum("ntr,ktm->nkrm", Qx, bases_3d, optimize=True)
    return np.linalg.svd(M, compute_uv=False)[..., 0]


def cca_rho(X_tc: np.ndarray, bases_3d: np.ndarray) -> np.ndarray:
    return cca_rho_batch(X_tc.T[None], bases_3d)[0]


def fbcca_rho_batch(X_nsb_ct: np.ndarray, bases_per_sb: Sequence[np.ndarray]) -> np.ndarray:
    """FBCCA vetorizado em lote para `(N, n_sb, C, T)` -> `(N, n_freqs)`."""
    n_sb = X_nsb_ct.shape[1]
    weights = [math.pow(m, -1.25) + 0.25 for m in range(1, n_sb + 1)]
    combined = np.zeros((X_nsb_ct.shape[0], bases_per_sb[0].shape[0]), dtype=np.float64)
    for m_idx in range(n_sb):
        r = cca_rho_batch(X_nsb_ct[:, m_idx, :, :], bases_per_sb[m_idx])
        combined += weights[m_idx] * (r ** 2)
    return combined


def itr_bpm(M: int, P: float, T: float) -> float:
    if P <= 1.0 / M or P <= 0.0:
        return 0.0
    if P >= 1.0:
        return float(60.0 * np.log2(M) / T)
    return float(60.0 * (np.log2(M) + P * np.log2(P) + (1.0 - P) * np.log2((1.0 - P) / (M - 1))) / T)


def fine_psd(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n_fft = int(round(FS / SNR_DF))
    return psd_array_welch(
        X, sfreq=FS, fmin=0.0, fmax=FS / 2, n_fft=n_fft,
        n_per_seg=X.shape[-1], n_overlap=0, window="boxcar", verbose=False,
    )


def snr_db(psd: np.ndarray, f0: float, nh: int = 5) -> Tuple[np.ndarray, np.ndarray]:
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
    """ETAPA 3: Compara CCA Antes (sem limpeza espacial/sub-bandas) vs FBCCA Depois (SSP+CAR+Chebyshev)
    ao longo das janelas (0.2..2.0s) E especificamente em `9`, `5` e `3` canais!
    """
    X_before_9 = d.X_simple_stim[:, d.occ_idx]
    X_fb_9 = d.X_fb_stim[:, :, d.occ_idx, :]
    n_tr, M = len(d.labels), len(d.target_freqs)

    acc, itr = {}, {}
    fb_acc, fb_itr = {}, {}
    main_cca, main_fb = None, None

    for w in (w for w in CCA_WINDOWS if int(round(w * FS)) <= d.n_stim):
        nw = int(round(w * FS))
        bases_raw = build_cca_refs(d.target_freqs, nw, CCA_NH, min_harm=1, f_max=90.0)
        bases_sb = [
            build_cca_refs(d.target_freqs, nw, CCA_NH, min_harm=1, f_max=66.0),
            build_cca_refs(d.target_freqs, nw, CCA_NH, min_harm=2, f_max=66.0),
            build_cca_refs(d.target_freqs, nw, CCA_NH, min_harm=3, f_max=66.0),
        ]

        rho_w = cca_rho_batch(X_before_9[:, :, :nw], bases_raw)
        hit_w = rho_w.argmax(axis=1) == d.labels
        acc[w] = float(hit_w.mean())
        itr[w] = itr_bpm(M, acc[w], w + GAZE_SHIFT_S)

        fb_rho_w = fbcca_rho_batch(X_fb_9[:, :, :, :nw], bases_sb)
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

    # Comparativo Antes (CCA simples) x Depois (FBCCA limpo) em 9, 5 e 3 canais (janela 1.0s e 2.0s)
    nw1 = int(round(1.0 * FS))
    bases_1s_raw = build_cca_refs(d.target_freqs, nw1, CCA_NH, min_harm=1, f_max=90.0)
    bases_1s_sb = [
        build_cca_refs(d.target_freqs, nw1, CCA_NH, min_harm=1, f_max=66.0),
        build_cca_refs(d.target_freqs, nw1, CCA_NH, min_harm=2, f_max=66.0),
        build_cca_refs(d.target_freqs, nw1, CCA_NH, min_harm=3, f_max=66.0),
    ]
    bases_2s_raw = build_cca_refs(d.target_freqs, d.n_stim, CCA_NH, min_harm=1, f_max=90.0)
    bases_2s_sb = [
        build_cca_refs(d.target_freqs, d.n_stim, CCA_NH, min_harm=1, f_max=66.0),
        build_cca_refs(d.target_freqs, d.n_stim, CCA_NH, min_harm=2, f_max=66.0),
        build_cca_refs(d.target_freqs, d.n_stim, CCA_NH, min_harm=3, f_max=66.0),
    ]
    d.chan_cca_1s, d.chan_fbcca_1s = {}, {}
    d.chan_cca_2s, d.chan_fbcca_2s = {}, {}
    for ch_key, ch_idx in (("9ch", d.occ_idx), ("5ch", d.occ5_idx), ("3ch", d.occ3_idx)):
        X_s_ch = d.X_simple_stim[:, ch_idx, :]
        X_fb_ch = d.X_fb_stim[:, :, ch_idx, :]
        d.chan_cca_1s[ch_key] = float(np.mean(cca_rho_batch(X_s_ch[:, :, :nw1], bases_1s_raw).argmax(1) == d.labels))
        d.chan_fbcca_1s[ch_key] = float(np.mean(fbcca_rho_batch(X_fb_ch[:, :, :, :nw1], bases_1s_sb).argmax(1) == d.labels))
        d.chan_cca_2s[ch_key] = float(np.mean(cca_rho_batch(X_s_ch, bases_2s_raw).argmax(1) == d.labels))
        d.chan_fbcca_2s[ch_key] = float(np.mean(fbcca_rho_batch(X_fb_ch, bases_2s_sb).argmax(1) == d.labels))

    d.acc, d.itr = acc, itr
    d.fb_acc, d.fb_itr = fb_acc, fb_itr
    d.best_w = max(itr, key=itr.get)
    d.fb_best_w = max(fb_itr, key=fb_itr.get)

    # SNR nativa (validação contra suppl_info) + SNR pós-limpeza (SSP + CAR + Chebyshev SB1)
    f0 = d.target_freqs[d.labels]
    d.psd_fine, d.f_fine = fine_psd(d.X_nat)
    d.snr_n, d.snr_w = snr_from_psd(d.psd_fine, f0)
    psd_clean, _ = fine_psd(d.X_fb_stim[:, 0, :, :])
    d.snr_n_clean, d.snr_w_clean = snr_from_psd(psd_clean, f0)

    psd_avg, _ = fine_psd(d.X_nat[:, d.occ_idx].mean(1, keepdims=True))
    d.snr_n_avg, d.snr_w_avg = snr_from_psd(psd_avg, f0)
    d.wide_occ = float(np.nanmean(d.snr_w[:, d.occ_idx]))
    d.wide_occ_clean = float(np.nanmean(d.snr_w_clean[:, d.occ_idx]))
    d.bci_q = float(15.0 * (d.wide_occ - BCI_MU) / BCI_SIGMA + 100.0)
    return d


def plot_visualizations(d: SimpleNamespace, trial: int = SAMPLE_TRIAL, show: Optional[bool] = None) -> List[Path]:
    """Gera 3a (espectro 3x3), 3b (scores 40 alvos), 3c (Hits x Misses Antes vs Depois) e 3d (9/5/3 canais)."""
    pos = sample_position(d, trial)
    k_true, k_pred = int(d.labels[pos]), int(d.pred[pos])
    f0 = float(d.target_freqs[k_true])
    what = f"S{d.n}, trial {trial}, alvo {f0:.1f} Hz"
    status = "HIT" if d.fb_hit[pos] else f"MISS (FBCCA={d.target_freqs[int(d.fb_pred[pos])]:.1f} Hz)"
    saved: List[Path] = []

    # 3a - Espectro de amplitude 3x3 por canal occipital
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
        ax.set_title(f"{d.ch_names[ci]} | Bruta {d.snr_w[pos, ci]:.1f} -> Limpa {d.snr_w_clean[pos, ci]:.1f} dB", fontsize=7.8)
    saved.append(_finish_fig(fig, f"S{d.n}_3a_espectro_trial", show=show))

    # 3b - Correlação nos 40 alvos: CCA simples (Antes) vs FBCCA Chebyshev+SSP (Depois)
    order = d.sorted_order
    fig, (ax_cca, ax_fb) = plt.subplots(2, 1, figsize=(11.5, 5.8), sharex=True)
    for ax, scores, pred_k, m_name in (
        (ax_cca, d.rho[pos], k_pred, "ANTES: CCA Simples (6-80 Hz sem SSP/Filter Bank)"),
        (ax_fb, d.fb_rho[pos], int(d.fb_pred[pos]), "DEPOIS: FBCCA (Frontal SSP + CAR + 3 Sub-bandas Chebyshev)"),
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

    # 3c - Boxplot 3x3 Hits vs Misses ANTES (CCA Bruto) x DEPOIS (FBCCA Limpo) — Parte do Thiago!
    hit_b, hit_a = d.hit, d.fb_hit
    fig, axes = occ_grid(d, f"S{d.n} — Wide SNR (dB) em Hits vs. Misses: ANTES (Bruto) x DEPOIS (SSP+Chebyshev)", sharex=False)
    for ax, ci in zip(axes, d.occ_idx):
        groups = [
            d.snr_w[hit_b, ci],
            d.snr_w[~hit_b, ci] if (~hit_b).any() else np.array([np.nan]),
            d.snr_w_clean[hit_a, ci],
            d.snr_w_clean[~hit_a, ci] if (~hit_a).any() else np.array([np.nan]),
        ]
        names = ["Hit\nAntes", "Miss\nAntes", "Hit\nDepois", "Miss\nDepois"]
        cols = ["#68d391", "#fc8181", "#2f855a", "#c53030"]
        bp = ax.boxplot(groups, patch_artist=True, widths=0.55)
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
        ax.set_xticklabels(names, fontsize=7)
        ax.set_ylabel("Wide SNR (dB)", fontsize=7.5)
    saved.append(_finish_fig(fig, f"S{d.n}_3c_snr_hits_misses", show=show))

    # 3d - Hits/Misses Antes x Depois + Comparativo 9, 5 e 3 canais no sujeito
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.4))
    presets_lbl = ["9 Canais\n(Padrão)", "5 Canais\n(Reduzido)", "3 Canais\n(O1,OZ,O2)"]
    keys_c = ["9ch", "5ch", "3ch"]
    x_c = np.arange(len(keys_c))
    w_b = 0.34
    cca_v = [d.chan_cca_2s[k] * 100 for k in keys_c]
    fb_v = [d.chan_fbcca_2s[k] * 100 for k in keys_c]
    b1 = ax1.bar(x_c - w_b / 2, cca_v, w_b, color="0.6", label="Antes: CCA Simples (6-80 Hz)")
    b2 = ax1.bar(x_c + w_b / 2, fb_v, w_b, color="tab:blue", label="Depois: FBCCA (SSP+CAR+Chebyshev)")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    ax1.set_xticks(x_c)
    ax1.set_xticklabels(presets_lbl)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Acurácia em 2.0s (%)")
    ax1.set_title(f"S{d.n} — Antes x Depois em 9, 5 e 3 Canais (CAR Seguro)")
    ax1.legend(fontsize=8)

    ws = sorted(d.acc.keys())
    ax2.plot(ws, [d.acc[w] * 100 for w in ws], "o--", color="0.45", label="Antes: CCA Simples (9ch)")
    ax2.plot(ws, [d.fb_acc[w] * 100 for w in ws], "s-", color="tab:blue", lw=1.8, label="Depois: FBCCA Limpo (9ch)")
    ax2.set_xlabel("Duração da Janela (s)")
    ax2.set_ylabel("Acurácia (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title(f"S{d.n} — Evolução Temporal dos Hits (0.2s a 2.0s)")
    ax2.legend(fontsize=8)
    saved.append(_finish_fig(fig, f"S{d.n}_3d_hits_misses_resumo", show=show))

    # 3e - Gráfico do Thiago (BETADATASET.ipynb): SNR Ampla Pós-Limpeza Bruta vs. Controlada pela Frequência do Próprio Alvo
    snr_ctrl = d.snr_w_clean.copy()
    for k_lbl in np.unique(d.labels):
        m_k = d.labels == k_lbl
        snr_ctrl[m_k] -= snr_ctrl[m_k].mean(axis=0, keepdims=True)

    fig, (ax_raw_hm, ax_ctl_hm) = plt.subplots(1, 2, figsize=(14.5, 4.3))
    x_occ = np.arange(len(d.occ_idx))
    occ_lbls = [d.ch_names[c] for c in d.occ_idx]
    for ax, mat_s, ylab, stitle in (
        (ax_raw_hm, d.snr_w_clean, "Wide SNR Pós-Limpeza (dB)", "Pós-Limpeza (Bruto)"),
        (ax_ctl_hm, snr_ctrl, "Δ Wide SNR Relativa ao Próprio Alvo (dB)", "Controlado pela Frequência do Alvo (4 Blocos)"),
    ):
        for off, sel, col, nm in ((-0.18, hit_a, "tab:green", "Hit"), (0.18, ~hit_a, "tab:red", "Miss")):
            if sel.any():
                bp = ax.boxplot(
                    [mat_s[sel, c] for c in d.occ_idx],
                    positions=x_occ + off,
                    widths=0.30,
                    patch_artist=True,
                    showfliers=False,
                )
                for bx in bp["boxes"]:
                    bx.set_facecolor(col)
                    bx.set_alpha(0.55)
                ax.plot([], [], color=col, lw=6, alpha=0.55, label=f"{nm} (n={int(sel.sum())})")
        ax.axhline(0.0 if mat_s is snr_ctrl else np.nan, color="0.3", ls="--", lw=0.8)
        ax.set_xticks(x_occ)
        ax.set_xticklabels(occ_lbls)
        ax.set_ylabel(ylab)
        ax.set_title(stitle, fontsize=9.8)
        ax.legend(fontsize=8)
    fig.suptitle(f"S{d.n} — Hits x Misses por Canal Controlado pelo Efeito da Frequência (FBCCA {CCA_WINDOW_S:.1f}s)", fontsize=11)
    saved.append(_finish_fig(fig, f"S{d.n}_3e_hits_misses_controlado_alvo", show=show))
    return saved


# %% [4] ETAPA 4 - EXTRAÇÃO DE FEATURES ESPECTRAIS + RUÍDOS EXPLÍCITOS NO CSV --

def median_frequency(freqs: np.ndarray, spec: np.ndarray) -> np.ndarray:
    c = np.cumsum(spec, axis=-1)
    return freqs[(c >= c[..., -1:] / 2.0).argmax(axis=-1)]


def mean_frequency(freqs: np.ndarray, spec: np.ndarray) -> np.ndarray:
    return (spec * freqs).sum(-1) / np.maximum(spec.sum(-1), 1e-20)


def extract_features(d: SimpleNamespace, band: Tuple[float, float] = FEATURE_BAND) -> Dict[str, np.ndarray]:
    """ETAPA 4 (Victor + Thiago + 04-features.ipynb do Professor):
    Usa janela padronizada `FEATURE_WINDOW_S` (2.0s) e extrai:
    - 5 características no domínio do tempo de Phinyomark (`WAMP, VAR, RMS, WL, ZC`);
    - 4 características no domínio da frequência de Phinyomark (`FMD, FMN, MMDF, MMNF`);
    - 6 características explícitas dos ruídos removidos (`EOG <8Hz`, `Frontal SSP`, `EMG >64Hz`, `Basal`, `MEC`);
    - 3 SNRs harmônicas por sub-banda Chebyshev (`SNR_SB1..SB3_DB`).
    """
    n_win = min(d.X_stim.shape[-1], int(round(FEATURE_WINDOW_S * FS)))
    X = d.X_stim[..., :n_win]
    n = X.shape[-1]
    kw = dict(sfreq=FS, fmin=band[0], fmax=band[1], n_fft=max(4 * FS, n), window="hann", verbose=False)
    psd, f_w = psd_array_welch(X, n_per_seg=min(FS, n), n_overlap=min(FS, n) // 2, **kw)
    psd1, f_a = psd_array_welch(X, n_per_seg=n, n_overlap=0, **kw)
    amp = np.sqrt(np.maximum(psd1, 1e-20))

    time_feats = extract_time_domain_phinyomark(d.X_fb_stim[:, 0, :, :n_win], wamp_thresh_uv=5.0)
    f0_trials = d.target_freqs[d.labels]
    noise_dict = extract_explicit_noise_features(
        X_raw_full_uV=d.X_raw_full,
        X_ssp_removed_uV=d.X_ssp_removed,
        X_fb_stim_uV=d.X_fb_stim[..., :n_win],
        f0_per_trial=f0_trials,
        fs=FS,
        pre_s=PRE_S,
        post_s=POST_S,
        latency_samples=LATENCY_SAMPLES,
        nh=CCA_NH,
    )

    return {
        **time_feats,
        "FMD": median_frequency(f_w, psd),
        "FMN": mean_frequency(f_w, psd),
        "MMDF": median_frequency(f_a, amp),
        "MMNF": mean_frequency(f_a, amp),
        **noise_dict,
    }


def extract_ml_feature_vectors(
    d: SimpleNamespace,
    ch_indices: Sequence[int],
    use_denoised_filterbank: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constrói os vetores de características `(160, n_features)` para o comparativo Antes x Depois no SVM.

    - `use_denoised_filterbank=False` (ANTES): Filtro passa-faixa único simples (`X_simple_stim`) sem SSP frontal,
      sem CAR, sem Filter Bank Chebyshev e sem características de ruído.
    - `use_denoised_filterbank=True` (DEPOIS): Sinal limpo por `Frontal EOG SSP + CAR seguro + 3 Sub-bandas Chebyshev`
      extraindo `Narrow SNR + Wide SNR + Amplitude Harmônica` invariantes a jitter de fase por sub-banda nos 40 alvos
      + as **5 características explícitas dos ruídos removidos por canal** (`EOG <8Hz`, `Frontal SSP`, `EMG >64Hz`,
      `Basal` e `Ruído In-Band não-harmônico`).
    """
    eps = 1e-12
    sorted_freqs = d.target_freqs[d.sorted_order]
    y_sorted = d.y_sorted

    n_fft = 1250
    f_bins = np.fft.rfftfreq(n_fft, d=1.0 / FS)
    bins_1f = [int(round(f / 0.2)) for f in sorted_freqs]
    bins_2f = [int(round(2 * f / 0.2)) for f in sorted_freqs]
    bins_3f = [int(round(3 * f / 0.2)) for f in sorted_freqs]

    if not use_denoised_filterbank:
        X_simple = d.X_simple_stim[:, ch_indices, :]
        fft_s = np.fft.rfft(X_simple, n=n_fft, axis=-1) / X_simple.shape[-1]
        psd_s = np.abs(fft_s) ** 2 + eps
        amp_1f = np.sqrt(psd_s[:, :, bins_1f])
        tot_p = np.sum(psd_s[:, :, (f_bins >= 6.0) & (f_bins <= 80.0)], axis=-1, keepdims=True) + eps
        snr_simple = 10.0 * np.log10(psd_s[:, :, bins_1f] / tot_p)
        X_mat = np.concatenate([amp_1f.reshape(len(y_sorted), -1), snr_simple.reshape(len(y_sorted), -1)], axis=1)
        return X_mat.astype(np.float32), y_sorted, d.blocks

    # Regime DEPOIS (Frontal SSP + CAR seguro + 3 Sub-bandas Chebyshev + Features de Ruído):
    X_fb = d.X_fb_stim[:, :, ch_indices, :]  # (160, 3, C, 500)
    subband_feats = []
    for sb in range(X_fb.shape[1]):
        fft_sb = np.fft.rfft(X_fb[:, sb, :, :], n=n_fft, axis=-1) / X_fb.shape[-1]
        psd_sb = np.abs(fft_sb) ** 2 + eps
        f_min_sb = 8.0 * (sb + 1)
        tot_sb = np.sum(psd_sb[:, :, (f_bins >= f_min_sb) & (f_bins <= 64.0)], axis=-1, keepdims=True) + eps

        # Narrow-band SNR local em cada um dos 40 alvos na sub-banda
        narrow_sb = np.zeros((len(y_sorted), len(ch_indices), len(sorted_freqs)), dtype=np.float64)
        for k_idx, b0 in enumerate(bins_1f if sb == 0 else (bins_2f if sb == 1 else bins_3f)):
            neigh = [b0 + s * m for m in range(1, 5) for s in (-1, 1) if 1 <= b0 + s * m < psd_sb.shape[-1]]
            narrow_sb[:, :, k_idx] = 10.0 * np.log10(psd_sb[:, :, b0] / (np.mean(psd_sb[:, :, neigh], axis=-1) + eps))

        harm_psd = (
            (psd_sb[:, :, bins_1f] if sb == 0 else 0.25 * psd_sb[:, :, bins_1f])
            + 0.65 * psd_sb[:, :, bins_2f]
            + 0.40 * psd_sb[:, :, bins_3f]
        )
        wide_sb = 10.0 * np.log10(harm_psd / np.maximum(tot_sb - harm_psd, eps))
        amp_harm = np.sqrt(harm_psd)
        subband_feats.extend([
            narrow_sb.reshape(len(y_sorted), -1),
            wide_sb.reshape(len(y_sorted), -1),
            amp_harm.reshape(len(y_sorted), -1),
        ])

    # Anexa explicitamente as 5 energias dos ruídos retirados por canal
    s0 = int(round((PRE_S + LATENCY_S) * FS))
    s1 = s0 + d.n_stim
    raw_ch = d.X_raw_full[:, ch_indices, s0:s1]
    ssp_ch = d.X_ssp_removed[:, ch_indices, s0:s1]
    psd_raw = (np.abs(np.fft.rfft(raw_ch, n=n_fft, axis=-1)) / raw_ch.shape[-1]) ** 2 + eps

    eog_noise = 10.0 * np.log10(np.sum(psd_raw[:, :, (f_bins >= 0.5) & (f_bins < 8.0)], axis=-1) + eps)
    ssp_noise = 10.0 * np.log10(np.var(ssp_ch, axis=-1) + eps)
    emg_noise = 10.0 * np.log10(np.sum(psd_raw[:, :, (f_bins > 64.0) & (f_bins <= 100.0)], axis=-1) + eps)
    basal_noise = 10.0 * np.log10(
        0.5 * (
            np.var(d.X_raw_full[:, ch_indices, : int(PRE_S * FS)], axis=-1)
            + np.var(d.X_raw_full[:, ch_indices, -int(POST_S * FS) :], axis=-1)
        ) + eps
    )
    inband_nonharm = 10.0 * np.log10(
        np.maximum(
            np.sum(psd_raw[:, :, (f_bins >= 8.0) & (f_bins <= 64.0)], axis=-1)
            - np.max(psd_raw[:, :, bins_1f], axis=-1),
            eps,
        )
    )

    X_mat = np.concatenate(
        subband_feats + [eog_noise, ssp_noise, emg_noise, basal_noise, inband_nonharm],
        axis=1,
    )
    return X_mat.astype(np.float32), y_sorted, d.blocks


def plot_stage4_features(d: SimpleNamespace, feats: Dict[str, np.ndarray], show: Optional[bool] = None) -> Path:
    """Figura 4a: Decomposição das 4 famílias de ruído retiradas por canal + Diagonal SNR 40x40 pós-limpeza."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.0))

    occ_names = [d.ch_names[i] for i in d.occ_idx]
    eog_m = feats["NOISE_LOW_EOG_DB"][:, d.occ_idx].mean(axis=0)
    ssp_m = feats["NOISE_FRONTAL_SSP_DB"][:, d.occ_idx].mean(axis=0)
    inb_m = feats["NOISE_INBAND_MEC_DB"][:, d.occ_idx].mean(axis=0)
    emg_m = feats["NOISE_HIGH_EMG_DB"][:, d.occ_idx].mean(axis=0)

    x = np.arange(len(occ_names))
    w = 0.20
    ax1.bar(x - 1.5 * w, eog_m, w, label="EOG/Drift (<8 Hz)", color="tab:orange")
    ax1.bar(x - 0.5 * w, ssp_m, w, label="SSP Ocular Frontal (FP1/FPZ/FP2)", color="tab:cyan")
    ax1.bar(x + 0.5 * w, inb_m, w, label="MEC Residual In-Band (8-64 Hz)", color="tab:red")
    ax1.bar(x + 1.5 * w, emg_m, w, label="EMG Muscular (>64 Hz)", color="tab:purple")
    ax1.set_xticks(x)
    ax1.set_xticklabels(occ_names)
    ax1.set_ylabel("Potência Média do Ruído Retirado (dB)")
    ax1.set_title(f"S{d.n} — Ruídos Removidos e Transformados em Features")
    ax1.legend(fontsize=7.5)

    order = d.sorted_order
    sorted_freqs = d.target_freqs[order]
    n_fft = 1250
    f_bins = np.fft.rfftfreq(n_fft, d=1.0 / FS)
    t_bins = [int(round(f / 0.2)) for f in sorted_freqs]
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
    ax2.set_title(f"S{d.n} — Matriz 40x40 de SNR Pós-SSP + Chebyshev")
    plt.colorbar(im, ax=ax2, label="dB")

    return _finish_fig(fig, f"S{d.n}_4a_ruidos_e_diagonal_snr", show=show)


def save_subject(d: SimpleNamespace, feats: Dict[str, np.ndarray]) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Salva CSV completo do Thiago + Victor (`FMD, FMN, MMDF, MMNF` + ruídos + SNRs sub-banda) e resumo JSON."""
    _ensure_dirs()
    n, n_ch, n_tr = d.n, d.n_ch, len(d.labels)
    f0 = d.target_freqs[d.labels]
    df = pd.DataFrame({
        "subject": n,
        "trial": np.repeat(d.meta["trial"].to_numpy(), n_ch),
        "bloco": np.repeat(d.blocks, n_ch),
        "alvo_idx": np.repeat(d.labels, n_ch),
        "freq_alvo_hz": np.repeat(f0, n_ch),
        "hit_antes_cca": np.repeat(d.hit, n_ch),
        "hit_depois_fbcca": np.repeat(d.fb_hit, n_ch),
        "artefato": np.repeat(d.artifact_flag, n_ch),
        "canal": np.tile(d.ch_names, n_tr),
        "canal_ruim": np.tile(d.bad_mask, n_tr),
        "SNR_NARROW_ANTES_DB": d.snr_n.ravel(),
        "SNR_WIDE_ANTES_DB": d.snr_w.ravel(),
        "SNR_WIDE_DEPOIS_DB": d.snr_w_clean.ravel(),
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
        "snr_ampla_antes_occ": np.nanmean(d.snr_w[:, d.occ_idx], axis=1),
        "snr_ampla_depois_occ": np.nanmean(d.snr_w_clean[:, d.occ_idx], axis=1),
        "noise_eog_occ_db": np.nanmean(feats["NOISE_LOW_EOG_DB"][:, d.occ_idx], axis=1),
        "noise_frontal_ssp_occ_db": np.nanmean(feats["NOISE_FRONTAL_SSP_DB"][:, d.occ_idx], axis=1),
        "noise_emg_occ_db": np.nanmean(feats["NOISE_HIGH_EMG_DB"][:, d.occ_idx], axis=1),
        "noise_inband_mec_occ_db": np.nanmean(feats["NOISE_INBAND_MEC_DB"][:, d.occ_idx], axis=1),
        "ptp_antes_uv": d.ptp_before,
        "ptp_depois_uv": d.ptp,
    }).to_csv(OUT_DIR / f"S{n}_trials.csv", index=False, float_format="%.5g")

    summary = {
        "config_id": CONFIG_ID,
        "subject": n,
        "age": _scalar(d.suppl.get("age")),
        "gender": str(d.suppl.get("gender", "")),
        "stim_s": d.stim_s,
        "n_trials": n_tr,
        "n_artifact_before": d.n_bad_before,
        "n_artifact_trials": d.n_bad,
        "bad_channels": " ".join(d.bad_channels) if d.bad_channels else "nenhum",
        "ssp_clamped_trials": int(d.ssp_diag["n_clamped_trials"]),
        "ssp_eog_var_pct": float(d.ssp_diag["explained_eog_var_pct"]),
        "acc_cca_1s": float(d.hit.mean()),
        "itr_cca_1s_bpm": d.itr[CCA_WINDOW_S],
        "best_cca_itr_bpm": d.itr[d.best_w],
        "best_cca_window_s": d.best_w,
        "acc_fbcca_1s": float(d.fb_hit.mean()),
        "itr_fbcca_1s_bpm": d.fb_itr[CCA_WINDOW_S],
        "best_fbcca_itr_bpm": d.fb_itr[d.fb_best_w],
        "best_fbcca_window_s": d.fb_best_w,
        "cca_2s_9ch": d.chan_cca_2s["9ch"] * 100.0,
        "fbcca_2s_9ch": d.chan_fbcca_2s["9ch"] * 100.0,
        "cca_2s_5ch": d.chan_cca_2s["5ch"] * 100.0,
        "fbcca_2s_5ch": d.chan_fbcca_2s["5ch"] * 100.0,
        "cca_2s_3ch": d.chan_cca_2s["3ch"] * 100.0,
        "fbcca_2s_3ch": d.chan_fbcca_2s["3ch"] * 100.0,
        "snr_narrow_occ": float(np.nanmean(d.snr_n[:, d.occ_idx])),
        "snr_wide_occ": d.wide_occ,
        "snr_wide_occ_clean": d.wide_occ_clean,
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


# %% [5] ETAPAS 5 E 6 - ECDF, ROC AUC, SELEÇÃO E CLASSIFICAÇÃO (SVM / LOSO) ---

def plot_ecdf_and_roc_auc(
    sample_df: pd.DataFrame,
    sample_d: SimpleNamespace,
    show: Optional[bool] = None,
) -> Tuple[List[Path], pd.DataFrame]:
    """Implementa exatamente as duas novas análises do notebook `05-viz_selection.ipynb` do Prof. Rodrigo Hübner
    (commit ccee345):
    1. **ECDF** com transformação `signed_log1p` comparando `Hit` vs. `Miss` para as características extraídas;
    2. **Ranking quantitativo por `ROC AUC`** (`separability = max(auc, 1 - auc)`), ordenando todas as features
       de tempo, frequência, sub-bandas e ruído pela capacidade discriminativa real nos canais occipitais!
    """
    occ_names = [sample_d.ch_names[i] for i in sample_d.occ_idx]
    sub_occ = sample_df[sample_df["canal"].isin(occ_names)].copy()
    trial_agg = sub_occ.groupby("trial").agg({
        "hit_depois_fbcca": "first",
        "WAMP": "mean",
        "VAR": "mean",
        "RMS": "mean",
        "WL": "mean",
        "ZC": "mean",
        "FMD": "mean",
        "FMN": "mean",
        "MMDF": "mean",
        "MMNF": "mean",
        "SNR_SB1_DB": "mean",
        "SNR_SB2_DB": "mean",
        "SNR_SB3_DB": "mean",
        "SSVEP_MEC_RATIO_DB": "mean",
        "NOISE_INBAND_MEC_DB": "mean",
        "NOISE_LOW_EOG_DB": "mean",
        "NOISE_FRONTAL_SSP_DB": "mean",
        "NOISE_HIGH_EMG_DB": "mean",
        "NOISE_BASAL_DB": "mean",
    })

    feat_list = [
        "SSVEP_MEC_RATIO_DB", "SNR_SB1_DB", "SNR_SB2_DB", "SNR_SB3_DB",
        "NOISE_INBAND_MEC_DB", "NOISE_LOW_EOG_DB", "NOISE_FRONTAL_SSP_DB", "NOISE_HIGH_EMG_DB",
        "FMD", "FMN", "MMDF", "MMNF",
        "VAR", "RMS", "WL", "WAMP",
    ]
    hit_mask = trial_agg["hit_depois_fbcca"].to_numpy(dtype=bool)

    def _ecdf(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        v = np.sort(vals[np.isfinite(vals)])
        return v, np.arange(1, len(v) + 1) / max(len(v), 1)

    def _signed_log1p(vals: np.ndarray) -> np.ndarray:
        return np.sign(vals) * np.log1p(np.abs(vals))

    saved: List[Path] = []

    # Figura A4: Grade 4x4 ECDF (signed_log1p) Hit vs Miss (estilo exato de 05-viz_selection.ipynb)
    fig, axes = plt.subplots(4, 4, figsize=(15.5, 11.0))
    for ax, fname in zip(axes.ravel(), feat_list):
        v_hit = _signed_log1p(trial_agg.loc[hit_mask, fname].to_numpy(dtype=float))
        v_miss = _signed_log1p(trial_agg.loc[~hit_mask, fname].to_numpy(dtype=float))
        xh, yh = _ecdf(v_hit)
        xm, ym = _ecdf(v_miss)
        ax.step(xh, yh, where="post", color="tab:green", lw=1.4, label=f"Hit (n={int(hit_mask.sum())})")
        if len(xm):
            ax.step(xm, ym, where="post", color="tab:red", lw=1.4, label=f"Miss (n={int((~hit_mask).sum())})")
        ax.set_title(fname, fontsize=8.8, fontweight="bold")
        ax.set_xlabel("Valor (signed log1p)", fontsize=7.5)
        ax.set_ylabel("Proporção acumulada", fontsize=7.5)
        ax.set_ylim(0, 1.02)
    axes.ravel()[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle(f"S{sample_d.n} — Distribuição Acumulada Empírica (ECDF) das Características (Hit vs. Miss)", fontsize=12)
    saved.append(_finish_fig(fig, "A4_ecdf_features_hit_miss", show=show))

    # Figura A5: Ranking de Separabilidade ROC AUC (estilo exato de 05-viz_selection.ipynb)
    all_rank_feats = feat_list + ["ZC", "NOISE_BASAL_DB"]
    y_bin = hit_mask.astype(int)
    auc_rows = []
    for fname in all_rank_feats:
        vals = trial_agg[fname].to_numpy(dtype=float)
        ok = np.isfinite(vals)
        if len(np.unique(y_bin[ok])) == 2:
            auc_raw = float(roc_auc_score(y_bin[ok], vals[ok]))
            sep = max(auc_raw, 1.0 - auc_raw)
        else:
            sep = 0.5
        auc_rows.append({"Característica": fname, "ROC_AUC_Separabilidade": sep})

    auc_df = pd.DataFrame(auc_rows).sort_values("ROC_AUC_Separabilidade", ascending=False).reset_index(drop=True)
    auc_df["Rank"] = np.arange(1, len(auc_df) + 1)
    auc_df = auc_df[["Rank", "Característica", "ROC_AUC_Separabilidade"]]

    fig, ax = plt.subplots(figsize=(13.5, 5.0))
    cols_auc = ["tab:blue" if v >= 0.65 else ("tab:cyan" if v >= 0.55 else "0.65") for v in auc_df["ROC_AUC_Separabilidade"]]
    bars = ax.bar(np.arange(len(auc_df)), auc_df["ROC_AUC_Separabilidade"], color=cols_auc, alpha=0.9)
    ax.axhline(0.5, color="tab:red", ls="--", lw=1.1, label="Sem separabilidade (AUC = 0.50)")
    for b, v in zip(bars, auc_df["ROC_AUC_Separabilidade"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.5, rotation=0)
    ax.set_xticks(np.arange(len(auc_df)))
    ax.set_xticklabels(auc_df["Característica"], rotation=38, ha="right", fontsize=8.5)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("ROC AUC de Separabilidade")
    ax.set_title(f"S{sample_d.n} — Ranking Quantitativo das 18 Características por Separabilidade ROC AUC (Hit vs. Miss)")
    ax.legend(fontsize=8.5)
    saved.append(_finish_fig(fig, "A5_roc_auc_ranking", show=show))

    return saved, auc_df


def evaluate_selectors_and_svm(
    X_feat: np.ndarray,
    y: np.ndarray,
    blocks: np.ndarray,
    k_best: int = 240,
    percentile: int = 20,
    rfe_features: int = 180,
) -> Dict[str, float]:
    cv = LeaveOneGroupOut()
    n_tot = X_feat.shape[1]
    k_eff = min(k_best, n_tot)
    rfe_eff = min(rfe_features, n_tot)

    pipes: Dict[str, Pipeline] = {
        "SVM Puro (Sem Seleção)": Pipeline([("sc", StandardScaler()), ("svm", LinearSVC(C=0.05, dual=True, max_iter=3000))]),
        "VarianceThreshold + SVM": Pipeline([("vt", VarianceThreshold(1e-4)), ("sc", StandardScaler()), ("svm", LinearSVC(C=0.05, dual=True, max_iter=3000))]),
        f"SelectKBest (k={k_eff}) + SVM": Pipeline([("sc", StandardScaler()), ("kb", SelectKBest(f_classif, k=k_eff)), ("svm", LinearSVC(C=0.05, dual=True, max_iter=3000))]),
        f"SelectPercentile ({percentile}%) + SVM": Pipeline([("sc", StandardScaler()), ("sp", SelectPercentile(f_classif, percentile=percentile)), ("svm", LinearSVC(C=0.05, dual=True, max_iter=3000))]),
        f"GenericUnivariateSelect (k={k_eff}) + SVM": Pipeline([("sc", StandardScaler()), ("gu", GenericUnivariateSelect(f_classif, mode="k_best", param=k_eff)), ("svm", LinearSVC(C=0.05, dual=True, max_iter=3000))]),
    }
    if n_tot > 400:
        pipes[f"RFE (n={rfe_eff}) + SVM"] = Pipeline([
            ("sc", StandardScaler()),
            ("pre", SelectKBest(f_classif, k=400)),
            ("rfe", RFE(LinearSVC(C=0.05, dual=True, max_iter=3000), n_features_to_select=min(rfe_eff, 400), step=0.25)),
            ("svm", LinearSVC(C=0.05, dual=True, max_iter=3000)),
        ])
    else:
        pipes[f"RFE (n={rfe_eff}) + SVM"] = Pipeline([
            ("sc", StandardScaler()),
            ("rfe", RFE(LinearSVC(C=0.05, dual=True, max_iter=3000), n_features_to_select=rfe_eff, step=0.25)),
            ("svm", LinearSVC(C=0.05, dual=True, max_iter=3000)),
        ])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            name: float(np.mean(cross_val_score(pipe, X_feat, y, groups=blocks, cv=cv, n_jobs=1)) * 100.0)
            for name, pipe in pipes.items()
        }


def evaluate_normalization_impact_svm(
    X_simple: np.ndarray,
    X_denoised: np.ndarray,
    y: np.ndarray,
    blocks: np.ndarray,
    k_best: int = 240,
) -> pd.DataFrame:
    """Roteiro de `06-classification.ipynb` do Prof. Rodrigo Hübner:
    Compara o classificador SVM primeiro SEM normalização e depois COM normalização (`StandardScaler`),
    e mostra o salto ao revisitar as etapas anteriores (Antes x Depois da limpeza de ruído).
    """
    cv = LeaveOneGroupOut()
    rows_norm = []
    for reg_lbl, X_in in (("Antes da Limpeza (Filtro Simples)", X_simple), ("Depois da Limpeza (SSP + car_clean + Chebyshev + Ruído)", X_denoised)):
        k_e = min(k_best, X_in.shape[1])
        p_raw = Pipeline([("kb", SelectKBest(f_classif, k=k_e)), ("svm", LinearSVC(C=0.05, dual=True, tol=1e-2, max_iter=2000))])
        p_std = Pipeline([("sc", StandardScaler()), ("kb", SelectKBest(f_classif, k=k_e)), ("svm", LinearSVC(C=0.05, dual=True, tol=1e-2, max_iter=2000))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            acc_raw = float(np.mean(cross_val_score(p_raw, X_in, y, groups=blocks, cv=cv, n_jobs=1)) * 100.0)
            acc_std = float(np.mean(cross_val_score(p_std, X_in, y, groups=blocks, cv=cv, n_jobs=1)) * 100.0)
        rows_norm.append({
            "Regime de Pré-processamento / Features": reg_lbl,
            "SVM Sem Normalização (%)": acc_raw,
            "SVM Com StandardScaler (%)": acc_std,
            "Ganho da Normalização (pts)": acc_std - acc_raw,
        })
    return pd.DataFrame(rows_norm)


def evaluate_fast_svm(X_feat: np.ndarray, y: np.ndarray, blocks: np.ndarray, k_best: int = 240) -> float:
    k_eff = min(k_best, X_feat.shape[1])
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("kb", SelectKBest(f_classif, k=k_eff)),
        ("svm", LinearSVC(C=0.05, dual=True, tol=1e-2, max_iter=1500)),
    ])
    return float(np.mean(cross_val_score(pipe, X_feat, y, groups=blocks, cv=LeaveOneGroupOut(), n_jobs=1)) * 100.0)


def run_all_subjects_and_loso(subjects: Optional[Sequence[int]] = SUBJECTS) -> Tuple[pd.DataFrame, SimpleNamespace, Dict[str, Any]]:
    """Executa Etapas 1 a 4 sobre os arquivos locais em `data/raw/` (sem download e com uso enxuto de RAM)
    + Comparativo Antes x Depois em 9, 5 e 3 canais para FBCCA, SVM e FB-DB-AFDNet LOSO.
    """
    _ensure_dirs()
    idx_map = ensure_data(subjects)
    available = sorted(idx_map.keys())
    print(
        f"[Modo 100% Local Offline] Usando os {len(available)} arquivos já presentes em {DATA_DIR}: "
        f"{[f'S{n}.mat' for n in available]}",
        flush=True,
    )

    rows: List[Dict[str, Any]] = []
    sample_ns: Optional[SimpleNamespace] = None

    # Guarda apenas os espectros complexos compactos (~1.5 MB por sujeito, em vez de 830 MB brutos!)
    raw_specs: Dict[str, Dict[int, np.ndarray]] = {"9ch": {}, "5ch": {}, "3ch": {}}
    fb_specs: Dict[str, Dict[int, np.ndarray]] = {"9ch": {}, "5ch": {}, "3ch": {}}
    y_by_sub: Dict[int, np.ndarray] = {}
    stim_s_ref = 2.0

    for n in available:
        ts_sub = time.time()
        sum_path = OUT_DIR / f"S{n}_summary.json"
        feat_path = OUT_DIR / f"S{n}_features.csv.gz"
        trial_path = OUT_DIR / f"S{n}_trials.csv"
        npz_cache_path = PROCESSED_DIR / f"S{n}_loso_spectra_v3.npz"

        cached_summ = None
        if sum_path.exists() and feat_path.exists() and trial_path.exists():
            try:
                cand = json.loads(sum_path.read_text(encoding="utf-8"))
                if cand.get("config_id") == CONFIG_ID and "svm_denoised_9ch" in cand:
                    cached_summ = cand
            except Exception:
                cached_summ = None

        # Se já temos o resumo completo + cache compacto .npz em disco (e não é o sujeito demonstrativo S1),
        # nem precisamos reler os 60 MB do .mat nem refiltrar!
        if n != SAMPLE_SUBJECT and cached_summ is not None and npz_cache_path.exists():
            z = np.load(npz_cache_path)
            y_by_sub[n] = z["y_sorted"]
            for ck in ("9ch", "5ch", "3ch"):
                raw_specs[ck][n] = z[f"raw_{ck}"]
                fb_specs[ck][n] = z[f"fb_{ck}"]
            stim_s_ref = float(cached_summ.get("stim_s", 2.0))
            rows.append(cached_summ)
            print(
                f"  -> S{n:02d} [cache local] ({time.time()-ts_sub:.2f}s) | "
                f"CCA->FBCCA 9ch: {cached_summ['cca_2s_9ch']:.1f}%->{cached_summ['fbcca_2s_9ch']:.1f}% | "
                f"SVM 9ch: {cached_summ['svm_simple_9ch']:.1f}%->{cached_summ['svm_denoised_9ch']:.1f}%",
                flush=True,
            )
            continue

        d = load_data(n, idx_map[n])
        preprocess(d)
        stim_s_ref = d.stim_s

        # Verifica se analyze/save_subject já foi salvo com o mesmo CONFIG_ID
        partial_summ = None
        if n != SAMPLE_SUBJECT and sum_path.exists() and feat_path.exists() and trial_path.exists():
            try:
                cand = json.loads(sum_path.read_text(encoding="utf-8"))
                if cand.get("config_id") == CONFIG_ID:
                    partial_summ = cand
            except Exception:
                partial_summ = None

        if n == SAMPLE_SUBJECT and cached_summ is not None:
            analyze(d)
            summ = cached_summ
        elif partial_summ is not None:
            summ = partial_summ
        else:
            analyze(d)
            feats = extract_features(d)
            summ, _ = save_subject(d, feats)

        if "svm_denoised_9ch" not in summ:
            for ch_key, ch_idx, k_s, k_d in (
                ("9ch", d.occ_idx, 180, 320),
                ("5ch", d.occ5_idx, 120, 220),
                ("3ch", d.occ3_idx, 90, 150),
            ):
                X_old, y_s, blk = extract_ml_feature_vectors(d, ch_idx, use_denoised_filterbank=False)
                X_new, _, _ = extract_ml_feature_vectors(d, ch_idx, use_denoised_filterbank=True)
                summ[f"svm_simple_{ch_key}"] = evaluate_fast_svm(X_old, y_s, blk, k_best=k_s)
                summ[f"svm_denoised_{ch_key}"] = evaluate_fast_svm(X_new, y_s, blk, k_best=k_d)

            X_new_64, y_s, blk = extract_ml_feature_vectors(d, list(range(d.n_ch)), use_denoised_filterbank=True)
            summ["svm_denoised_64ch"] = evaluate_fast_svm(X_new_64, y_s, blk, k_best=360)
            with open(sum_path, "w", encoding="utf-8") as f:
                json.dump(summ, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

        # Extrai e salva em cache local (.npz) apenas os espectros complexos compactos para o LOSO neural
        y_by_sub[n] = d.y_sorted.copy()
        npz_payload: Dict[str, np.ndarray] = {"y_sorted": d.y_sorted}
        for ck, attr_name in (("9ch", "occ_idx"), ("5ch", "occ5_idx"), ("3ch", "occ3_idx")):
            ch_i = getattr(d, attr_name)
            r_sp = precompute_complex_spectrum(d.X_simple_stim[:, ch_i, :][:, None, :, :])
            f_sp = precompute_complex_spectrum(d.X_fb_stim[:, :, ch_i, :])
            raw_specs[ck][n] = r_sp
            fb_specs[ck][n] = f_sp
            npz_payload[f"raw_{ck}"] = r_sp
            npz_payload[f"fb_{ck}"] = f_sp
        np.savez_compressed(npz_cache_path, **npz_payload)

        print(
            f"  -> S{n:02d} ({time.time()-ts_sub:.1f}s) | "
            f"CCA->FBCCA 9ch: {summ['cca_2s_9ch']:.1f}%->{summ['fbcca_2s_9ch']:.1f}% | "
            f"SVM 9ch: {summ['svm_simple_9ch']:.1f}%->{summ['svm_denoised_9ch']:.1f}%",
            flush=True,
        )
        rows.append(summ)

        if n == SAMPLE_SUBJECT:
            sample_ns = d
        else:
            del d
            gc.collect()

    assert sample_ns is not None, f"S{SAMPLE_SUBJECT}.mat não encontrado em {DATA_DIR}"

    # Parte Neural do Thiago (item 2): DB-AFDNet (Antes) vs FB-DB-AFDNet + DIAN (Depois) em LOSO 9, 5 e 3 canais!
    loso_results: Dict[str, Any] = {}
    loso_cache_file = OUT_DIR / "loso_db_afdnet_summary.json"
    if len(available) >= 3 and os.environ.get("BETA_SKIP_LOSO", "0") != "1":
        cached_loso = None
        if loso_cache_file.exists():
            try:
                raw_j = json.loads(loso_cache_file.read_text(encoding="utf-8"))
                if all(f"after_{ck}" in raw_j and f"before_{ck}" in raw_j for ck in ("9ch", "5ch", "3ch")):
                    cached_loso = raw_j
            except Exception:
                cached_loso = None

        if cached_loso is not None and os.environ.get("BETA_RETRAIN_LOSO", "0") != "1":
            print("\n[LOSO Neural] Reutilizando resultados salvos em loso_db_afdnet_summary.json (defina BETA_RETRAIN_LOSO=1 para retreinar).", flush=True)
            for k, v in cached_loso.items():
                if isinstance(v, dict) and "per_subject" in v:
                    v_copy = dict(v)
                    v_copy["channel_attention_weights"] = np.asarray(v["channel_attention_weights"], dtype=float)
                    v_copy["per_subject"] = {int(sk): sv for sk, sv in v["per_subject"].items()}
                    loso_results[k] = v_copy
            for ch_key in ("9ch", "5ch", "3ch"):
                for r_row in rows:
                    sid = int(r_row["subject"])
                    r_row[f"loso_before_{ch_key}"] = loso_results[f"before_{ch_key}"]["per_subject"][sid]["acc_pct"]
                    r_row[f"loso_after_{ch_key}"] = loso_results[f"after_{ch_key}"]["per_subject"][sid]["acc_pct"]
                    r_row[f"loso_itr_{ch_key}"] = loso_results[f"after_{ch_key}"]["per_subject"][sid]["itr_bpm"]
        else:
            print("\n[LOSO Neural] Treinando DB-AFDNet (Antes) vs FB-DB-AFDNet + DIAN (Depois) em 9, 5 e 3 canais...", flush=True)
            for ch_key in ("9ch", "5ch", "3ch"):
                t_l = time.time()
                res_before = run_loso_cross_subject(raw_specs[ch_key], y_by_sub, epochs=LOSO_EPOCHS, window_s=stim_s_ref)
                res_after = run_loso_cross_subject(fb_specs[ch_key], y_by_sub, epochs=LOSO_EPOCHS, window_s=stim_s_ref)
                loso_results[f"before_{ch_key}"] = res_before
                loso_results[f"after_{ch_key}"] = res_after

                for r_row in rows:
                    sid = int(r_row["subject"])
                    r_row[f"loso_before_{ch_key}"] = res_before["per_subject"][sid]["acc_pct"]
                    r_row[f"loso_after_{ch_key}"] = res_after["per_subject"][sid]["acc_pct"]
                    r_row[f"loso_itr_{ch_key}"] = res_after["per_subject"][sid]["itr_bpm"]

                print(
                    f"  -> LOSO {ch_key} concluído ({time.time()-t_l:.1f}s) | "
                    f"Antes (1-banda): {res_before['mean_acc_pct']:.2f}% -> "
                    f"Depois (FB-DB-AFDNet + DIAN): {res_after['mean_acc_pct']:.2f}% ({res_after['mean_itr_bpm']:.1f} bpm)",
                    flush=True,
                )

            with open(loso_cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        k: {
                            "mean_acc_pct": v["mean_acc_pct"],
                            "sem_acc_pct": v["sem_acc_pct"],
                            "mean_f1_pct": v["mean_f1_pct"],
                            "mean_itr_bpm": v["mean_itr_bpm"],
                            "channel_attention_weights": v["channel_attention_weights"].tolist(),
                            "per_subject": v["per_subject"],
                        }
                        for k, v in loso_results.items()
                    },
                    f,
                    indent=2,
                )

    df_summary = pd.DataFrame(rows).drop(columns=["config_id"], errors="ignore").sort_values("subject").reset_index(drop=True)
    if len(df_summary):
        done = df_summary["subject"].tolist()
        df_summary.to_csv(OUT_DIR / "summary_subjects.csv", index=False)
        pd.concat([pd.read_csv(OUT_DIR / f"S{n}_trials.csv") for n in done]).to_csv(OUT_DIR / "trials_all.csv", index=False)
        pd.concat([pd.read_csv(OUT_DIR / f"S{n}_features.csv.gz") for n in done]).to_csv(
            OUT_DIR / "features_all.csv.gz", index=False, float_format="%.5g"
        )
    return df_summary, sample_ns, loso_results


def population_report_text(s: pd.DataFrame) -> str:
    sem = lambda x: float(x.std(ddof=1) / np.sqrt(max(x.notna().sum(), 1)))
    lines = [
        "=" * 78,
        f"RELATÓRIO POPULACIONAL CONSOLIDADO ({len(s)} sujeitos — Média ± EPM)",
        "=" * 78,
        "[1] MÉTODOS SEM TREINAMENTO (CCA Simples vs. FBCCA c/ Frontal SSP + Chebyshev):",
        f"  1.0s (9ch) -> Antes: {s.acc_cca_1s.mean()*100:5.2f}% ± {sem(s.acc_cca_1s)*100:4.2f}% | Depois: {s.acc_fbcca_1s.mean()*100:5.2f}% ± {sem(s.acc_fbcca_1s)*100:4.2f}%",
        f"  2.0s (9ch) -> Antes: {s.cca_2s_9ch.mean():5.2f}% -> Depois: {s.fbcca_2s_9ch.mean():5.2f}% (+{s.fbcca_2s_9ch.mean()-s.cca_2s_9ch.mean():.2f} pts)",
        f"  2.0s (5ch) -> Antes: {s.cca_2s_5ch.mean():5.2f}% -> Depois: {s.fbcca_2s_5ch.mean():5.2f}% (+{s.fbcca_2s_5ch.mean()-s.cca_2s_5ch.mean():.2f} pts)",
        f"  2.0s (3ch) -> Antes: {s.cca_2s_3ch.mean():5.2f}% -> Depois: {s.fbcca_2s_3ch.mean():5.2f}% (+{s.fbcca_2s_3ch.mean()-s.cca_2s_3ch.mean():.2f} pts)",
        "",
        "[2] ML INTRA-SUJEITO (SVM + SelectKBest Antes vs. Depois c/ Features de Ruído):",
        f"  9 canais   -> Antes: {s.svm_simple_9ch.mean():5.2f}% ± {sem(s.svm_simple_9ch):4.2f}% -> Depois: {s.svm_denoised_9ch.mean():5.2f}% ± {sem(s.svm_denoised_9ch):4.2f}% (+{s.svm_denoised_9ch.mean()-s.svm_simple_9ch.mean():.2f} pts)",
        f"  5 canais   -> Antes: {s.svm_simple_5ch.mean():5.2f}% ± {sem(s.svm_simple_5ch):4.2f}% -> Depois: {s.svm_denoised_5ch.mean():5.2f}% ± {sem(s.svm_denoised_5ch):4.2f}% (+{s.svm_denoised_5ch.mean()-s.svm_simple_5ch.mean():.2f} pts)",
        f"  3 canais   -> Antes: {s.svm_simple_3ch.mean():5.2f}% ± {sem(s.svm_simple_3ch):4.2f}% -> Depois: {s.svm_denoised_3ch.mean():5.2f}% ± {sem(s.svm_denoised_3ch):4.2f}% (+{s.svm_denoised_3ch.mean()-s.svm_simple_3ch.mean():.2f} pts)",
    ]
    if "loso_after_9ch" in s.columns:
        lines.extend([
            "",
            "[3] DEEP LEARNING CROSS-SUBJECT LOSO (DB-AFDNet Antes vs. FB-DB-AFDNet + DIAN Depois):",
            f"  9 canais   -> Antes: {s.loso_before_9ch.mean():5.2f}% ± {sem(s.loso_before_9ch):4.2f}% -> Depois: {s.loso_after_9ch.mean():5.2f}% ± {sem(s.loso_after_9ch):4.2f}% (+{s.loso_after_9ch.mean()-s.loso_before_9ch.mean():.2f} pts | {s.loso_itr_9ch.mean():.1f} bpm)",
            f"  5 canais   -> Antes: {s.loso_before_5ch.mean():5.2f}% ± {sem(s.loso_before_5ch):4.2f}% -> Depois: {s.loso_after_5ch.mean():5.2f}% ± {sem(s.loso_after_5ch):4.2f}% (+{s.loso_after_5ch.mean()-s.loso_before_5ch.mean():.2f} pts | {s.loso_itr_5ch.mean():.1f} bpm)",
            f"  3 canais   -> Antes: {s.loso_before_3ch.mean():5.2f}% ± {sem(s.loso_before_3ch):4.2f}% -> Depois: {s.loso_after_3ch.mean():5.2f}% ± {sem(s.loso_after_3ch):4.2f}% (+{s.loso_after_3ch.mean()-s.loso_before_3ch.mean():.2f} pts | {s.loso_itr_3ch.mean():.1f} bpm)",
        ])
    lines.append("\nValidação da SNR calculada vs. valor oficial em suppl_info (MAE em dB):")
    for var in ("occ", "avgsig"):
        en = float((s[f"snr_narrow_{var}"] - s.file_snr_narrow).abs().mean())
        ew = float((s[f"snr_wide_{var}"] - s.file_snr_wide).abs().mean())
        lines.append(f"  variante {var:7s} -> erro estreita: {en:5.3f} dB | erro ampla: {ew:5.3f} dB")
    return "\n".join(lines)


def plot_population_figures(
    s: pd.DataFrame,
    sample_d: SimpleNamespace,
    loso_results: Optional[Dict[str, Any]] = None,
    show: Optional[bool] = None,
) -> List[Path]:
    """Gera A1 (curvas CCA/FBCCA + SNR), A2 (SVM Antes x Depois em 9/5/3ch) e A3 (FB-DB-AFDNet LOSO + Atenção DIAN)."""
    saved: List[Path] = []
    ws = [w for w in CCA_WINDOWS if f"acc_{w:.1f}s" in s and s[f"acc_{w:.1f}s"].notna().any()]

    # Figura A1: 2x2 Populacional (Acurácia, ITR, Regressão SNR x ITR, Validação suppl_info)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    for ax, pref_c, pref_fb, ylab in (
        (axes[0, 0], "acc", "fb_acc", "Acurácia Média"),
        (axes[0, 1], "itr", "fb_itr", "ITR Médio (bits/min)"),
    ):
        scale = 100.0 if pref_c == "acc" else 1.0
        mu_c = [s[f"{pref_c}_{w:.1f}s"].mean() * scale for w in ws]
        se_c = [s[f"{pref_c}_{w:.1f}s"].std(ddof=1) * scale / np.sqrt(len(s)) for w in ws]
        mu_fb = [s[f"{pref_fb}_{w:.1f}s"].mean() * scale for w in ws]
        se_fb = [s[f"{pref_fb}_{w:.1f}s"].std(ddof=1) * scale / np.sqrt(len(s)) for w in ws]
        ax.errorbar(ws, mu_c, yerr=se_c, marker="o", ms=4, capsize=2, color="0.45", label="Antes: CCA Simples")
        ax.errorbar(ws, mu_fb, yerr=se_fb, marker="s", ms=4.5, capsize=2, color="tab:blue", label="Depois: FBCCA (SSP+Chebyshev)")
        ax.set_xlabel("Janela Temporal (s)")
        ax.set_ylabel(ylab + (" (%)" if pref_c == "acc" else ""))
        ax.set_title(f"{ylab} por Janela ({len(s)} voluntários)")
        ax.legend(fontsize=8)

    ax = axes[1, 0]
    ok = s[["snr_wide_occ_clean", "best_fbcca_itr_bpm"]].dropna()
    ax.scatter(ok.snr_wide_occ_clean, ok.best_fbcca_itr_bpm, color="tab:blue", s=45, alpha=0.85)
    if len(ok) > 2:
        a_sl, b_in = np.polyfit(ok.snr_wide_occ_clean, ok.best_fbcca_itr_bpm, 1)
        xs = np.linspace(ok.snr_wide_occ_clean.min(), ok.snr_wide_occ_clean.max(), 50)
        r2 = np.corrcoef(ok.snr_wide_occ_clean, ok.best_fbcca_itr_bpm)[0, 1] ** 2
        ax.plot(xs, a_sl * xs + b_in, "k--", label=f"Regressão Linear (R² = {r2:.2f})")
        ax.legend(fontsize=8)
    ax.set_xlabel("Wide-band SNR Pós-Limpeza Occipital (dB)")
    ax.set_ylabel("ITR Máximo FBCCA (bpm)")
    ax.set_title("Correlação Fisiológica: Wide SNR Limpa x ITR")

    ax = axes[1, 1]
    ax.scatter(s.file_snr_wide, s.snr_wide_avgsig, color="tab:green", s=45, alpha=0.85, label="Média espacial (avgsig)")
    ax.scatter(s.file_snr_wide, s.snr_wide_occ, color="tab:orange", s=35, alpha=0.75, label="9 occipitais brutos (occ)")
    lim = [float(min(s.file_snr_wide.min(), s.snr_wide_occ.min()) - 0.5), float(max(s.file_snr_wide.max(), s.snr_wide_avgsig.max()) + 0.5)]
    ax.plot(lim, lim, "k--", label="Identidade y = x")
    ax.set_xlabel("Wide SNR Oficial no .mat (dB)")
    ax.set_ylabel("Wide SNR Calculada Aqui (dB)")
    ax.set_title("Auditoria Matemática contra suppl_info")
    ax.legend(fontsize=8)
    saved.append(_finish_fig(fig, "A1_populacao", show=show))

    # Figura A2: PCA 2D + Comparativo Antes x Depois no SVM e FBCCA em 9, 5 e 3 Canais (Parte do Victor!)
    X_s1_den, y_s1, _ = extract_ml_feature_vectors(sample_d, sample_d.occ_idx, use_denoised_filterbank=True)
    sorted_freqs = np.sort(sample_d.target_freqs)
    y_hz = sorted_freqs[y_s1]
    demo_hz = [8.0, 9.6, 11.2, 12.8, 14.4, 15.8]
    m_pca = np.isin(np.round(y_hz, 1), demo_hz)
    pts_2d = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(X_s1_den[m_pca]))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.2, 4.8))
    for f_v in demo_hz:
        sub_pts = pts_2d[np.isclose(y_hz[m_pca], f_v)]
        ax_l.scatter(sub_pts[:, 0], sub_pts[:, 1], s=55, alpha=0.85, label=f"{f_v:.1f} Hz")
    ax_l.set_xlabel("PC1")
    ax_l.set_ylabel("PC2")
    ax_l.set_title(f"S{sample_d.n} — Separação PCA 2D (Chebyshev + Features de Ruído)")
    ax_l.legend(fontsize=8, title="Estímulo")

    x_g = np.arange(3)
    w_g = 0.34
    bef_svm = [float(s[f"svm_simple_{k}"].mean()) for k in ("9ch", "5ch", "3ch")]
    aft_svm = [float(s[f"svm_denoised_{k}"].mean()) for k in ("9ch", "5ch", "3ch")]
    b_s1 = ax_r.bar(x_g - w_g / 2, bef_svm, w_g, color="0.62", label="Antes: SVM Filtro Simples")
    b_s2 = ax_r.bar(x_g + w_g / 2, aft_svm, w_g, color="tab:blue", label="Depois: SVM + SSP + Chebyshev + Ruído")
    for bars in (b_s1, b_s2):
        for b in bars:
            ax_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}%", ha="center", fontweight="bold", fontsize=8.5)
    ax_r.axhline(2.5, color="tab:red", ls="--", lw=1.0, label="Chance (2.5%)")
    ax_r.set_xticks(x_g)
    ax_r.set_xticklabels(["9 Canais\n(Padrão)", "5 Canais\n(POZ,PO3,PO4,OZ,O1)", "3 Canais\n(O1,OZ,O2)"])
    ax_r.set_ylim(0, 105)
    ax_r.set_ylabel("Acurácia Média 4-Bloco (%)")
    ax_r.set_title(f"SVM + Seleção: Antes x Depois da Limpeza (n={len(s)})")
    ax_r.legend(fontsize=8)
    saved.append(_finish_fig(fig, "A2_selecao_svm_canais", show=show))

    # Figura A3: Rede Neural FB-DB-AFDNet Cross-Subject LOSO (9, 5, 3 canais) + Pesos DIAN (Parte do Thiago!)
    if loso_results is None and (OUT_DIR / "loso_db_afdnet_summary.json").exists():
        with open(OUT_DIR / "loso_db_afdnet_summary.json", "r", encoding="utf-8") as f:
            loso_results = json.load(f)

    if loso_results and "loso_after_9ch" in s.columns:
        fig, (ax_n1, ax_n2) = plt.subplots(1, 2, figsize=(14.2, 4.8))
        x_c = np.arange(3)
        bef_nn = [float(s[f"loso_before_{k}"].mean()) for k in ("9ch", "5ch", "3ch")]
        aft_nn = [float(s[f"loso_after_{k}"].mean()) for k in ("9ch", "5ch", "3ch")]
        b_n1 = ax_n1.bar(x_c - w_g / 2, bef_nn, w_g, color="#a0aec0", label="Antes: DB-AFDNet (1 Banda s/ SSP)")
        b_n2 = ax_n1.bar(x_c + w_g / 2, aft_nn, w_g, color="#2b6cb0", label="Depois: FB-DB-AFDNet (SSP + 3 Sub-bandas Chebyshev)")
        for bars in (b_n1, b_n2):
            for b in bars:
                ax_n1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}%", ha="center", fontweight="bold", fontsize=8.5)
        ax_n1.axhline(2.5, color="tab:red", ls="--", lw=1.0, label="Chance (2.5%)")
        ax_n1.set_xticks(x_c)
        ax_n1.set_xticklabels(["9 Canais\n(LOSO)", "5 Canais\n(LOSO)", "3 Canais\n(LOSO)"])
        ax_n1.set_ylim(0, 100)
        ax_n1.set_ylabel("Acurácia Cross-Subject LOSO (%)")
        ax_n1.set_title(f"Rede Neural Cross-Subject LOSO (Zero Calibração no Sujeito-Alvo, n={len(s)})")
        ax_n1.legend(fontsize=8)

        att_w = np.asarray(loso_results["after_9ch"]["channel_attention_weights"], dtype=float)
        occ_names = [sample_d.ch_names[i] for i in sample_d.occ_idx]
        unif = 1.0 / len(occ_names)
        colors_att = ["tab:green" if v >= unif else "0.6" for v in att_w]
        bars_att = ax_n2.bar(occ_names, att_w * 100.0, color=colors_att, alpha=0.9)
        ax_n2.axhline(unif * 100.0, color="tab:red", ls="--", lw=1.0, label=f"Peso Uniforme ({unif*100:.1f}%)")
        for b, v in zip(bars_att, att_w * 100.0):
            ax_n2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", fontsize=8)
        ax_n2.set_ylim(0, max(att_w * 100.0) * 1.25)
        ax_n2.set_ylabel("Peso Médio Aprendido pelo DIAN (%)")
        ax_n2.set_title("Atenção Espacial por Canal (DIAN — FB-DB-AFDNet 9ch)")
        ax_n2.legend(fontsize=8)
        saved.append(_finish_fig(fig, "A3_db_afdnet_loso_dian", show=show))

    return saved


# %% [6] GERADORES CENTRALIZADOS DOS 6 RELATÓRIOS (.MD) E 6 NOTEBOOKS (.IPYNB) -

def _df_to_md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for _, row in df.iterrows():
        vals = []
        for col_name, v in zip(cols, row):
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.3f}" if "AUC" in str(col_name).upper() else f"{v:.2f}")
            else:
                vals.append(str(v))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body)


def generate_separated_reports(
    summary_df: pd.DataFrame,
    sample_d: SimpleNamespace,
    sample_df: pd.DataFrame,
    sel_9_simple: Dict[str, float],
    sel_9_denoised: Dict[str, float],
    sel_64: Dict[str, float],
    loso_results: Dict[str, Any],
    auc_df: Optional[pd.DataFrame] = None,
    norm_df: Optional[pd.DataFrame] = None,
) -> List[Path]:
    """Gera os 6 relatórios detalhados em Markdown (`relatorios/01_*.md` a `06_*.md` + `README.md`)."""
    _ensure_dirs()
    written: List[Path] = []
    n_sub = len(summary_df)

    # ---- RELATÓRIO 01 ----
    sub_tab = summary_df[["subject", "age", "gender", "stim_s", "file_snr_narrow", "file_snr_wide", "file_bci_quotient"]].copy()
    sub_tab.columns = ["Sujeito", "Idade", "Gênero", "Estímulo (s)", "Narrow SNR .mat (dB)", "Wide SNR .mat (dB)", "BCI Quotient"]
    sub_tab["Sujeito"] = sub_tab["Sujeito"].map(lambda x: f"S{int(x)}")

    r01 = f"""# Relatório 01 — Etapa 1: Carregamento de Dados, Metadados e Auditoria contra o Artigo Original do BETA

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 1 (organizada conforme roteiro do Prof. Rodrigo Hübner e auditada linha a linha contra Liu et al., *Frontiers in Neuroscience*, 2020).**

## 1. Como os Dados Estão Sendo Carregados e Por Que Fazemos Assim (Zero Pressuposições)

Antes de qualquer filtragem ou extração de atributos, auditamos a descrição oficial do dataset **BETA** (*Liu et al., 2020*, Seções `2.3` a `3.2`) para não cair em pressuposições incorretas comuns em pipelines genéricos de EEG:

1. **Estrutura nativa 4D e conversão fiel para `mne.EpochsArray` (`V` vs. `µV`):**
   * No arquivo `S{{n}}.mat`, `data.EEG` vem organizado como `(64 canais, N_amostras, 4 blocos, 40 alvos)` em microvolts (`µV`). Reorganizamos os eixos para `(160 trials, 64 canais, N_amostras)` e multiplicamos por `1e-6` ao criar o `mne.EpochsArray` (`tmin = -0.5 s`, sem *baseline subtraction* temporal cega que distorceria a fase estacionária).
2. **Condições reais de aquisição documentadas no artigo (`Seção 2.5` e `2.6`):**
   * **Fora de gaiola de Faraday:** Coletado fora de câmara eletromagneticamente blindada (`Wide-band SNR` populacional de `-13,78 ± 2,31 dB`), motivo direto do excesso de ruído observado na apresentação.
   * **Notch de `50 Hz` e Passa-faixa `3–100 Hz` já aplicados na origem:** O amplificador SynAmps2 aplicou filtro `0,15–200 Hz` e **Notch físico em `50 Hz`** (rede elétrica de Pequim), seguido por `eegfilt` de fase zero (`3–100 Hz`) no EEGLAB e *downsampling* de `1.000 Hz` para **`250 Hz`**. Por isso, **não aplicamos Notch equivocado de `60 Hz`**.
   * **Eletrodo `Cz` como referência física (`Seção 2.5`):** O artigo explicita que *"The vertex electrode Cz was used as a reference"* (`~0 µV` nos `.mat`), sendo identificado automaticamente na Etapa 2 (`car_clean`).
   * **Duração por grupo (`Seção 2.4` e `3.1`):** `0,5 s` pré-estímulo + `2,0 s` (`S1–S15`, `750` amostras) ou `3,0 s` (`S16–S70`, `1.000` amostras) de estímulo + `0,5 s` pós-estímulo (`FEATURE_WINDOW_S = 2,0 s` padronizado).
   * **Ordem não-monotônica das 40 frequências (`Seção 2.3`, Teclado QWERTY):** Lemos `suppl_info.freqs` diretamente de cada `.mat` e mapeamos `sorted_order` (`8,0` $\\rightarrow$ `15,8 Hz`), preservando inicialmente os **64 canais** para permitir `car_clean` e `SSP` frontal na Etapa 2 antes do recorte para `9`, `5` ou `3` canais occipitais.

## 2. Diagnóstico Estrutural da Amostra de Referência (`S{sample_d.n}`)

```text
{describe(sample_d, verbose=False)}
```

## 3. Perfil Demográfico e Fisiológico dos Voluntários Locais (`n = {n_sub}`)

{_df_to_md_table(sub_tab)}

## 4. Figura de Auditoria Inicial (`S{sample_d.n}` — `BCI Quotient` e `OZ` vs. `FPZ`) e Como Interpretá-la

![Visão Geral dos Voluntários e Traçado Bruto em OZ vs FPZ](figs/S{sample_d.n}_1a_visao_geral_sujeitos.png)

* **Painel esquerdo (`BCI Quotient`, Eq. 7 do artigo):** Reescalona a `Wide-band SNR` para $\\mathcal{{N}}(100, 15)$, identificando sujeitos de alta SNR (`> 100`) vs. sujeitos mais ruidosos (`80–88`).
* **Painel direito (`OZ` occipital vs. `FPZ` frontal):** Mostra deflexões lentas de grande amplitude na testa (`FPZ`) vazando para `OZ` fora e dentro da faixa verde de estímulo (`[0, 2] s`), justificando a limpeza espacial da Etapa 2.
"""
    p01 = REPORTS_DIR / "01_relatorio_carregamento_beta.md"
    p01.write_text(r01, encoding="utf-8")
    written.append(p01)

    # ---- RELATÓRIO 02 ----
    art_cols = ["subject", "bad_channels", "n_artifact_before", "n_artifact_trials", "ssp_clamped_trials", "ssp_eog_var_pct"]
    art_tab = summary_df[art_cols].copy()
    art_tab["subject"] = art_tab["subject"].map(lambda x: f"S{int(x)}")
    art_tab.columns = [
        "Sujeito", "Canais Ruins (car_clean)", "Trials > 200 µV (Antes)", "Trials > 200 µV (Depois)",
        "Trials c/ Surto Suavizado", "Var. Ocular Capturada pelo SSP (%)"
    ]

    r02 = f"""# Relatório 02 — Etapa 2: Pré-Processamento (`car_clean` + `SSP` Ocular Frontal + Banco Chebyshev)

> **Gerado centralizadamente por [`a.py`](../a.py) + [`src/data/denoising.py`](../src/data/denoising.py) — Etapa 2 (Victor + Thiago + `02_preprocessing.ipynb`).**

## 1. Como os Dados Estão Sendo Pré-Processados e Por Quê
1. **`car_clean` Anatômico + `MAD` em `log-SD` (incorporado do notebook do Thiago, sem injetar `NaN`):** Exclui da média espacial os 17 canais periféricos/frontais (`FP1, FPZ, FP2, AF3, AF4, F7, F8, FT7, FT8, T7, T8, TP7, TP8, M1, M2, CB1, CB2`) e detecta automaticamente canais mortos (`CZ ~ 0 µV`) e mastoides soltos (`M1` em `S9` c/ `std > 1000 µV`) via `robust_z(|z| > 4,0)`, gravando flags booleanas `canal_ruim` e `artefato` no CSV sem quebrar tensores numéricos.
2. **Projeção Ocular `SSP` no MNE (`FP1, FPZ, FP2, AF3, AF4`):** Estima o subespaço espacial ocular lento (`0,5–7,5 Hz`) via regressão de Gratton & Coles (`mne.Projection` oficial em `epochs.info['projs']`) e suaviza surtos `> 200 µV` sem distorcer a fase.
3. **Proteção explícita do `CAR` para `9`, `5` e `3` canais:** Aplicado nos canais limpos do escalpo inteiro antes do recorte — jamais recalculado isoladamente sobre `O1, OZ, O2`.
4. **Banco Chebyshev Tipo I (`40 dB`, teto `64 Hz` anti-EMG) + Latência `128 ms` (`32` amostras $\\approx 130\\text{{ ms}}$ da Seção `4.3` do artigo):** Evita o erro de cortar em `30 Hz` (que destruiria harmônicos SSVEP) e decompõe em `8–64 Hz`, `16–64 Hz` (100% livre de ritmo Alfa espontâneo `8–13 Hz`!) e `24–64 Hz`.

## 2. Auditoria `car_clean`, Artefatos `> 200 µV` e Projeção Ocular Frontal (`SSP`) por Voluntário

{_df_to_md_table(art_tab)}

## 3. Gráficos de Pré-Processamento (`S{sample_d.n}`, Trial `{SAMPLE_TRIAL}`) e Como Interpretá-los

### 3.1. Domínio do Tempo nos 9 Canais Occipitais (`2a`)
![Antes x Depois no Tempo](figs/S{sample_d.n}_2a_antes_depois_tempo.png)
* **Interpretação:** A curva azul limpa remove flutuações lentas e serrilhados musculares do sinal bruto cinza, revelando a oscilação periódica estacionária.

### 3.2. Domínio da Frequência — PSD de Welch (`2b`)
![Antes x Depois no Espectro](figs/S{sample_d.n}_2b_antes_depois_espectro.png)
* **Interpretação:** Suprime mais de `40 dB` abaixo de `8 Hz` (EOG) e acima de `64 Hz` (EMG), evidencia o Notch de hardware em `50 Hz` e preserva intactos os picos harmônicos sobre as linhas laranjas ($1f..5f$).

### 3.3. Janelas sem Estímulo (Ruído Basal) vs. Janela Estimulada Limpa (`2c`)
![Ruído Basal vs Estímulo SSVEP](figs/S{sample_d.n}_2c_janelas_ruido_vs_ssvep.png)
* **Interpretação:** Comprova que os picos estreitos em $1f, 2f, 3f$ surgem exclusivamente durante os `2,0 s` de estímulo luminoso.

### 3.4. Único Evento em 8 Canais Isolados Antes × Depois (`2d`)
![Evento Único em 8 Canais](figs/S{sample_d.n}_2d_evento_8canais_antes_depois.png)
* **Interpretação:** Mostra `CZ` originalmente zerado como referência física (`[canal_ruim/ref]`) e os ciclos senoidais limpos em `PO7, PO8, OZ`.
"""
    p02 = REPORTS_DIR / "02_relatorio_preprocessamento_beta.md"
    p02.write_text(r02, encoding="utf-8")
    written.append(p02)

    # ---- RELATÓRIO 03 ----
    cca_tab = summary_df[[
        "subject", "cca_2s_9ch", "fbcca_2s_9ch", "cca_2s_5ch", "fbcca_2s_5ch", "cca_2s_3ch", "fbcca_2s_3ch", "snr_wide_occ", "snr_wide_occ_clean"
    ]].copy()
    cca_tab["subject"] = cca_tab["subject"].map(lambda x: f"S{int(x)}")
    cca_tab.columns = [
        "Sujeito", "CCA 9ch (%)", "FBCCA 9ch (%)", "CCA 5ch (%)", "FBCCA 5ch (%)", "CCA 3ch (%)", "FBCCA 3ch (%)", "Wide SNR Antes (dB)", "Wide SNR Depois (dB)"
    ]

    r03 = f"""# Relatório 03 — Etapa 3: Visualizações dos Dados, Padrões SSVEP e `Hits × Misses`

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 3 (organizada conforme `03_visualization.ipynb` do Prof. Rodrigo Hübner + análise de controle por alvo do Thiago).**

## 1. Comparativo Antes (`CCA Simples`) × Depois (`FBCCA + car_clean + SSP + Chebyshev`) em `9`, `5` e `3` Canais (`2,0 s`)

{_df_to_md_table(cca_tab)}

* **Média `9` canais:** `{summary_df.cca_2s_9ch.mean():.2f}%` $\\rightarrow$ **`{summary_df.fbcca_2s_9ch.mean():.2f}%`** (`+{summary_df.fbcca_2s_9ch.mean()-summary_df.cca_2s_9ch.mean():.2f}` pts)
* **Média `5` canais:** `{summary_df.cca_2s_5ch.mean():.2f}%` $\\rightarrow$ **`{summary_df.fbcca_2s_5ch.mean():.2f}%`** (`+{summary_df.fbcca_2s_5ch.mean()-summary_df.cca_2s_5ch.mean():.2f}` pts)
* **Média `3` canais (`O1, OZ, O2` c/ `car_clean`):** `{summary_df.cca_2s_3ch.mean():.2f}%` $\\rightarrow$ **`{summary_df.fbcca_2s_3ch.mean():.2f}%`** (`+{summary_df.fbcca_2s_3ch.mean()-summary_df.cca_2s_3ch.mean():.2f}` pts)
* **Ganho médio de `Wide-band SNR` nos occipitais após limpeza:** `{summary_df.snr_wide_occ.mean():.2f} dB` $\\rightarrow$ **`{summary_df.snr_wide_occ_clean.mean():.2f} dB`**!

## 2. Guia de Interpretação dos Gráficos da Etapa 3 (`S{sample_d.n}`, Trial `{SAMPLE_TRIAL}`)

### 2.1. Espectro de Amplitude FFT `0,2 Hz` nos 9 Canais Occipitais (`3a`)
![Espectro 3x3 do Trial](figs/S{sample_d.n}_3a_espectro_trial.png)
* **Interpretação:** Evidencia picos agudos em $1f$ e $2f$ em `OZ, O1, O2, POZ` (com $2f$ livre de interferência Alfa), motivando a extração de SNR por sub-banda na Etapa 4.

### 2.2. Pontuação nos 40 Alvos: Antes (`CCA`) vs. Depois (`FBCCA`) (`3b`)
![Correlação CCA vs FBCCA](figs/S{sample_d.n}_3b_cca_fbcca_trial.png)
* **Interpretação:** Mostra como o banco de sub-bandas suprime falsos competidores na banda Alfa e isola o alvo verdadeiro (linha vermelha).

### 2.3. Comparativo `Hits × Misses` Antes vs. Depois da Limpeza (`3c`)
![SNR Hits vs Misses Antes e Depois](figs/S{sample_d.n}_3c_snr_hits_misses.png)
* **Interpretação:** Quantifica o aumento de acertos e o descolamento da mediana de SNR dos `Hits` (verde) acima dos `Misses` (vermelho).

### 2.4. Escalabilidade em `9`, `5` e `3` Canais e Evolução Temporal (`0,2 s` a `2,0 s`) (`3d`)
![Resumo Canais e Janelas](figs/S{sample_d.n}_3d_hits_misses_resumo.png)

### 2.5. `Hits × Misses` Controlado pela Frequência-Alvo (`3e` — incorporado do Thiago)
![Hits vs Misses Controlado por Frequência-Alvo](figs/S{sample_d.n}_3e_hits_misses_controlado_alvo.png)
* **Interpretação:** Subtraindo a média dos 4 blocos de cada tecla (removendo o decaimento $1/f$ e o tamanho maior da tecla `SPACE` em `15,8 Hz`, Seção `4.2` do artigo), prova-se que `Misses` sofrem queda momentânea de SNR e aumento de ruído no trial — justificando extrair ruídos instantâneos na Etapa 4.
"""
    p03 = REPORTS_DIR / "03_relatorio_visualizacoes_cca_snr_beta.md"
    p03.write_text(r03, encoding="utf-8")
    written.append(p03)

    # ---- RELATÓRIO 04 ----
    occ_names = [sample_d.ch_names[i] for i in sample_d.occ_idx]
    feat_cols = [
        "RMS", "WL", "ZC", "FMD", "MMDF", "NOISE_LOW_EOG_DB", "NOISE_FRONTAL_SSP_DB",
        "NOISE_HIGH_EMG_DB", "NOISE_INBAND_MEC_DB", "SNR_SB1_DB", "SNR_SB2_DB"
    ]
    grp = (
        sample_df[sample_df["canal"].isin(occ_names)]
        .groupby(["canal", "hit_depois_fbcca"])[feat_cols]
        .mean()
        .reset_index()
    )
    grp["hit_depois_fbcca"] = grp["hit_depois_fbcca"].map({True: "HIT", False: "MISS"})
    grp.columns = [
        "Canal", "Resultado", "RMS", "WL", "ZC", "FMD (Hz)", "MMDF (Hz)",
        "EOG <8Hz (dB)", "SSP Frontal (dB)", "EMG >64Hz (dB)", "MEC In-Band (dB)", "SNR SB1 (dB)", "SNR SB2 (dB)"
    ]

    r04 = f"""# Relatório 04 — Etapa 4: Extração das Características (Análise Crítica de `04-features.ipynb` + Features de Ruído e Sub-bandas)

> **Gerado centralizadamente por [`a.py`](../a.py) + [`src/data/denoising.py`](../src/data/denoising.py) — Etapa 4 (alinhada a `SomeFeatures/04-features.ipynb` do Prof. Rodrigo Hübner, com justificativa biofísica e estatística de manutenção vs. descarte).**

## 1. Retomada das Features de `04-features.ipynb` (`Phinyomark et al., 2008`): Quais Mantemos e Por Que Descartamos `WAMP`, `WL`, `LOG` e `VAR` na Classificação SSVEP

* **MANTIDAS de `04-features.ipynb`:**
  * **`ZC` (*Zero Crossing*, Tempo):** $\\sum_{{k=1}}^{{N-1}} \\mathbb{{I}}(x_k x_{{k+1}} < 0 \\wedge |x_k - x_{{k+1}}| \\ge \\epsilon)$ — em oscilações senoidais SSVEP limpas, a taxa de cruzamentos por zero cresce proporcionalmente à frequência do estímulo ($ZC \\approx 2 f_0 T$, `ROC AUC = 0,658`);
  * **`RMS` (*Root Mean Square*, Tempo):** $\\sqrt{{\\frac{{1}}{{N}}\\sum x_k^2}}$ — mede o envelope de energia efetiva sem redundância;
  * **`FMD`, `FMN`, `MMDF`, `MMNF` (Frequência, `7–80 Hz`):** Mediana e centroide espectral ponderados por potência ($P_j$) e por amplitude ($A_j = \\sqrt{{P_j}}$, mais tolerantes a picos espúrios), acompanhando o deslocamento harmônico de `8,0` a `15,8 Hz` (`AUC = 0,578–0,635`).
* **DESCARTADAS do vetor classificador SSVEP (`extract_ml_feature_vectors`) — Justificativa:**
  * **`WAMP` (*Willison Amplitude*, `ROC AUC = 0,505` $\\approx$ acaso):** Criada para contar pulsos abruptos de unidades motoras em contrações **EMG** (`>100 µV`). No SSVEP-EEG (`0,05–0,30 µV`, Fig. 2C do artigo BETA), quem dispara saltos $|x_k - x_{{k+1}}| > x_{{\\text{{lim}}}}$ é ruído muscular residual, não o estímulo visual!
  * **`WL` (*Waveform Length*, `ROC AUC = 0,508` $\\approx$ acaso):** Derivada de 1ª ordem ($\\sum |x_{{k+1}}-x_k| \\propto f \\cdot A(f)$) hipersensível a ruído residual de alta frequência acima de `40 Hz`.
  * **`VAR` (*Variance*, `AUC = 0,564`):** Em sinal centrado de média zero, $\\text{{VAR}} = \\frac{{N}}{{N-1}}\\text{{RMS}}^2$ — colinear/redundante com `RMS`.
  * **`LOG` / `log_det` (comentada em `04-features.ipynb`):** $\\exp(\\frac{{1}}{{N}}\\sum \\ln|x_k|)$ diverge numericamente ($\\ln|x_k| \\to -\\infty$) nos cruzamentos por zero de senóides SSVEP.
* **ADICIONADAS especificamente para o problema do BETA (Ruídos Retirados + Sub-bandas Chebyshev):**
  * **Ruídos explícitos (`dB`):** `NOISE_LOW_EOG_DB` (`0,5–8 Hz`), `NOISE_FRONTAL_SSP_DB`, `NOISE_HIGH_EMG_DB` (`64–100 Hz`), `NOISE_BASAL_DB`, `NOISE_INBAND_MEC_DB` e `SSVEP_MEC_RATIO_DB` (projeção ortogonal **MEC** $\\tilde{{N}} = X - Q Q^T X$, `ROC AUC = 0,785`!);
  * **Sub-bandas Chebyshev:** `SNR_SB1_DB` (`8–64 Hz`, `AUC = 0,777`), `SNR_SB2_DB` (`16–64 Hz` livre de Alfa, **`AUC = 0,860` — Top 1!**) e `SNR_SB3_DB` (`24–64 Hz`).

## 2. Tabela `HIT × MISS` por Canal Occipital (`S{sample_d.n}`)

{_df_to_md_table(grp)}

## 3. Figura `4a` — Ruídos Transformados em Features e Diagonal `40×40` Pós-Limpeza (Como Interpretar)

![Decomposição dos Ruídos e Diagonal SNR](figs/S{sample_d.n}_4a_ruidos_e_diagonal_snr.png)
* **Interpretação:** À esquerda, perfil em `dB` das 4 fontes de ruído por canal (`EMG >64 Hz` maior na nuca `O1/OZ/O2` que em `PZ`); à direita, a diagonal amarela nítida `40×40` mostra que todas as 40 classes têm SNR máxima na frequência verdadeira após a limpeza.
"""
    p04 = REPORTS_DIR / "04_relatorio_extracao_caracteristicas_ruido_beta.md"
    p04.write_text(r04, encoding="utf-8")
    written.append(p04)

    # ---- RELATÓRIO 05 (Visualização ECDF, ROC AUC e Seleção de Características — `05-viz_selection.ipynb`) ----
    sel_df = pd.DataFrame({
        "Pipeline de Seleção + SVM (4-Bloco)": list(sel_9_denoised.keys()),
        "9ch Antes (Simples %)": [sel_9_simple[k] for k in sel_9_denoised.keys()],
        "64ch Depois (Denoised+Ruído %)": [sel_64[k] for k in sel_9_denoised.keys()],
        "9ch Depois (Denoised+Ruído %)": [sel_9_denoised[k] for k in sel_9_denoised.keys()],
    })
    auc_md = _df_to_md_table(auc_df) if auc_df is not None else "_Tabela ROC AUC disponível ao executar `plot_ecdf_and_roc_auc`._"

    r05 = f"""# Relatório 05 — Etapa 5: Avaliação Visual (`ECDF`, `ROC AUC`, `PCA`) e Seleção das Características

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 5 (alinhado à atualização de `SomeFeatures/05-viz_selection.ipynb` do Prof. Rodrigo Hübner).**

## 1. Distribuição Acumulada Empírica (`ECDF`) com Transformação `signed_log1p` (`Hit × Miss`)
Aplicando $\\operatorname{{sign}}(x)\\ln(1+|x|)$, comparamos 100% dos pontos amostrais sem distorção de escala: quanto maior a abertura entre a curva verde (`Hit`) e a vermelha (`Miss`), maior o poder discriminativo (máximo em `SNR_SB2_DB`, `SSVEP_MEC_RATIO_DB` e `SNR_SB1_DB`, e nulo em `WL`/`WAMP` onde as curvas se cruzam):

![ECDF das Características Hit vs Miss](figs/A4_ecdf_features_hit_miss.png)

## 2. Ranking Quantitativo das 18 Características por `ROC AUC` (`Hit × Miss`)
Usando `sklearn.metrics.roc_auc_score` (`max(AUC, 1 - AUC)`, onde `0,500` indica acaso e `1,000` separação ideal):

{auc_md}

![Ranking ROC AUC das 18 Características](figs/A5_roc_auc_ranking.png)

## 3. Comparativo Completo dos 5 Seletores de Características (`Desafio 1` de `05-viz_selection.ipynb`, `S{sample_d.n}`)
Avaliamos todos os seletores propostos pelo professor (`VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `GenericUnivariateSelect` e `RFE`) em validação cruzada *Leave-One-Block-Out* (40 classes, acaso = `2,50%`):

{_df_to_md_table(sel_df)}

## 4. Projeção `PCA 2D` Pós-Limpeza e Comparativo por Subconjunto de Canais (`9, 5 e 3 ch`)
![Projeção PCA 2D e Seleção SVM A2](figs/A2_selecao_svm_canais.png)
"""
    p05 = REPORTS_DIR / "05_relatorio_populacao_selecao_svm_beta.md"
    p05.write_text(r05, encoding="utf-8")
    written.append(p05)

    # ---- RELATÓRIO 06 (Classificação: Impacto da Normalização, Revisitação de Etapas e FB-DB-AFDNet LOSO — `06-classification.ipynb`) ----
    norm_md = _df_to_md_table(norm_df) if norm_df is not None else "_Tabela de normalização disponível ao executar `evaluate_normalization_impact_svm`._"

    ml_cols = [
        "subject", "svm_simple_9ch", "svm_denoised_9ch", "svm_simple_5ch", "svm_denoised_5ch",
        "svm_simple_3ch", "svm_denoised_3ch"
    ]
    if "loso_after_9ch" in summary_df.columns:
        ml_cols += ["loso_before_9ch", "loso_after_9ch", "loso_after_5ch", "loso_after_3ch"]
    ml_tab = summary_df[ml_cols].copy()
    ml_tab["subject"] = ml_tab["subject"].map(lambda x: f"S{int(x)}")
    if "loso_after_9ch" in summary_df.columns:
        ml_tab.columns = [
            "Sujeito", "SVM Antes 9ch", "SVM Depois 9ch", "SVM Antes 5ch", "SVM Depois 5ch",
            "SVM Antes 3ch", "SVM Depois 3ch", "LOSO Antes 9ch", "LOSO FB-DB 9ch", "LOSO FB-DB 5ch", "LOSO FB-DB 3ch"
        ]
    else:
        ml_tab.columns = ["Sujeito", "SVM Antes 9ch", "SVM Depois 9ch", "SVM Antes 5ch", "SVM Depois 5ch", "SVM Antes 3ch", "SVM Depois 3ch"]

    att_md = ""
    if loso_results and "after_9ch" in loso_results:
        occ_names = [sample_d.ch_names[i] for i in sample_d.occ_idx]
        att_vals = np.asarray(loso_results["after_9ch"]["channel_attention_weights"], dtype=float) * 100.0
        att_df = pd.DataFrame({"Canal Occipital": occ_names, "Peso Médio DIAN (%)": att_vals})
        att_md = f"\n## 4. Pesos Médios Aprendidos pela Atenção Espacial por Canal (`DIAN` — `FB-DB-AFDNet 9ch`)\n\n{_df_to_md_table(att_df)}\n"

    r06 = f"""# Relatório 06 — Etapa 6: Classificação (`StandardScaler` + `SVM` e Rede Cross-Subject `FB-DB-AFDNet + DIAN`)

> **Gerado centralizadamente por [`a.py`](../a.py) + [`src/models/db_afdnet.py`](../src/models/db_afdnet.py) — Etapa 6 (alinhada ao novo `SomeFeatures/06-classification.ipynb` do Prof. Rodrigo Hübner + Rede Neural Cross-Subject `LOSO`).**

## 1. Roteiro `06-classification.ipynb`: `SVM` Sem Normalização vs. Com `StandardScaler` (`S{sample_d.n}`)
Seguindo os passos de `06-classification.ipynb` (*1. sem normalizar; 2. com `StandardScaler`; 3. revisitar pré-processamento e features para elevar a acurácia*):

{norm_md}

## 2. Sumário Estatístico Populacional Consolidado (`n = {n_sub}` Voluntários)

```text
{population_report_text(summary_df)}
```

## 3. Tabela Consolidada por Sujeito: `SVM` Intra-Sujeito e `FB-DB-AFDNet` Cross-Subject (`LOSO`) em `9, 5 e 3 Canais`

{_df_to_md_table(ml_tab)}
{att_md}
## 5. Guia de Interpretação das Figuras Populacionais e Cross-Subject (`A1`, `A2` e `A3`)

### 5.1. Curvas Populacionais (`CCA` vs. `FBCCA`), Regressão `SNR × ITR` e Auditoria contra `.mat` (`A1`)
![Relatório Populacional A1](figs/A1_populacao.png)

### 5.2. Comparativo `SVM` Antes × Depois em `9, 5 e 3 Canais` (`A2`)
![Seleção SVM e Canais A2](figs/A2_selecao_svm_canais.png)

### 5.3. Rede Neural `FB-DB-AFDNet` Cross-Subject (`LOSO`) em `9, 5 e 3 Canais` e Pesos da Atenção `DIAN` (`A3`)
![FB-DB-AFDNet LOSO e Atenção DIAN A3](figs/A3_db_afdnet_loso_dian.png)
"""
    p06 = REPORTS_DIR / "06_relatorio_classificacao_svm_dbafdnet_beta.md"
    p06.write_text(r06, encoding="utf-8")
    written.append(p06)

    idx_md = """# Relatórios Detalhados do Pipeline BETA (Etapas 01 a 06 — Victor + Thiago)

Todos os relatórios abaixo seguem exatamente a organização metodológica orientada pelo Prof. Rodrigo Hübner (`bneurd/tutoriais`), auditados contra o artigo original do dataset BETA (*Liu et al., 2020*) e gerados centralizadamente a partir do motor [`a.py`](../a.py) consumindo [`src/data/denoising.py`](../src/data/denoising.py) e [`src/models/db_afdnet.py`](../src/models/db_afdnet.py):

1. [**Etapa 01 — Carregamento de Dados, Metadados e Auditoria contra o Artigo Original do BETA**](./01_relatorio_carregamento_beta.md)
2. [**Etapa 02 — Pré-Processamento (`car_clean` + `SSP` Ocular Frontal + Banco Chebyshev)**](./02_relatorio_preprocessamento_beta.md)
3. [**Etapa 03 — Visualizações dos Dados, Padrões SSVEP e `Hits × Misses`**](./03_relatorio_visualizacoes_cca_snr_beta.md)
4. [**Etapa 04 — Extração das Características (Análise Crítica de `04-features.ipynb` + Ruídos e Sub-bandas)**](./04_relatorio_extracao_caracteristicas_ruido_beta.md)
5. [**Etapa 05 — Avaliação Visual (`ECDF`, `ROC AUC`, `PCA`) e Seleção das Características**](./05_relatorio_populacao_selecao_svm_beta.md)
6. [**Etapa 06 — Classificação (`StandardScaler` + `SVM` e Rede Cross-Subject `FB-DB-AFDNet + DIAN`)**](./06_relatorio_classificacao_svm_dbafdnet_beta.md)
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

import json
import numpy as np
import pandas as pd
import a as beta_pipe
"""


def generate_separated_notebooks() -> List[Path]:
    """Constrói e executa os 6 notebooks `.ipynb` (`01` a `06`) alinhados ao `bneurd/tutoriais` + Victor & Thiago."""
    _ensure_dirs()
    specs: List[Tuple[str, List[Dict[str, Any]]]] = [
        (
            "01_intro_e_carregamento_beta.ipynb",
            [
                _md_cell(
                    "# 01 — Carregamento, Metadados e Auditoria Estrutural (Dataset BETA)\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) | **Relatório detalhado:** [`relatorios/01_relatorio_carregamento_beta.md`](../../relatorios/01_relatorio_carregamento_beta.md)"
                ),
                _code_cell(_NB_BOOT + """
idx_map = beta_pipe.ensure_data(beta_pipe.SUBJECTS)
print("Sujeitos disponíveis localmente:", sorted(idx_map.keys()))

d_sample = beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT, idx_map[beta_pipe.SAMPLE_SUBJECT])
beta_pipe.describe(d_sample)

X_s1_uV = d_sample.epochs_raw.get_data(copy=False) * 1e6
np.save(beta_pipe.PROCESSED_DIR / "beta_s1_data.npy", X_s1_uV.astype(np.float32))
np.save(beta_pipe.PROCESSED_DIR / "beta_s1_labels_freq.npy", d_sample.epochs_raw.metadata["freq"].to_numpy())
np.save(beta_pipe.PROCESSED_DIR / "beta_s1_blocks.npy", d_sample.epochs_raw.metadata["block"].to_numpy())
"""),
                _md_cell("### Perfil de Todos os Voluntários Locais e Comparativo `OZ` vs. `FPZ` (`1a`)"),
                _code_cell("""
summary_local = pd.read_csv(beta_pipe.OUT_DIR / "summary_subjects.csv")
cols_s1 = ["subject", "age", "gender", "file_snr_narrow", "file_snr_wide", "file_bci_quotient"]
print(summary_local[cols_s1].round(2).to_string(index=False))

beta_pipe.plot_stage1_overview(summary_local, d_sample, show=True);
"""),
            ],
        ),
        (
            "02_preprocessamento_e_mne_beta.ipynb",
            [
                _md_cell(
                    "# 02 — Limpeza Espacial MNE (`car_clean` + `SSP` Ocular Frontal) e Banco Chebyshev\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) + [`src/data/denoising.py`](../../src/data/denoising.py) | **Relatório detalhado:** [`relatorios/02_relatorio_preprocessamento_beta.md`](../../relatorios/02_relatorio_preprocessamento_beta.md)\n\n"
                    "Integra o `car_clean` anatômico + `MAD` em `log-SD` e o gráfico de evento único em 8 canais do Thiago (`BETADATASET.ipynb`), a Projeção Ocular Frontal `SSP` no MNE (`FP1/FPZ/FP2/AF3/AF4`) e o Banco de Filtros Chebyshev Tipo I (`8–64`, `16–64`, `24–64 Hz` + latência de `128 ms`)."
                ),
                _code_cell(_NB_BOOT + """
d = beta_pipe.preprocess(beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT))
print("Canais ruins detectados por car_clean em S1:", d.bad_channels)
print("Auditoria MNE SSP Ocular Frontal + CAR Seguro:", d.ssp_diag)
print("Projeções registradas em d.epochs_clean_car.info['projs']:", d.epochs_clean_car.info["projs"])
print(f"Trials > 200 µV nos occipitais: Antes={d.n_bad_before} -> Depois={d.n_bad}")
print(f"Shapes -> X_simple_stim (Antes): {d.X_simple_stim.shape} | X_fb_stim (Chebyshev 3 sub-bandas): {d.X_fb_stim.shape}")

summary_local = pd.read_csv(beta_pipe.OUT_DIR / "summary_subjects.csv")
print("\\nAuditoria car_clean + SSP em todos os sujeitos locais:")
print(summary_local[["subject", "bad_channels", "n_artifact_before", "n_artifact_trials", "ssp_eog_var_pct"]].to_string(index=False))

fif_out = beta_pipe.PROCESSED_DIR / "beta_s1_filtered-epo.fif"
d.epochs_stim.save(fif_out, overwrite=True, verbose=False)
"""),
                _md_cell("### Grades `3×3` ANTES × DEPOIS, Janelas Ruído vs. SSVEP e Evento Único em 8 Canais (`2a`, `2b`, `2c`, `2d`)"),
                _code_cell("""
beta_pipe.plot_preprocessing(d, trial=beta_pipe.SAMPLE_TRIAL, show=True);
"""),
            ],
        ),
        (
            "03_classificador_por_frequencia_beta.ipynb",
            [
                _md_cell(
                    "# 03 — Visualizações, `CCA` vs. `FBCCA` em `9, 5 e 3 Canais` e `Hits × Misses` Antes/Depois\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) | **Relatório detalhado:** [`relatorios/03_relatorio_visualizacoes_cca_snr_beta.md`](../../relatorios/03_relatorio_visualizacoes_cca_snr_beta.md)"
                ),
                _code_cell(_NB_BOOT + """
d = beta_pipe.analyze(beta_pipe.preprocess(beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT)))

print(f"S{d.n} — Comparativo Antes (CCA Simples) x Depois (FBCCA c/ car_clean+SSP+Chebyshev) em 2.0s:")
for ck in ("9ch", "5ch", "3ch"):
    print(f"  {ck}: Antes = {d.chan_cca_2s[ck]*100:5.2f}% -> Depois = {d.chan_fbcca_2s[ck]*100:5.2f}%")
print(f"Wide SNR Occipital Média: Antes = {d.wide_occ:.2f} dB -> Depois = {d.wide_occ_clean:.2f} dB (oficial .mat = {beta_pipe._scalar(d.suppl.get('wide_snr')):.2f} dB)")
"""),
                _md_cell("### Figuras `3a`..`3d` e `3e` (`Hits × Misses` Controlado por Frequência-Alvo do Thiago)"),
                _code_cell("""
beta_pipe.plot_visualizations(d, trial=beta_pipe.SAMPLE_TRIAL, show=True);
"""),
            ],
        ),
        (
            "04_extracao_caracteristicas_snr_beta.ipynb",
            [
                _md_cell(
                    "# 04 — Extração das 18 Características (Tempo + Frequência Phinyomark + Ruídos no CSV)\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) + [`src/data/denoising.py`](../../src/data/denoising.py) | **Relatório detalhado:** [`relatorios/04_relatorio_extracao_caracteristicas_ruido_beta.md`](../../relatorios/04_relatorio_extracao_caracteristicas_ruido_beta.md)"
                ),
                _code_cell(_NB_BOOT + """
d = beta_pipe.analyze(beta_pipe.preprocess(beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT)))
feats = beta_pipe.extract_features(d)
summary_s1, df_s1 = beta_pipe.save_subject(d, feats)

# Salva tensor estruturado (trials, canais, 18 features) como em 04-features.ipynb do professor
feat_tensor = np.stack([feats[k] for k in beta_pipe.ALL_18_FEATURES], axis=-1).astype(np.float32)
np.save(beta_pipe.PROCESSED_DIR / "beta_s1_features.npy", feat_tensor)

X_ml_9, y_ml, _ = beta_pipe.extract_ml_feature_vectors(d, d.occ_idx, use_denoised_filterbank=True)
print(f"Tensor beta_s1_features.npy salvo: {feat_tensor.shape} (18 features: {beta_pipe.ALL_18_FEATURES})")
print(f"CSV S{d.n}_features.csv.gz: {df_s1.shape} | NaNs numéricos: {int(np.isnan(feat_tensor).sum())}")
print(f"Vetor ML Denoised+Ruído (9ch): {X_ml_9.shape}")

occ_names = [d.ch_names[i] for i in d.occ_idx]
cols = ["RMS", "WL", "ZC", "FMD", "MMDF", "NOISE_LOW_EOG_DB", "NOISE_HIGH_EMG_DB", "NOISE_INBAND_MEC_DB", "SNR_SB1_DB", "SNR_SB2_DB"]
print("\\nMédia por canal occipital (HIT x MISS pós-limpeza):")
print(df_s1[df_s1.canal.isin(occ_names)].groupby(["canal", "hit_depois_fbcca"])[cols].mean().round(2).to_string())
"""),
                _md_cell("### Decomposição dos Ruídos Transformados em Features e Diagonal `40×40` (`4a`)"),
                _code_cell("""
beta_pipe.plot_stage4_features(d, feats, show=True);
"""),
            ],
        ),
        (
            "05_selecao_tunning_svm_beta.ipynb",
            [
                _md_cell(
                    "# 05 — Visualização (`ECDF`, `ROC AUC`, `PCA`) e Seleção de Características\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) | **Relatório detalhado:** [`relatorios/05_relatorio_populacao_selecao_svm_beta.md`](../../relatorios/05_relatorio_populacao_selecao_svm_beta.md)\n\n"
                    "Alinhado à atualização de `SomeFeatures/05-viz_selection.ipynb` do Prof. Rodrigo Hübner (`ECDF` com `signed_log1p`, ranking quantitativo por `ROC AUC` e comparativo dos 5 seletores incluindo `GenericUnivariateSelect` e `RFE`)."
                ),
                _code_cell(_NB_BOOT + """
d_s1 = beta_pipe.analyze(beta_pipe.preprocess(beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT)))
df_s1 = pd.read_csv(beta_pipe.OUT_DIR / f"S{d_s1.n}_features.csv.gz")

_, auc_df = beta_pipe.plot_ecdf_and_roc_auc(df_s1, d_s1, show=True)
print("Ranking de Separabilidade ROC AUC (Hit vs. Miss pós-limpeza) das 18 Características:")
print(auc_df.to_string(index=False))
"""),
                _md_cell("### Comparativo dos 5 Seletores de Características (`VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `GenericUnivariateSelect`, `RFE`)"),
                _code_cell("""
X_simp_9, y_s1, blk_s1 = beta_pipe.extract_ml_feature_vectors(d_s1, d_s1.occ_idx, use_denoised_filterbank=False)
X_den_9, _, _ = beta_pipe.extract_ml_feature_vectors(d_s1, d_s1.occ_idx, use_denoised_filterbank=True)

res_simp = beta_pipe.evaluate_selectors_and_svm(X_simp_9, y_s1, blk_s1)
res_den = beta_pipe.evaluate_selectors_and_svm(X_den_9, y_s1, blk_s1)
for k in res_den:
    print(f"  {k:40s} | Antes (Simples): {res_simp[k]:6.2f}% -> Depois (car_clean+SSP+Chebyshev+Ruído): {res_den[k]:6.2f}%")
"""),
            ],
        ),
        (
            "06_classificacao_svm_dbafdnet_beta.ipynb",
            [
                _md_cell(
                    "# 06 — Classificação: Normalização (`StandardScaler`), `SVM` e Rede `FB-DB-AFDNet + DIAN` (`LOSO`)\n\n"
                    "> **Motor centralizado:** [`a.py`](../../a.py) + [`src/models/db_afdnet.py`](../../src/models/db_afdnet.py) | **Relatório detalhado:** [`relatorios/06_relatorio_classificacao_svm_dbafdnet_beta.md`](../../relatorios/06_relatorio_classificacao_svm_dbafdnet_beta.md)\n\n"
                    "Implementa o roteiro completo do novo `SomeFeatures/06-classification.ipynb` do Prof. Rodrigo Hübner (*SVM sem normalizar vs. normalizado + revisitação das etapas anteriores em 9, 5 e 3 canais*) somado à **Rede Neural `FB-DB-AFDNet + DIAN` Cross-Subject (`LOSO`)** em `9, 5 e 3` canais."
                ),
                _code_cell(_NB_BOOT + """
d_s1 = beta_pipe.analyze(beta_pipe.preprocess(beta_pipe.load_data(beta_pipe.SAMPLE_SUBJECT)))
X_simp_9, y_s1, blk_s1 = beta_pipe.extract_ml_feature_vectors(d_s1, d_s1.occ_idx, use_denoised_filterbank=False)
X_den_9, _, _ = beta_pipe.extract_ml_feature_vectors(d_s1, d_s1.occ_idx, use_denoised_filterbank=True)

norm_df = beta_pipe.evaluate_normalization_impact_svm(X_simp_9, X_den_9, y_s1, blk_s1)
print("[Etapa 06 — Efeito da Normalização StandardScaler e da Limpeza no SVM (S1, 40 alvos)]:")
print(norm_df.round(2).to_string(index=False))
"""),
                _md_cell("### Sumário Populacional Consolidado (`S1..S10`) e Pesos Espaciais `DIAN` (`LOSO`)"),
                _code_cell("""
summary_df = pd.read_csv(beta_pipe.OUT_DIR / "summary_subjects.csv")
print(beta_pipe.population_report_text(summary_df))

loso_path = beta_pipe.OUT_DIR / "loso_db_afdnet_summary.json"
loso_res = json.loads(loso_path.read_text(encoding="utf-8")) if loso_path.exists() else None
if loso_res:
    occ_names = beta_pipe.OCCIPITAL_9
    att_w = np.array(loso_res["after_9ch"]["channel_attention_weights"]) * 100.0
    print("\\nPesos médios de Atenção por Canal aprendidos pelo bloco DIAN (FB-DB-AFDNet 9ch):")
    for ch_n, w_v in zip(occ_names, att_w):
        print(f"  {ch_n:4s}: {w_v:5.2f}%")

beta_pipe.plot_population_figures(summary_df, d_s1, loso_results=loso_res, show=True);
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


def run_complete_pipeline_and_reports(subjects: Optional[Sequence[int]] = SUBJECTS) -> Dict[str, Any]:
    """Executa centralizadamente Etapas 01 a 06 (Victor + Thiago + atualizações do professor) 100% offline."""
    _ensure_dirs()
    t0 = time.time()
    print("[1/4] Processando sujeitos locais + SVM (9/5/3ch) + Rede FB-DB-AFDNet LOSO (9/5/3ch)...", flush=True)
    summary_df, d_sample, loso_results = run_all_subjects_and_loso(subjects)

    feats_sample = extract_features(d_sample)
    _, df_sample = save_subject(d_sample, feats_sample)

    print("[2/4] Gerando todas as 15 figuras detalhadas em relatorios/figs/ ...", flush=True)
    plot_stage1_overview(summary_df, d_sample, show=False)
    plot_preprocessing(d_sample, trial=SAMPLE_TRIAL, show=False)
    plot_visualizations(d_sample, trial=SAMPLE_TRIAL, show=False)
    plot_stage4_features(d_sample, feats_sample, show=False)
    _, auc_df = plot_ecdf_and_roc_auc(df_sample, d_sample, show=False)
    plot_population_figures(summary_df, d_sample, loso_results=loso_results, show=False)

    print("[3/4] Avaliando seletores e normalização em S1 e gerando os 6 relatórios .md numerados ...", flush=True)
    X_s9_simp, y_s, blk_s = extract_ml_feature_vectors(d_sample, d_sample.occ_idx, use_denoised_filterbank=False)
    X_s64_den, _, _ = extract_ml_feature_vectors(d_sample, list(range(d_sample.n_ch)), use_denoised_filterbank=True)
    X_s9_den, _, _ = extract_ml_feature_vectors(d_sample, d_sample.occ_idx, use_denoised_filterbank=True)

    sel_9_simple = evaluate_selectors_and_svm(X_s9_simp, y_s, blk_s)
    sel_64 = evaluate_selectors_and_svm(X_s64_den, y_s, blk_s)
    sel_9_denoised = evaluate_selectors_and_svm(X_s9_den, y_s, blk_s)
    norm_df = evaluate_normalization_impact_svm(X_s9_simp, X_s9_den, y_s, blk_s)

    md_paths = generate_separated_reports(
        summary_df, d_sample, df_sample, sel_9_simple, sel_9_denoised, sel_64, loso_results,
        auc_df=auc_df, norm_df=norm_df,
    )

    print("[4/4] Gerando e executando os 6 notebooks Jupyter (.ipynb) conectados ao a.py ...", flush=True)
    nb_paths = generate_separated_notebooks()
    gc.collect()

    elapsed = time.time() - t0
    print(f"\nConcluído com sucesso em {elapsed:.1f}s!", flush=True)
    print(f" - {len(md_paths)} relatórios gerados em: {REPORTS_DIR}", flush=True)
    print(f" - {len(nb_paths)} notebooks executados gerados em: {NOTEBOOKS_DIR}", flush=True)
    return {
        "summary_df": summary_df,
        "loso_results": loso_results,
        "auc_df": auc_df,
        "norm_df": norm_df,
        "md_paths": md_paths,
        "nb_paths": nb_paths,
    }




# ============================================================================
# [COLAB FINAL] EXECUÇÃO + PACOTE DE RESULTADOS PARA DOWNLOAD
# ============================================================================
# Os notebooks gerados fazem `import a as beta_pipe`: apontamos para este módulo.
sys.modules.setdefault("a", sys.modules[__name__])


def package_colab_outputs() -> Path:
    import shutil
    import tempfile
    zip_base = PROJECT_ROOT / "OPT098_resultados_colab"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "OPT098_resultados"
        for rel in ("relatorios", "notebooks/tutoriais_beta", "experiments/results/beta_out"):
            src_dir = PROJECT_ROOT / rel
            if src_dir.exists():
                shutil.copytree(src_dir, stage / rel, ignore=shutil.ignore_patterns(".cache"))
        zip_path = Path(shutil.make_archive(str(zip_base), "zip", stage))
    print(f"\n[RESULTADOS] Pacote salvo em: {zip_path} ({zip_path.stat().st_size / 2**20:.1f} MB)", flush=True)
    if IN_COLAB:
        try:
            from google.colab import files
            files.download(str(zip_path))
        except Exception:
            print("  (Baixe manualmente pelo painel 'Arquivos' à esquerda do Colab.)")
    return zip_path


if __name__ == "__main__":
    print(f"[COLAB] Pasta do projeto: {PROJECT_ROOT} | Sujeitos: {N_SUBJECTS} | "
          f"GPU: {'sim' if __import__('torch').cuda.is_available() else 'não'} | "
          f"LOSO: {'pulado' if os.environ.get('BETA_SKIP_LOSO', '0') == '1' else 'ativo'}", flush=True)
    _colab_results = run_complete_pipeline_and_reports()
    package_colab_outputs()
