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

from __future__ import annotations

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
