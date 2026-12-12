# -*- coding: utf-8 -*-
"""
Pipeline completo do dataset BETA (SSVEP, 40 alvos), em um único arquivo.
Segue a estrutura dos notebooks do professor (P300) e inclui o que o projeto precisa:
limpeza (regressão ocular + CAR), banco de filtros Chebyshev, FBCCA e a rede DB-AFDNet.

  1  load_dataset     .mat -> MNE EpochsArray (64 canais)   -> data/processed/sNN-epo.fif
  2  preprocessing    regressão ocular + CAR + filtro       -> data/processed/sNN_clean-epo.fif
                                                              data/processed/sNN_filtered-epo.fif
  3  visualization    média por classe (tempo/PSD)          -> figs/
  4  features         vetor de características              -> data/processed/sNN_features.npz
  5  viz_selection    ECDF, ROC AUC e seletores             -> figs/ + tabela
  6  classification   SVM + normalização                    -> data/processed/sNN_classification.csv

Etapas da pergunta de pesquisa (canais 9/5/3 x janelas 0,3/0,5/0,8/1,0 s):
  7  fbcca            baseline clássico, sem treino         -> data/processed/sNN_fbcca.csv + figs/
  8  neural (LOSO)    DB-AFDNet cross-subject (PyTorch)     -> data/processed/neural_loso.csv + figs/
                      (precisa de >= 3 sujeitos e é pesada; só roda se pedida)

Uso:
  python pipeline_beta_completo.py                          # sujeito 1, etapas 1 a 7
  python pipeline_beta_completo.py --subjects 1 2 3         # vários sujeitos
  python pipeline_beta_completo.py --stages 4 5 6           # só algumas etapas
  python pipeline_beta_completo.py --no-eog --no-car        # desliga a limpeza para comparar; os arquivos ganham
                                                            # sufixo (_noeog, _nocar) e NÃO sobrescrevem os anteriores
  python pipeline_beta_completo.py --subjects 1 2 3 4 5 --stages 8   # LOSO neural (depois das etapas 1, 2 e 7)
  python pipeline_beta_completo.py --raw-dir /caminho/BETA  # pasta com os S*.mat

Diferenças em relação ao P300 do professor (o problema aqui é outro):
  * 40 classes (uma por frequência de estímulo), não hit/miss;
  * 4 blocos x 40 alvos = 160 épocas por sujeito (no P300 eram milhares);
  * por isso a validação das etapas 4-6 é "leave-one-block-out" (treina em 3 blocos, testa em 1).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as funcional
from scipy import io as sio
from scipy import signal
from scipy.signal import sosfiltfilt, welch
from sklearn.feature_selection import (
    RFE,
    GenericUnivariateSelect,
    SelectKBest,
    SelectPercentile,
    VarianceThreshold,
    f_classif,
)
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC

mne.set_log_level("WARNING")

# ----------------------------------------------------------------------------
# Configurações
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"            # onde ficam os S1.mat, S2.mat, ...
OUT_DIR = ROOT / "data" / "processed"      # arquivos intermediários (como a pasta data/ do professor)
FIG_DIR = ROOT / "figs"

FS = 250                                   # taxa de amostragem do BETA
PRE_S = 0.5                                # 0,5 s antes do estímulo em cada época
LATENCY_SAMPLES = 32                       # latência visual (~128 ms) descartada após o início do estímulo
WINDOW_S = 2.0                             # janela de análise (igual para S1-S15 [2 s] e S16-S70 [3 s])

# Canais occipitais usados da etapa 3 em diante (equivalem aos 8 eletrodos do notebook do professor)
CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]

# Etapa 2 - limpeza (feita nos 64 canais, ANTES de recortar os occipitais)
APPLY_EOG_REGRESSION = True                # regressão ocular (Gratton & Coles); desligue com --no-eog
APPLY_CAR = True                           # referência de média comum; desligue com --no-car
FRONTAL_CHANNELS = ["FP1", "FPZ", "FP2", "AF3", "AF4"]   # canais que "enxergam" o olho (usados como referência de EOG)
EOG_CUTOFF_HZ = 7.5                        # piscadas e movimentos oculares vivem abaixo disso
CAR_EXCLUDE = {                            # canais que NÃO entram na média do CAR (olhos, músculo temporal, mastoides)
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F8", "FT7", "FT8", "T7", "T8", "TP7", "TP8",
    "M1", "M2", "CB1", "CB2",
}
SURGE_LIMIT_UV = 200.0                     # surtos musculares/movimento acima disso são comprimidos (ver suppress_surges)
# Filtro passa-banda usado nas etapas 3-6 (o FBCCA e a rede usam o banco de filtros Chebyshev).
# O corte em 64 Hz é o mesmo teto do banco de filtros e deixa de fora o ruído muscular (EMG), que inflaria
# VAR/RMS/WL na etapa 4. Os alvos do BETA (8-15,8 Hz) e seus 2 primeiros harmônicos (até 31,6 Hz) ficam dentro.
# ATENÇÃO: o artigo do BETA (Liu et al., 2020, seção 4.4.2) filtrou 6-80 Hz os métodos SEM banco de filtros
# (CCA etc.). Para reproduzir exatamente o benchmark nas etapas 3-6, troque BP_HIGH para 80.0.
BP_LOW, BP_HIGH, BP_ORDER = 6.0, 64.0, 4
SAMPLE_TRIAL = 0                           # época usada nos gráficos antes x depois

# Etapa 3 (as duas classes comparadas, em Hz)
CLASS_A_HZ, CLASS_B_HZ = 8.0, 15.8

# Etapa 4
WAMP_THRESHOLD_UV = 5.0
HARMONICS = (1, 2)                         # amplitude da FFT na frequência de cada alvo e no 2º harmônico
FREQ_RES = 0.2                             # resolução da FFT com zero-padding (frequências do BETA: passo de 0,2 Hz)

# Etapa 5 (ECDF/AUC precisam de 2 classes: baixas x altas frequências, 80 épocas cada)
GROUP_SPLIT_HZ = 12.0
TOP_N = 16                                 # quantas características mostrar nos gráficos
K_BEST = 100                               # nº de características mantidas pelos seletores

# Etapas 7 e 8 (pergunta de pesquisa)
# Adaptação da DIAN para poucos canais: com 3 canais a atenção por canal comprimia tudo em 1 neurônio
# (3 -> 1 -> 3). Com True, redes com até 5 canais usam camada oculta do tamanho do nº de canais
# (3 -> 3 -> 3, 5 -> 5 -> 5); 9 canais seguem com 9 -> 4 -> 9. Use False para a arquitetura original do artigo.
CHANNEL_ATT_FULL_BELOW = 5                 # (mude para 0 para voltar ao original)
CHANNEL_SETS = {
    "9ch": CHANNELS,
    "5ch": ["POZ", "PO3", "PO4", "OZ", "O1"],
    "3ch": ["O1", "OZ", "O2"],
}
WINDOWS_S = [0.3, 0.5, 0.8, 1.0]           # janelas de análise (s), contadas depois da latência visual
GAZE_SHIFT_S = 0.55                        # tempo de mudança do olhar, usado no cálculo do ITR
N_TARGETS = 40
FB_SUBBANDS = [(8.0, 64.0), (16.0, 64.0), (24.0, 64.0)]   # banco de filtros (Hz) do FBCCA e da rede
CCA_NH = 5                                 # nº de harmônicos nas referências do CCA
LOSO_EPOCHS, LOSO_BATCH_SIZE, LOSO_LR, LOSO_WEIGHT_DECAY, LOSO_SEED = 28, 256, 2.0e-3, 1.0e-3, 42

FALLBACK_CH_NAMES = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
    "CZ", "C2", "C4", "C6", "T8", "M1", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "TP8", "M2", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3",
    "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
]
FALLBACK_FREQS = np.concatenate((np.arange(8.6, 15.8 + 1e-9, 0.2), np.arange(8.0, 8.4 + 1e-9, 0.2)))

SHOW = False
TAG = ""                                    # preenchido em main() conforme --no-eog / --no-car


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def prefixo_bruto(sujeito: int) -> str:
    """Prefixo dos arquivos que NÃO dependem da limpeza (só o 64 canais brutos da etapa 1)."""
    return f"s{sujeito:02d}"


def prefixo_sujeito(sujeito: int) -> str:
    """Prefixo dos arquivos que dependem da limpeza. TAG vale "" (limpeza completa), "_noeog", "_nocar" ou
    "_noeog_nocar": assim rodar com --no-eog/--no-car NÃO sobrescreve os resultados da versão com limpeza."""
    return f"s{sujeito:02d}{TAG}"


def save_fig(figura: plt.Figure, nome_arquivo: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figura.savefig(FIG_DIR / f"{nome_arquivo}.png", dpi=120, bbox_inches="tight")
    if SHOW:
        plt.show()
    plt.close(figura)


def channel_grid(nomes_canais, titulo):
    """Grade de gráficos, um por canal (como o plots_evoked do professor)."""
    n_colunas = 3
    n_linhas = math.ceil(len(nomes_canais) / n_colunas)
    figura, eixos = plt.subplots(n_linhas, n_colunas, figsize=(12, 2.6 * n_linhas), squeeze=False)
    eixos = eixos.ravel()
    for eixo, canal in zip(eixos, nomes_canais):
        eixo.set_title(f"Canal: {canal}", fontsize=9)
        eixo.grid(True, linestyle="--", alpha=0.5)
    for eixo in eixos[len(nomes_canais):]:
        eixo.axis("off")
    figura.suptitle(titulo)
    return figura, eixos[: len(nomes_canais)]


def window_slice(n_amostras_epoca: int) -> slice:
    """Janela de análise: pula a linha de base e a latência visual e pega WINDOW_S segundos.

    ATENÇÃO: em S1-S15 o estímulo dura 2 s. A janela começa 0,128 s DEPOIS do início do estímulo, então
    termina 0,128 s depois do fim dele. Isso é de propósito: o cérebro responde com ~130 ms de atraso, logo
    a resposta aos últimos 0,128 s de estímulo só chega nesse trecho (o artigo do BETA, Liu et al. 2020,
    soma 130 ms de latência às épocas e diz que os 0,5 s finais ainda podem conter SSVEP). Encurtar para
    1,85 s jogaria fora sinal útil. As etapas 7 e 8 usam janelas de até 1,0 s e nunca passam do estímulo."""
    inicio_amostra = int(round(PRE_S * FS)) + LATENCY_SAMPLES
    fim_amostra = inicio_amostra + int(round(WINDOW_S * FS))
    if fim_amostra > n_amostras_epoca:
        raise ValueError(f"Época curta demais ({n_amostras_epoca} amostras) para a janela {inicio_amostra}:{fim_amostra}")
    return slice(inicio_amostra, fim_amostra)


# ----------------------------------------------------------------------------
# Etapa 1 - Carregamento (01_load_dataset)
# ----------------------------------------------------------------------------
def read_mat(caminho: Path):
    """Lê um S*.mat do BETA. Retorna eeg (canais, amostras, blocos, alvos), frequências dos alvos e nomes dos canais."""
    frequencias_alvos, nomes_canais = None, None
    try:
        dados_mat = sio.loadmat(caminho, struct_as_record=False, squeeze_me=True)["data"]
        eeg = np.asarray(dados_mat.EEG, dtype=float)
        try:
            frequencias_alvos = np.asarray(dados_mat.suppl_info.freqs, dtype=float).ravel()
            nomes_canais = [str(linha_canal[3]).strip().upper() for linha_canal in np.asarray(dados_mat.suppl_info.chan, dtype=object)]
        except Exception:
            pass
    except NotImplementedError:  # .mat v7.3 (HDF5)
        import h5py

        with h5py.File(caminho, "r") as arquivo_h5:
            eeg = np.array(arquivo_h5["data"]["EEG"], dtype=float).T

    assert eeg.ndim == 4, f"Esperava (canais, amostras, blocos, alvos), veio {eeg.shape}"
    if frequencias_alvos is None or frequencias_alvos.size != eeg.shape[3]:
        frequencias_alvos = FALLBACK_FREQS
    if nomes_canais is None or len(nomes_canais) != eeg.shape[0]:
        nomes_canais = FALLBACK_CH_NAMES
    return eeg, np.round(frequencias_alvos, 1), nomes_canais


def stage1_load(sujeito: int, pasta_brutos: Path) -> mne.EpochsArray:
    caminho = pasta_brutos / f"S{sujeito}.mat"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não encontrado (use --raw-dir)")
    eeg, frequencias_alvos, nomes_canais = read_mat(caminho)
    n_canais, n_amostras, n_blocos, n_alvos = eeg.shape
    print(f"[S{sujeito}] EEG {eeg.shape} = (canais, amostras, blocos, alvos) | {frequencias_alvos.min():.1f}-{frequencias_alvos.max():.1f} Hz")

    # Guardamos TODOS os 64 canais: a regressão ocular precisa dos canais frontais e o CAR precisa da média
    # de vários canais. Só depois da limpeza (etapa 2) ficamos com os occipitais.
    dados = eeg.transpose(2, 3, 0, 1).reshape(n_blocos * n_alvos, n_canais, n_amostras)   # (épocas, canais, amostras)
    dados = dados * 1e-6                                           # µV -> V (padrão do MNE)

    # metadados: bloco, alvo (classe 0..39) e frequência de cada época
    metadados = pd.DataFrame({
        "block": np.repeat(np.arange(n_blocos), n_alvos),
        "target": np.tile(np.arange(n_alvos), n_blocos),
    })
    metadados["freq"] = frequencias_alvos[metadados["target"]]

    info = mne.create_info(list(nomes_canais), sfreq=FS, ch_types="eeg")
    eventos = np.column_stack([np.arange(len(metadados)) * n_amostras, np.zeros(len(metadados), int), metadados["target"] + 1])
    ids_eventos = {f"{frequencia:.1f}Hz": indice_alvo + 1 for indice_alvo, frequencia in enumerate(frequencias_alvos)}
    epocas = mne.EpochsArray(dados, info, events=eventos, event_id=ids_eventos, tmin=-PRE_S,
                             metadata=metadados, baseline=None)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    epocas.save(OUT_DIR / f"{prefixo_bruto(sujeito)}-epo.fif", overwrite=True)

    # gráfico 1: sinal bruto de uma época (canais occipitais) + espectro médio bruto de cada canal
    posicoes_occipitais = [nomes_canais.index(canal) for canal in CHANNELS]
    sinais_occipitais_uV = dados[:, posicoes_occipitais] * 1e6
    figura, (eixo_sinal, eixo_espectro) = plt.subplots(1, 2, figsize=(14, 5))
    deslocamento_vertical = 4 * sinais_occipitais_uV[0].std()
    for indice_canal, canal in enumerate(CHANNELS):
        eixo_sinal.plot(epocas.times, sinais_occipitais_uV[0, indice_canal] - indice_canal * deslocamento_vertical, lw=0.7)
    eixo_sinal.set_yticks(-np.arange(len(CHANNELS)) * deslocamento_vertical)
    eixo_sinal.set_yticklabels(CHANNELS)
    eixo_sinal.axvline(0, color="red", ls="--", lw=0.8)
    eixo_sinal.set(title=f"S{sujeito}: época 0 bruta (alvo {metadados['freq'].iloc[0]:.1f} Hz)", xlabel="Tempo (s) - 0 = início do estímulo")
    frequencias_hz, densidade_espectral = welch(sinais_occipitais_uV, fs=FS, nperseg=2 * FS, axis=-1)
    for indice_canal, canal in enumerate(CHANNELS):
        eixo_espectro.semilogy(frequencias_hz, densidade_espectral.mean(axis=0)[indice_canal], lw=0.9, label=canal)
    eixo_espectro.set(title="Espectro médio bruto (todas as épocas)", xlabel="Frequência (Hz)", ylabel="µV²/Hz", xlim=(0, 100))
    eixo_espectro.legend(fontsize=7, ncol=3)
    figura.tight_layout()
    save_fig(figura, f"{prefixo_bruto(sujeito)}_1_sinal_bruto")
    print(f"[S{sujeito}] {len(epocas)} épocas ({n_blocos} blocos x {n_alvos} alvos), {n_canais} canais salvas")
    return epocas


# ----------------------------------------------------------------------------
# Etapa 2 - Tratamento dos dados (02_preprocessing): limpeza + filtro
# ----------------------------------------------------------------------------
# O que cada passo faz, em uma frase:
#   * canais ruins  : acha canais mortos/soltos para não deixá-los contaminar os outros;
#   * regressão ocular: estima o quanto do olho (piscadas) "vaza" em cada canal e subtrai;
#   * CAR           : subtrai de todos os canais a média de vários canais (ruído comum a todos);
#   * filtro        : mantém só a faixa de frequência do SSVEP.
# Tudo isso é feito com os 64 canais e só depois ficamos com os occipitais.
#
# O QUE O DATASET JÁ TRAZ (Liu et al., 2020, seções 2.5-2.6): hardware 0,15-200 Hz com notch de 50 Hz, referência
# no vértice (Cz), e um passa-banda de 3-100 Hz com fase zero aplicado antes de cortar as épocas e reamostrar
# para 250 Hz. Consequências: (1) o que fazemos aqui é uma SEGUNDA filtragem (o professor também refiltra o
# P300, que já vinha filtrado); (2) a deriva e as piscadas mais lentas (< 3 Hz) já foram removidas, então a
# regressão ocular só age entre 3 e 7,5 Hz; (3) o CAR faz sentido porque todos os canais compartilham a
# mesma referência Cz.
def detect_bad_channels(sinais_uV: np.ndarray, nomes_canais, limite_z: float = 4.0) -> np.ndarray:
    """Marca canais mortos (ex.: Cz, a referência física, fica ~0 µV) ou soltos (ex.: M1 com centenas de µV).

    sinais_uV: (épocas, canais, amostras) em µV. Retorna um vetor booleano, True = canal ruim.
    """
    # desvio-padrão "típico" de cada canal (mediana entre as épocas)
    desvio_padrao_por_canal = np.median(sinais_uV.std(axis=-1), axis=0)
    # 1) canal morto: quase sem variação em relação ao canal típico
    canais_mortos = desvio_padrao_por_canal < 0.05 * np.median(desvio_padrao_por_canal)
    # 2) canal discrepante: z-score robusto (mediana/MAD) do log do desvio-padrão fora de +-z_limit
    log_desvio_padrao = np.log(desvio_padrao_por_canal + 1e-12)
    desvio_robusto = np.median(np.abs(log_desvio_padrao - np.median(log_desvio_padrao))) * 1.4826 + 1e-12
    canais_discrepantes = np.abs((log_desvio_padrao - np.median(log_desvio_padrao)) / desvio_robusto) > limite_z
    return canais_mortos | canais_discrepantes


def suppress_surges(sinais_uV: np.ndarray, canais_ruins: np.ndarray, limit_uv: float = SURGE_LIMIT_UV):
    """Comprime (não apaga) picos enormes causados por músculo ou movimento brusco.

    POR QUE ANTES DA REGRESSÃO? A regressão é de mínimos quadrados, e mínimos quadrados são muito sensíveis a
    valores extremos: um único movimento de 500 µV pode distorcer os coeficientes de vazamento de todas as épocas.

    COMO: para cada canal definimos um limiar (o maior entre 0,65*limite e 5x o desvio típico do canal).
    Dentro do limiar o sinal não muda. Acima dele o excesso é comprimido suavemente com tanh, então o pico
    continua com o mesmo sinal (positivo/negativo) e os cruzamentos por zero não se deslocam (a fase se preserva).
    Canais ruins não são mexidos. Retorna (X_novo, nº de épocas afetadas).
    """
    mediana = np.median(sinais_uV, axis=-1, keepdims=True)
    desvio_robusto = np.median(np.abs(sinais_uV - mediana), axis=-1, keepdims=True) * 1.4826 + 1e-6   # desvio típico robusto
    limiar = np.maximum(0.65 * limit_uv, 5.0 * desvio_robusto)
    centrado = sinais_uV - mediana
    excede = (np.abs(centrado) > limiar) & (~canais_ruins)[None, :, None]
    if not excede.any():
        return sinais_uV, 0
    excesso = np.abs(centrado) - limiar
    escala = 0.25 * limiar
    comprimido = np.sign(centrado) * (limiar + escala * np.tanh(excesso / escala))
    return np.where(excede, mediana + comprimido, sinais_uV), int(excede.any(axis=(1, 2)).sum())


def remove_eog_regression(sinais_uV: np.ndarray, nomes_canais, canais_ruins: np.ndarray):
    """Regressão ocular de Gratton & Coles.

    IDEIA: quando o voluntário pisca ou mexe os olhos, o potencial elétrico do olho se espalha pelo
    escalpo e aparece, atenuado, em TODOS os canais. Os canais frontais (FP1, FPZ, FP2, AF3, AF4)
    são os que mais "veem" o olho, então servem como medida do EOG. Para cada canal, descobrimos
    por mínimos quadrados quanto de cada canal frontal está misturado nele (o coeficiente de vazamento) e
    subtraímos essa parte:

        canal_limpo = canal - coeficiente * frontais        (só na faixa lenta, abaixo de 7,5 Hz)

    Por que só abaixo de 7,5 Hz? Piscadas são lentas (poucos Hz). Se regredíssemos o sinal inteiro,
    levaríamos junto o SSVEP que também aparece nos canais frontais (8-16 Hz), degradando o sinal.

    Retorna (X_limpo, eog_estimado, % da variância lenta explicada pelos canais frontais).
    """
    n_epocas, n_canais, n_amostras = sinais_uV.shape
    posicoes_frontais = [nomes_canais.index(canal) for canal in FRONTAL_CHANNELS if canal in nomes_canais]
    if len(posicoes_frontais) < 2:
        print("  (regressão ocular ignorada: canais frontais não encontrados)")
        return sinais_uV, np.zeros_like(sinais_uV), 0.0

    # 1) parte lenta de todos os canais (passa-baixa < 7,5 Hz)
    secoes_filtro = signal.butter(4, EOG_CUTOFF_HZ, btype="lowpass", fs=FS, output="sos")
    sinais_lentos_uV = sosfiltfilt(secoes_filtro, sinais_uV, axis=-1)

    # 2) empilha todas as épocas lado a lado: cada canal vira uma linha longa (canais, épocas*amostras)
    referencia_eog = sinais_lentos_uV[:, posicoes_frontais, :].transpose(1, 0, 2).reshape(len(posicoes_frontais), -1)    # referência de EOG (frontais)
    sinais_lentos_empilhados = sinais_lentos_uV.transpose(1, 0, 2).reshape(n_canais, -1)                          # todos os canais
    referencia_eog = referencia_eog - referencia_eog.mean(axis=1, keepdims=True)
    sinais_lentos_empilhados = sinais_lentos_empilhados - sinais_lentos_empilhados.mean(axis=1, keepdims=True)

    # 3) mínimos quadrados: coef = Y E^T (E E^T + lambda I)^-1   (Y = sinais_lentos_empilhados, E = referencia_eog)
    #    ->   coeficientes_vazamento tem forma (canais, frontais)
    #    (o termo lambda*I é uma pequena regularização para a inversão ser estável)
    coeficientes_vazamento = (sinais_lentos_empilhados @ referencia_eog.T) @ np.linalg.inv(referencia_eog @ referencia_eog.T + 1e-3 * np.eye(len(posicoes_frontais)))

    # 4) EOG estimado em cada canal = coeficientes_vazamento * frontais; volta ao formato (épocas, canais, amostras)
    eog_estimado = (coeficientes_vazamento @ referencia_eog).reshape(n_canais, n_epocas, n_amostras).transpose(1, 0, 2)

    # quanto da parte lenta dos canais "normais" os frontais explicam (diagnóstico)
    posicoes_canais_normais = [posicao for posicao in range(n_canais) if not canais_ruins[posicao] and posicao not in posicoes_frontais]
    variancia_explicada_pct = 100 * np.sum((coeficientes_vazamento @ referencia_eog)[posicoes_canais_normais] ** 2) / (np.sum(sinais_lentos_empilhados[posicoes_canais_normais] ** 2) + 1e-12)

    # 5) subtrai do sinal original (só a parte lenta estimada é removida; o resto fica intacto)
    return sinais_uV - eog_estimado, eog_estimado, float(variancia_explicada_pct)


def apply_car(sinais_uV: np.ndarray, nomes_canais, canais_ruins: np.ndarray):
    """CAR (Common Average Reference): subtrai de cada canal a média de vários canais.

    IDEIA: o BETA foi gravado com todos os canais medidos contra um mesmo eletrodo de referência (Cz).
    Qualquer ruído que entra por essa referência, ou que é grande e comum a todo o escalpo (rede
    elétrica, movimento do cabo), aparece IGUAL em todos os canais. Tirando a média, esse ruído
    comum desaparece e sobra a atividade local (o SSVEP é forte no occipital e fraco no resto).

        canal_CAR = canal - média(canais bons)

    Cuidados: a média NÃO pode incluir canais ruins, oculares, musculares (temporais) nem mastoides,
    senão importaríamos o ruído deles para todos os canais. E só vale com muitos canais: com 3
    canais occipitais, a média seria quase o próprio SSVEP e a subtração o cancelaria.

    Retorna (X_com_CAR, sinal_de_referência_subtraído, lista de canais usados na média).
    """
    desvio_padrao_por_canal = sinais_uV.std(axis=(0, 2))
    posicoes_canais_bons = [posicao for posicao, nome_canal in enumerate(nomes_canais)
          if nome_canal not in CAR_EXCLUDE and not canais_ruins[posicao] and desvio_padrao_por_canal[posicao] <= 3 * np.median(desvio_padrao_por_canal)]
    if len(nomes_canais) < 32 or len(posicoes_canais_bons) < 16:
        print("  (CAR ignorado: poucos canais bons para uma média confiável)")
        return sinais_uV, np.zeros((len(sinais_uV), 1, sinais_uV.shape[-1])), posicoes_canais_bons
    sinal_de_referencia = sinais_uV[:, posicoes_canais_bons, :].mean(axis=1, keepdims=True)                 # (épocas, 1, amostras)
    return sinais_uV - sinal_de_referencia, sinal_de_referencia, posicoes_canais_bons


def stage2_preprocess(sujeito: int) -> mne.EpochsArray:
    epocas = mne.read_epochs(OUT_DIR / f"{prefixo_bruto(sujeito)}-epo.fif", preload=True)     # 64 canais (brutos)
    nomes_canais = epocas.ch_names
    sinais_brutos_uV = epocas.get_data() * 1e6                                              # µV
    print(f"[S{sujeito}] limpeza: regressão ocular={'sim' if APPLY_EOG_REGRESSION else 'não'}, CAR={'sim' if APPLY_CAR else 'não'}")

    # --- limpeza nos 64 canais -------------------------------------------------------
    canais_ruins = detect_bad_channels(sinais_brutos_uV, nomes_canais)
    print(f"  canais ruins: {[nome_canal for nome_canal, e_ruim in zip(nomes_canais, canais_ruins) if e_ruim] or 'nenhum'}")

    # surtos fortes são comprimidos ANTES da regressão, para não distorcerem os mínimos quadrados
    sinais_sem_surtos_uV, n_epocas_com_surtos = suppress_surges(sinais_brutos_uV, canais_ruins)
    print(f"  surtos > {SURGE_LIMIT_UV:g} µV: {n_epocas_com_surtos} época(s) afetada(s)")

    sinais_apos_regressao_uV, eog_estimado, variancia_explicada_pct = (sinais_sem_surtos_uV, np.zeros_like(sinais_brutos_uV), 0.0)
    if APPLY_EOG_REGRESSION:
        sinais_apos_regressao_uV, eog_estimado, variancia_explicada_pct = remove_eog_regression(sinais_sem_surtos_uV, nomes_canais, canais_ruins)
        print(f"  regressão ocular: frontais explicam {variancia_explicada_pct:.1f}% da variância lenta (< {EOG_CUTOFF_HZ} Hz)")

    sinais_apos_car_uV, sinal_de_referencia, canais_usados_no_car = (sinais_apos_regressao_uV, np.zeros((len(sinais_brutos_uV), 1, sinais_brutos_uV.shape[-1])), [])
    if APPLY_CAR:
        sinais_apos_car_uV, sinal_de_referencia, canais_usados_no_car = apply_car(sinais_apos_regressao_uV, nomes_canais, canais_ruins)
        print(f"  CAR: média de {len(canais_usados_no_car)} canais")

    # --- fica só com os occipitais e salva (sem filtro: o banco de filtros das etapas 7-8 parte daqui) ---
    posicoes_canais = [nomes_canais.index(nome_canal) for nome_canal in CHANNELS]
    info_occipitais = mne.create_info(CHANNELS, sfreq=FS, ch_types="eeg")

    def occipital_epochs(sinais_uV):
        return mne.EpochsArray(sinais_uV[:, posicoes_canais] * 1e-6, info_occipitais, events=epocas.events, event_id=epocas.event_id,
                               tmin=epocas.tmin, metadata=epocas.metadata, baseline=None)

    epocas_brutas_occipitais, epocas_limpas_occipitais = occipital_epochs(sinais_brutos_uV), occipital_epochs(sinais_apos_car_uV)
    epocas_limpas_occipitais.save(OUT_DIR / f"{prefixo_sujeito(sujeito)}_clean-epo.fif", overwrite=True)

    # --- filtro passa-banda (etapas 3-6) ----------------------------------------------
    epocas_filtradas = epocas_limpas_occipitais.copy().filter(
        l_freq=BP_LOW, h_freq=BP_HIGH, method="iir", phase="zero",
        iir_params=dict(order=BP_ORDER, ftype="butter"),
    )
    epocas_filtradas.save(OUT_DIR / f"{prefixo_sujeito(sujeito)}_filtered-epo.fif", overwrite=True)

    # --- gráficos --------------------------------------------------------------------
    tempo_s = epocas.times
    frequencia_hz = epocas.metadata["freq"].iloc[SAMPLE_TRIAL]
    indice_epoca_exemplo = SAMPLE_TRIAL
    posicao_oz = nomes_canais.index("OZ")

    # 2a) como a limpeza age: 4 painéis
    figura, eixos_limpeza = plt.subplots(2, 2, figsize=(14, 8))
    posicao_frontal = nomes_canais.index(FRONTAL_CHANNELS[0]) if FRONTAL_CHANNELS[0] in nomes_canais else 0
    secoes_filtro = signal.butter(4, EOG_CUTOFF_HZ, btype="lowpass", fs=FS, output="sos")
    eixos_limpeza[0, 0].plot(tempo_s, sinais_brutos_uV[indice_epoca_exemplo, posicao_frontal], color="0.65", label=f"{nomes_canais[posicao_frontal]} bruto")
    eixos_limpeza[0, 0].plot(tempo_s, sosfiltfilt(secoes_filtro, sinais_brutos_uV[indice_epoca_exemplo, posicao_frontal]), color="tab:red", label=f"{nomes_canais[posicao_frontal]} < {EOG_CUTOFF_HZ} Hz (a 'referência de olho')")
    eixos_limpeza[0, 0].set(title="1) O canal frontal enxerga o olho (parte lenta)", xlabel="Tempo (s)", ylabel="µV")
    eixos_limpeza[0, 0].legend(fontsize=8)

    eixos_limpeza[0, 1].plot(tempo_s, sinais_brutos_uV[indice_epoca_exemplo, posicao_oz], color="0.65", label="OZ bruto")
    eixos_limpeza[0, 1].plot(tempo_s, sinais_apos_regressao_uV[indice_epoca_exemplo, posicao_oz], color="tab:blue", lw=0.9, label="OZ depois da regressão")
    eixos_limpeza[0, 1].plot(tempo_s, eog_estimado[indice_epoca_exemplo, posicao_oz], color="tab:red", lw=1.2, label="o que foi subtraído")
    eixos_limpeza[0, 1].set(title=f"2) Regressão ocular em OZ (frontais explicam {variancia_explicada_pct:.1f}% da parte lenta)", xlabel="Tempo (s)", ylabel="µV")
    eixos_limpeza[0, 1].legend(fontsize=8)

    eixos_limpeza[1, 0].plot(tempo_s, sinal_de_referencia[indice_epoca_exemplo, 0], color="tab:orange", lw=0.9, label=f"referência do CAR (média de {len(canais_usados_no_car)} canais)")
    eixos_limpeza[1, 0].plot(tempo_s, sinais_apos_regressao_uV[indice_epoca_exemplo, posicao_oz], color="0.65", lw=0.9, label="OZ antes do CAR")
    eixos_limpeza[1, 0].plot(tempo_s, sinais_apos_car_uV[indice_epoca_exemplo, posicao_oz], color="tab:blue", lw=0.9, label="OZ depois do CAR")
    eixos_limpeza[1, 0].set(title="3) CAR: tira de OZ o que é comum a todo o escalpo", xlabel="Tempo (s)", ylabel="µV")
    eixos_limpeza[1, 0].legend(fontsize=8)

    for sinais_da_etapa, cor, rotulo in ((sinais_brutos_uV, "0.6", "bruto"), (sinais_apos_regressao_uV, "tab:red", "após regressão"), (sinais_apos_car_uV, "tab:blue", "após regressão + CAR")):
        frequencias_hz, densidade_espectral = welch(sinais_da_etapa[:, posicao_oz], fs=FS, nperseg=2 * FS)
        eixos_limpeza[1, 1].semilogy(frequencias_hz, densidade_espectral.mean(axis=0), color=cor, label=rotulo)
    eixos_limpeza[1, 1].axvspan(8, 16, color="green", alpha=0.08, label="alvos do BETA (8-15,8 Hz)")
    eixos_limpeza[1, 1].set(title="4) Espectro médio de OZ", xlabel="Frequência (Hz)", ylabel="µV²/Hz", xlim=(0, 40))
    eixos_limpeza[1, 1].legend(fontsize=8)
    for eixo in eixos_limpeza.ravel():
        eixo.grid(True, linestyle="--", alpha=0.4)
    figura.suptitle(f"S{sujeito}: efeito da limpeza (época {indice_epoca_exemplo}, alvo {frequencia_hz:.1f} Hz)")
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_2a_limpeza_regressao_car")

    # 2b) antes x depois do tratamento completo (limpeza + filtro) em cada canal occipital
    antes = epocas_brutas_occipitais.get_data()[indice_epoca_exemplo] * 1e6
    depois = epocas_filtradas.get_data()[indice_epoca_exemplo] * 1e6
    figura, eixos = channel_grid(CHANNELS, f"S{sujeito}, época {indice_epoca_exemplo} (alvo {frequencia_hz:.1f} Hz): bruto (cinza) x tratado (azul)")
    for indice_canal, eixo in enumerate(eixos):
        eixo.plot(tempo_s, antes[indice_canal], color="0.65", lw=0.8)
        eixo.plot(tempo_s, depois[indice_canal], color="tab:blue", lw=0.9)
        eixo.set_xlabel("Tempo (s)")
        eixo.set_ylabel("µV")
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_2b_antes_depois_tratamento")

    # 2c) espectro médio (todas as épocas) antes x depois do tratamento, por canal
    frequencias_hz, densidade_antes = welch(epocas_brutas_occipitais.get_data() * 1e6, fs=FS, nperseg=2 * FS, axis=-1)
    _, densidade_depois = welch(epocas_filtradas.get_data() * 1e6, fs=FS, nperseg=2 * FS, axis=-1)
    figura, eixos = channel_grid(CHANNELS, f"S{sujeito}: espectro médio antes (cinza) x depois (azul) do tratamento")
    for indice_canal, eixo in enumerate(eixos):
        eixo.semilogy(frequencias_hz, densidade_antes.mean(axis=0)[indice_canal], color="0.6")
        eixo.semilogy(frequencias_hz, densidade_depois.mean(axis=0)[indice_canal], color="tab:blue")
        eixo.axvspan(BP_LOW, BP_HIGH, color="tab:blue", alpha=0.06)
        eixo.set_xlim(0, 100)
        eixo.set_xlabel("Frequência (Hz)")
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_2c_espectro_antes_depois")
    return epocas_filtradas


# ----------------------------------------------------------------------------
# Etapa 3 - Visualização (03_visualization)
# ----------------------------------------------------------------------------
def stage3_visualize(sujeito: int) -> None:
    epocas = mne.read_epochs(OUT_DIR / f"{prefixo_sujeito(sujeito)}_filtered-epo.fif", preload=True)
    frequencia_por_epoca = epocas.metadata["freq"].to_numpy()
    sinais_uV = epocas.get_data() * 1e6
    janela_amostras = window_slice(sinais_uV.shape[-1])
    classes_comparadas = [(CLASS_A_HZ, "tab:blue"), (CLASS_B_HZ, "tab:red")]

    # (a) média no tempo de cada classe, por canal
    figura, eixos = channel_grid(CHANNELS, f"S{sujeito}: média das épocas de {CLASS_A_HZ} Hz (azul) e {CLASS_B_HZ} Hz (vermelho)")
    for frequencia_hz, cor in classes_comparadas:
        media_da_classe = sinais_uV[np.isclose(frequencia_por_epoca, frequencia_hz)].mean(axis=0)
        for indice_canal, eixo in enumerate(eixos):
            eixo.plot(epocas.times, media_da_classe[indice_canal], color=cor, lw=0.9, label=f"{frequencia_hz:.1f} Hz")
            eixo.set_xlim(0.0, 1.5)
            eixo.set_xlabel("Tempo (s)")
            eixo.set_ylabel("µV")
    eixos[0].legend(fontsize=8)
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_3a_media_tempo")

    # (b) espectro (Welch) de cada classe: o pico do SSVEP aparece na frequência do alvo e nos harmônicos
    figura, eixos = channel_grid(CHANNELS, f"S{sujeito}: espectro médio de {CLASS_A_HZ} Hz (azul) e {CLASS_B_HZ} Hz (vermelho)")
    for frequencia_hz, cor in classes_comparadas:
        frequencias_hz, densidade_espectral = welch(sinais_uV[np.isclose(frequencia_por_epoca, frequencia_hz)][:, :, janela_amostras], fs=FS, nperseg=int(WINDOW_S * FS), nfft=int(FS / FREQ_RES), axis=-1)
        densidade_espectral = densidade_espectral.mean(axis=0)
        for indice_canal, eixo in enumerate(eixos):
            eixo.plot(frequencias_hz, densidade_espectral[indice_canal], color=cor, lw=0.9)
            for harmonico in HARMONICS:
                eixo.axvline(harmonico * frequencia_hz, color=cor, ls=":", lw=0.8)
            eixo.set_xlim(5, 35)
            eixo.set_xlabel("Frequência (Hz)")
            eixo.set_ylabel("µV²/Hz")
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_3b_espectro")

    # (c) média de todos os eletrodos x uma única época (as duas classes)
    figura, eixos = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for frequencia_hz, cor in classes_comparadas:
        epocas_da_classe = sinais_uV[np.isclose(frequencia_por_epoca, frequencia_hz)]
        eixos[0].plot(epocas.times, epocas_da_classe.mean(axis=(0, 1)), color=cor, lw=0.9, label=f"{frequencia_hz:.1f} Hz")
        eixos[1].plot(epocas.times, epocas_da_classe[0, CHANNELS.index("OZ")], color=cor, lw=0.9, label=f"{frequencia_hz:.1f} Hz")
    eixos[0].set_title("Média de todos os eletrodos e de todas as épocas da classe")
    eixos[1].set_title("Uma única época, canal OZ")
    for eixo in eixos:
        eixo.set(xlim=(0.0, 1.5), xlabel="Tempo (s)", ylabel="µV")
        eixo.grid(True, linestyle="--", alpha=0.5)
        eixo.legend()
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_3c_media_canais_e_epoca_unica")

    # (d) matriz alvo real x frequência candidata: a diagonal mostra que o SSVEP aparece no alvo certo
    alvo_de_cada_epoca = epocas.metadata["target"].to_numpy()
    n_pontos_fft = int(FS / FREQ_RES)
    amplitude_fft = np.abs(np.fft.rfft(sinais_uV[:, :, janela_amostras], n=n_pontos_fft, axis=-1)) / (janela_amostras.stop - janela_amostras.start)
    frequencia_de_cada_alvo = np.array([frequencia_por_epoca[alvo_de_cada_epoca == indice_alvo][0] for indice_alvo in range(alvo_de_cada_epoca.max() + 1)])
    ordem_por_frequencia = np.argsort(frequencia_de_cada_alvo)
    posicoes_fft = [int(round(frequencia_de_cada_alvo[indice_alvo] * n_pontos_fft / FS)) for indice_alvo in ordem_por_frequencia]
    matriz_alvo_x_candidata = np.array([[amplitude_fft[alvo_de_cada_epoca == alvo_real][:, :, posicao_fft].mean() for posicao_fft in posicoes_fft] for alvo_real in ordem_por_frequencia])
    matriz_alvo_x_candidata = matriz_alvo_x_candidata / matriz_alvo_x_candidata.max(axis=1, keepdims=True)
    figura, eixo = plt.subplots(figsize=(7, 6))
    imagem = eixo.imshow(matriz_alvo_x_candidata, origin="lower", aspect="auto", cmap="viridis",
                   extent=[frequencia_de_cada_alvo[ordem_por_frequencia[0]], frequencia_de_cada_alvo[ordem_por_frequencia[-1]], frequencia_de_cada_alvo[ordem_por_frequencia[0]], frequencia_de_cada_alvo[ordem_por_frequencia[-1]]])
    eixo.set(xlabel="Frequência candidata (Hz)", ylabel="Frequência estimulada (Hz)",
           title=f"S{sujeito}: amplitude média na frequência candidata\n(cada linha dividida pelo seu máximo)")
    figura.colorbar(imagem, ax=eixo)
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_3d_matriz_alvo_x_candidata")


# ----------------------------------------------------------------------------
# Etapa 4 - Características (04-features)
# ----------------------------------------------------------------------------
# Domínio do tempo (Phinyomark et al., 2008) - todas operam no último eixo (amostras)
def amplitude_willison(sinal):
    return np.sum(np.abs(np.diff(sinal, axis=-1)) > WAMP_THRESHOLD_UV, axis=-1)


def variancia(sinal):
    return np.sum(sinal ** 2, axis=-1) / (sinal.shape[-1] - 1)


def raiz_media_quadratica(sinal):
    return np.sqrt(np.mean(sinal ** 2, axis=-1))


def comprimento_da_forma_de_onda(sinal):
    return np.sum(np.abs(np.diff(sinal, axis=-1)), axis=-1)


def cruzamentos_por_zero(sinal):
    return np.sum(sinal[..., :-1] * sinal[..., 1:] <= 0, axis=-1)


# Domínio da frequência - w = FFT do sinal (rfft), f = vetor de frequências
def densidade_espectral_potencia(espectro_fft):
    return np.abs(espectro_fft) ** 2


def frequencia_mediana(espectro_fft):
    return np.sum(densidade_espectral_potencia(espectro_fft), axis=-1) / 2


def frequencia_media(espectro_fft, frequencias_hz):
    return np.sum(frequencias_hz * densidade_espectral_potencia(espectro_fft), axis=-1) / np.sum(densidade_espectral_potencia(espectro_fft), axis=-1)


def frequencia_mediana_modificada(espectro_fft):
    return np.sum(np.abs(espectro_fft), axis=-1) / 2


def frequencia_media_modificada(espectro_fft, frequencias_hz):
    return np.sum(frequencias_hz * np.abs(espectro_fft), axis=-1) / np.sum(np.abs(espectro_fft), axis=-1)


def extract_features(sinais_uV: np.ndarray, nomes_canais, frequencias_alvos: np.ndarray):
    """sinais_uV: (épocas, canais, amostras) em µV. Retorna matriz (épocas, canais*características) e os nomes."""
    n_epocas, n_canais, n_amostras_janela = sinais_uV.shape

    # 4.1 características genéricas do professor (tempo + frequência), por canal
    espectro_fft = np.fft.rfft(sinais_uV, axis=-1)
    frequencias_hz = np.fft.rfftfreq(n_amostras_janela, d=1 / FS)
    # Siglas do professor (Phinyomark et al., 2008) que aparecem nos nomes das características:
    #   wamp = amplitude de Willison (nº de saltos > limiar)   var  = variância            rms = raiz da média dos quadrados
    #   wl   = comprimento da forma de onda                    zc   = cruzamentos por zero
    #   fmd  = frequência mediana   fmn = frequência média   mmdf/mmnf = versões "modificadas" (usam |FFT| em vez de potência)
    caracteristicas_genericas = {
        "wamp": amplitude_willison(sinais_uV), "var": variancia(sinais_uV), "rms": raiz_media_quadratica(sinais_uV), "wl": comprimento_da_forma_de_onda(sinais_uV), "zc": cruzamentos_por_zero(sinais_uV),
        "fmd": frequencia_mediana(espectro_fft), "fmn": frequencia_media(espectro_fft, frequencias_hz), "mmdf": frequencia_mediana_modificada(espectro_fft), "mmnf": frequencia_media_modificada(espectro_fft, frequencias_hz),
    }
    matriz_genericas = np.stack(list(caracteristicas_genericas.values()), axis=-1)                 # (épocas, canais, caract.)
    matriz_genericas = matriz_genericas.reshape(n_epocas, -1)                                        # canal 1: todas, canal 2: todas, ...
    nomes_caracteristicas = [f"{nome_caracteristica}_{canal}" for canal in nomes_canais for nome_caracteristica in caracteristicas_genericas]

    # 4.2 amplitude da FFT em cada frequência-alvo (e harmônico): o que realmente identifica o alvo no SSVEP
    n_pontos_fft = int(FS / FREQ_RES)
    amplitude_fft = np.abs(np.fft.rfft(sinais_uV, n=n_pontos_fft, axis=-1)) / n_amostras_janela
    posicoes_fft_por_harmonico = [[int(round(harmonico * frequencia_alvo * n_pontos_fft / FS)) for frequencia_alvo in frequencias_alvos] for harmonico in HARMONICS]
    matriz_amplitudes_fft = np.stack([amplitude_fft[:, :, posicoes_harmonico] for posicoes_harmonico in posicoes_fft_por_harmonico], axis=2)             # (épocas, canais, harmônicos, alvos)
    matriz_amplitudes_fft = matriz_amplitudes_fft.reshape(n_epocas, -1)
    nomes_caracteristicas += [f"amp{harmonico}_{frequencia_alvo:.1f}Hz_{canal}" for canal in nomes_canais for harmonico in HARMONICS for frequencia_alvo in frequencias_alvos]

    return np.hstack([matriz_genericas, matriz_amplitudes_fft]), np.array(nomes_caracteristicas)


def stage4_features(sujeito: int) -> None:
    epocas = mne.read_epochs(OUT_DIR / f"{prefixo_sujeito(sujeito)}_filtered-epo.fif", preload=True)
    metadados = epocas.metadata
    sinais_janela_uV = epocas.get_data() * 1e6
    sinais_janela_uV = sinais_janela_uV[:, :, window_slice(sinais_janela_uV.shape[-1])]

    frequencias_alvos = np.array([metadados.loc[metadados["target"] == indice_alvo, "freq"].iloc[0] for indice_alvo in range(metadados["target"].max() + 1)])
    matriz_caracteristicas, nomes_caracteristicas = extract_features(sinais_janela_uV, epocas.ch_names, frequencias_alvos)
    rotulos_alvo = metadados["target"].to_numpy()
    blocos = metadados["block"].to_numpy()
    print(f"[S{sujeito}] janela {sinais_janela_uV.shape} -> características {matriz_caracteristicas.shape} ({len(set(nome_caracteristica.split('_')[0] for nome_caracteristica in nomes_caracteristicas))} tipos)")
    np.savez(OUT_DIR / f"{prefixo_sujeito(sujeito)}_features.npz", caracteristicas=matriz_caracteristicas, rotulos=rotulos_alvo, blocos=blocos,
             frequencias_alvos=frequencias_alvos, nomes=nomes_caracteristicas)

    # gráfico 4a: vetor de características padronizado (linhas = épocas ordenadas por frequência-alvo)
    caracteristicas_padronizadas = StandardScaler().fit_transform(matriz_caracteristicas)
    n_canais = len(epocas.ch_names)
    n_caract_espectrais = n_canais * len(HARMONICS) * len(frequencias_alvos)
    n_caract_genericas = matriz_caracteristicas.shape[1] - n_caract_espectrais
    figura, eixos = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [3, 1.4]})
    imagem = eixos[0].imshow(caracteristicas_padronizadas[np.argsort(frequencias_alvos[rotulos_alvo], kind="stable")], aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    eixos[0].axvline(n_caract_genericas - 0.5, color="k", lw=1)
    eixos[0].set(title=f"S{sujeito}: vetor de características (z-score)", xlabel=f"característica (esquerda da linha: {n_caract_genericas} genéricas; direita: amplitudes nos alvos)",
                ylabel="época (ordenada pela frequência do alvo)")
    figura.colorbar(imagem, ax=eixos[0])

    # gráfico 4b: amplitude na frequência certa x nas demais frequências, por canal
    amplitudes_primeiro_harmonico = matriz_caracteristicas[:, n_caract_genericas:].reshape(len(rotulos_alvo), n_canais, len(HARMONICS), len(frequencias_alvos))[:, :, 0, :]
    amplitude_no_alvo_correto = amplitudes_primeiro_harmonico[np.arange(len(rotulos_alvo)), :, rotulos_alvo]                               # (épocas, canais)
    amplitude_nos_outros_alvos = (amplitudes_primeiro_harmonico.sum(axis=-1) - amplitude_no_alvo_correto) / (len(frequencias_alvos) - 1)
    posicoes_barras = np.arange(n_canais)
    eixos[1].bar(posicoes_barras - 0.2, amplitude_no_alvo_correto.mean(axis=0), 0.4, label="no alvo correto", color="tab:green")
    eixos[1].bar(posicoes_barras + 0.2, amplitude_nos_outros_alvos.mean(axis=0), 0.4, label="nos outros 39 alvos", color="0.6")
    eixos[1].set_xticks(posicoes_barras)
    eixos[1].set_xticklabels(epocas.ch_names, rotation=45)
    eixos[1].set(title="Amplitude média (1º harmônico)", ylabel="µV")
    eixos[1].legend()
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_4_caracteristicas")


def load_features(sujeito: int):
    arquivo_npz = np.load(OUT_DIR / f"{prefixo_sujeito(sujeito)}_features.npz")
    return (arquivo_npz["caracteristicas"], arquivo_npz["rotulos"], arquivo_npz["blocos"],
            arquivo_npz["frequencias_alvos"], arquivo_npz["nomes"])


# ----------------------------------------------------------------------------
# Etapa 5 - Visualização e seleção de características (05-viz_selection)
# ----------------------------------------------------------------------------
def signed_log1p(valores):
    return np.sign(valores) * np.log1p(np.abs(valores))


def ranking_roc_auc(matriz_caracteristicas, rotulos_binarios):
    """Separabilidade de cada característica: max(AUC, 1-AUC). Retorna (valores, índices do melhor p/ pior)."""
    matriz_caracteristicas = np.nan_to_num(matriz_caracteristicas)
    auc_por_caracteristica = np.array([roc_auc_score(rotulos_binarios, matriz_caracteristicas[:, indice_caracteristica]) for indice_caracteristica in range(matriz_caracteristicas.shape[1])])
    separabilidade = np.maximum(auc_por_caracteristica, 1 - auc_por_caracteristica)
    return separabilidade, np.argsort(separabilidade)[::-1]


def plot_ecdf(matriz_caracteristicas, rotulos_binarios, nomes_caracteristicas, indices_caracteristicas, nome_arquivo, titulo):
    """ECDF (com signed_log1p) das duas classes para as características em idx."""
    figura, eixos = plt.subplots(4, 4, figsize=(16, 11), constrained_layout=True)
    eixos = eixos.ravel()
    for eixo, indice_caracteristica in zip(eixos, indices_caracteristicas):
        for classe, cor in ((0, "tab:blue"), (1, "tab:red")):
            valores_ordenados = signed_log1p(matriz_caracteristicas[rotulos_binarios == classe, indice_caracteristica])
            valores_ordenados = np.sort(valores_ordenados[np.isfinite(valores_ordenados)])
            eixo.step(valores_ordenados, np.arange(1, len(valores_ordenados) + 1) / len(valores_ordenados), where="post", color=cor, label=f"Classe {classe}")
        eixo.set_title(nomes_caracteristicas[indice_caracteristica], fontsize=9)
        eixo.set_xlabel("Valor (signed log1p)", fontsize=8)
        eixo.set_ylabel("Proporção acumulada", fontsize=8)
        eixo.set_ylim(0, 1)
        eixo.grid(alpha=0.3)
    for eixo in eixos[len(indices_caracteristicas):]:
        eixo.axis("off")
    eixos[0].legend(fontsize=8)
    figura.suptitle(titulo, fontsize=14)
    save_fig(figura, nome_arquivo)


def plot_auc(separabilidade, ordem, nomes_caracteristicas, nome_arquivo, titulo, n_melhores=20):
    melhores = ordem[:n_melhores]
    figura, eixo = plt.subplots(figsize=(14, 5))
    eixo.bar(np.arange(len(melhores)), separabilidade[melhores])
    eixo.axhline(0.5, ls="--", color="tab:red", label="Sem separabilidade (AUC = 0.5)")
    eixo.set_xticks(np.arange(len(melhores)))
    eixo.set_xticklabels(nomes_caracteristicas[melhores], rotation=45, ha="right")
    eixo.set_ylim(0.45, 1.0)
    eixo.set_ylabel("AUC de separabilidade")
    eixo.set_title(titulo)
    eixo.grid(axis="y", alpha=0.3)
    eixo.legend()
    figura.tight_layout()
    save_fig(figura, nome_arquivo)


def criar_svm():
    return SVC(kernel="rbf", gamma="scale")                       # classificador padrão do professor


def acuracia_validacao_cruzada(pipeline_sklearn, matriz_caracteristicas, rotulos_alvo, blocos) -> float:
    """Treina em 3 blocos e testa no 4º, 4 vezes (leave-one-block-out). Retorna a acurácia média em %."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return 100 * cross_val_score(pipeline_sklearn, matriz_caracteristicas, rotulos_alvo, groups=blocos, cv=LeaveOneGroupOut()).mean()


def stage5_viz_selection(sujeito: int) -> pd.DataFrame:
    matriz_caracteristicas, rotulos_alvo, blocos, frequencias_alvos, nomes_caracteristicas = load_features(sujeito)

    # 5.1 ECDF e ROC AUC entre duas classes: frequências baixas (0) x altas (1)
    rotulos_binarios = (frequencias_alvos[rotulos_alvo] >= GROUP_SPLIT_HZ).astype(int)
    separabilidade, ordem_por_separabilidade = ranking_roc_auc(matriz_caracteristicas, rotulos_binarios)
    titulo = f"S{sujeito}: classe 0 = alvos < {GROUP_SPLIT_HZ:g} Hz ({(rotulos_binarios == 0).sum()} épocas) x classe 1 = alvos >= {GROUP_SPLIT_HZ:g} Hz ({(rotulos_binarios == 1).sum()} épocas)"
    plot_ecdf(matriz_caracteristicas, rotulos_binarios, nomes_caracteristicas, ordem_por_separabilidade[:TOP_N], f"{prefixo_sujeito(sujeito)}_5a_ecdf", "ECDF das " + f"{TOP_N} características mais separáveis\n{titulo}")
    plot_auc(separabilidade, ordem_por_separabilidade, nomes_caracteristicas, f"{prefixo_sujeito(sujeito)}_5b_roc_auc", f"Ranking por separabilidade (ROC AUC)\n{titulo}")
    print(f"[S{sujeito}] Top 10 por ROC AUC ({titulo}):")
    for posicao_ranking, indice_caracteristica in enumerate(ordem_por_separabilidade[:10], 1):
        print(f"  {posicao_ranking:2d}. {nomes_caracteristicas[indice_caracteristica]:<22s} AUC = {separabilidade[indice_caracteristica]:.4f}")

    # 5.2 Seletores do sklearn (problema de 40 classes), todos dentro do Pipeline para não vazar dados de teste
    n_melhores = min(K_BEST, matriz_caracteristicas.shape[1])
    seletores = {
        "Sem seleção": [("normalizador", StandardScaler())],
        "VarianceThreshold": [("limiar_variancia", VarianceThreshold(1e-8)), ("normalizador", StandardScaler())],
        f"SelectKBest (k={n_melhores})": [("normalizador", StandardScaler()), ("selecao", SelectKBest(f_classif, k=n_melhores))],
        "SelectPercentile (10%)": [("normalizador", StandardScaler()), ("selecao", SelectPercentile(f_classif, percentile=10))],
        f"GenericUnivariateSelect (k={n_melhores})": [("normalizador", StandardScaler()), ("selecao", GenericUnivariateSelect(f_classif, mode="k_best", param=n_melhores))],
        f"RFE (n={n_melhores})": [("normalizador", StandardScaler()), ("selecao", RFE(LinearSVC(C=0.05, max_iter=3000), n_features_to_select=n_melhores, step=0.25))],
    }
    linhas_resultado = []
    for nome_metodo, etapas_do_seletor in seletores.items():
        pipeline_sklearn = Pipeline(etapas_do_seletor + [("svm", criar_svm())])
        pipeline_sklearn.fit(matriz_caracteristicas, rotulos_alvo)
        n_mantidas = pipeline_sklearn[:-1].transform(matriz_caracteristicas[:2]).shape[1]
        linhas_resultado.append({"Método": nome_metodo, "Características": n_mantidas, "Acurácia (%)": acuracia_validacao_cruzada(pipeline_sklearn, matriz_caracteristicas, rotulos_alvo, blocos)})
    tabela = pd.DataFrame(linhas_resultado)
    print(f"\n[S{sujeito}] Seleção de características + SVM (treino em 3 blocos, teste em 1):")
    print(tabela.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    tabela.to_csv(OUT_DIR / f"{prefixo_sujeito(sujeito)}_selection.csv", index=False)

    # gráfico 5c: acurácia de cada método de seleção
    figura, eixos = plt.subplots(1, 2, figsize=(14, 4.5))
    eixos[0].barh(tabela["Método"], tabela["Acurácia (%)"], color="tab:blue")
    eixos[0].invert_yaxis()
    eixos[0].axvline(100 / len(np.unique(rotulos_alvo)), color="red", ls="--", label="acaso")
    eixos[0].set(xlabel="Acurácia (%)", title="Métodos de seleção + SVM")
    eixos[0].legend()

    # gráfico 5d: acurácia x número de características mantidas (SelectKBest)
    valores_de_k = [k_atual for k_atual in (10, 25, 50, 100, 200, 400) if k_atual < matriz_caracteristicas.shape[1]] + [matriz_caracteristicas.shape[1]]
    acuracias_por_k = [acuracia_validacao_cruzada(Pipeline([("normalizador", StandardScaler()), ("selecao", SelectKBest(f_classif, k=k_atual)), ("svm", criar_svm())]), matriz_caracteristicas, rotulos_alvo, blocos) for k_atual in valores_de_k]
    eixos[1].plot(valores_de_k, acuracias_por_k, "o-")
    eixos[1].set_xscale("log")
    eixos[1].set(xlabel="k (nº de características)", ylabel="Acurácia (%)", title="SelectKBest: acurácia x k")
    eixos[1].grid(True, alpha=0.4)
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_5c_selecao")
    return tabela


# ----------------------------------------------------------------------------
# Etapa 6 - Classificação (06-classification)
# ----------------------------------------------------------------------------
def stage6_classify(sujeito: int) -> pd.DataFrame:
    matriz_caracteristicas, rotulos_alvo, blocos, _, _ = load_features(sujeito)
    print(f"\n[S{sujeito}] X {matriz_caracteristicas.shape}, y {rotulos_alvo.shape} ({len(np.unique(rotulos_alvo))} classes, {len(np.unique(blocos))} blocos)")

    normalizadores = {
        "Sem normalização": None,
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "MaxAbsScaler": MaxAbsScaler(),
        "RobustScaler": RobustScaler(),
    }
    linhas_resultado = []
    for nome_normalizador, normalizador in normalizadores.items():
        linha = {"Normalização": nome_normalizador}
        for kernel in ("rbf", "linear"):
            etapas = ([("normalizador", normalizador)] if normalizador is not None else []) + [("svm", SVC(kernel=kernel, gamma="scale"))]
            linha[f"SVM {kernel} (%)"] = acuracia_validacao_cruzada(Pipeline(etapas), matriz_caracteristicas, rotulos_alvo, blocos)
        linhas_resultado.append(linha)
    tabela = pd.DataFrame(linhas_resultado)
    print("Acurácia (leave-one-block-out; o normalizador é ajustado só nos dados de treino):")
    print(tabela.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"(acaso = {100 / len(np.unique(rotulos_alvo)):.1f}%)")
    # gráfico 6a: acurácia por normalização e kernel
    eixo = tabela.set_index("Normalização").plot.bar(figsize=(9, 4.5), rot=20)
    eixo.axhline(100 / len(np.unique(rotulos_alvo)), color="red", ls="--", label="acaso")
    eixo.set(ylabel="Acurácia (%)", title=f"S{sujeito}: SVM por normalização e kernel")
    eixo.legend()
    save_fig(eixo.figure, f"{prefixo_sujeito(sujeito)}_6a_normalizacao")

    # gráfico 6b: matriz de confusão e acurácia por bloco (StandardScaler + SVM rbf)
    pipeline_sklearn = Pipeline([("normalizador", StandardScaler()), ("svm", criar_svm())])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        previsoes = cross_val_predict(pipeline_sklearn, matriz_caracteristicas, rotulos_alvo, groups=blocos, cv=LeaveOneGroupOut())
    figura, eixos = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [2, 1]})
    imagem = eixos[0].imshow(confusion_matrix(rotulos_alvo, previsoes), cmap="Blues")
    eixos[0].set(title="Matriz de confusão (StandardScaler + SVM rbf)", xlabel="Alvo previsto", ylabel="Alvo real")
    figura.colorbar(imagem, ax=eixos[0])
    por_bloco = [100 * (previsoes[blocos == bloco] == rotulos_alvo[blocos == bloco]).mean() for bloco in np.unique(blocos)]
    eixos[1].bar([f"bloco {bloco + 1}" for bloco in np.unique(blocos)], por_bloco, color="tab:blue")
    eixos[1].set(ylabel="Acurácia (%)", title="Acurácia quando cada bloco é o teste")
    figura.tight_layout()
    save_fig(figura, f"{prefixo_sujeito(sujeito)}_6b_confusao")

    tabela.insert(0, "sujeito", sujeito)
    tabela.to_csv(OUT_DIR / f"{prefixo_sujeito(sujeito)}_classification.csv", index=False)
    return tabela


# ----------------------------------------------------------------------------
# Etapa 7 - Baseline clássico: FBCCA (sem treino) em 9/5/3 canais e 4 janelas
# ----------------------------------------------------------------------------
def itr_bpm(n_alvos: int, acuracia: float, segundos_por_comando: float) -> float:
    """Taxa de transferência de informação (bits/min): n_alvos alvos, acurácia (0-1), segundos_por_comando."""
    if acuracia <= 1.0 / n_alvos:
        return 0.0
    if acuracia >= 1.0:
        return 60.0 * np.log2(n_alvos) / segundos_por_comando
    return 60.0 * (np.log2(n_alvos) + acuracia * np.log2(acuracia) + (1 - acuracia) * np.log2((1 - acuracia) / (n_alvos - 1))) / segundos_por_comando


def filtrar_em_subbandas_chebyshev(
    sinais_uV: np.ndarray,
    subbandas=FB_SUBBANDS,
    taxa_amostragem: float = FS,
    ondulacao_passagem_db: float = 0.5,
    atenuacao_rejeicao_db: float = 40.0,
) -> np.ndarray:
    """Banco de filtros Chebyshev Tipo I (40 dB) do FBCCA e da FB-DB-AFDNet (idêntico ao denoising.py do projeto).

    sinais_uV: (épocas, canais, amostras) em µV, época COMPLETA (filtrar antes de recortar evita efeito de borda).
    Retorna (épocas, sub-bandas, canais, amostras). Cada sub-banda mantém uma faixa [f_low, 64] Hz:
    a 1ª (8-64) tem a fundamental, a 2ª (16-64) e a 3ª (24-64) têm só harmônicos mais altos.
    """
    frequencia_nyquist = 0.5 * taxa_amostragem
    sinais_filtrados = np.zeros((sinais_uV.shape[0], len(subbandas), sinais_uV.shape[1], sinais_uV.shape[2]), dtype=np.float64)
    for indice_subbanda, (freq_corte_baixa, freq_corte_alta) in enumerate(subbandas):
        banda_passagem = [freq_corte_baixa / frequencia_nyquist, freq_corte_alta / frequencia_nyquist]
        banda_rejeicao = [max(0.5, freq_corte_baixa - 2.0) / frequencia_nyquist, min(frequencia_nyquist - 1.0, freq_corte_alta + 8.0) / frequencia_nyquist]
        ordem_do_filtro, frequencias_naturais = signal.cheb1ord(banda_passagem, banda_rejeicao, gpass=ondulacao_passagem_db, gstop=atenuacao_rejeicao_db)
        secoes_filtro = signal.cheby1(ordem_do_filtro, ondulacao_passagem_db, frequencias_naturais, btype="bandpass", output="sos")
        sinais_filtrados[:, indice_subbanda, :, :] = sosfiltfilt(secoes_filtro, sinais_uV, axis=-1)
    return sinais_filtrados


def banco_de_filtros(sinais_uV: np.ndarray) -> np.ndarray:
    return filtrar_em_subbandas_chebyshev(sinais_uV, FB_SUBBANDS, FS)


def referencias_cca(frequencias_alvos: np.ndarray, n_amostras: int) -> np.ndarray:
    """Senos e cossenos (CCA_NH harmônicos) de cada frequência-alvo, ortonormalizados: (alvos, amostras, 2*NH)."""
    tempo_s = np.arange(n_amostras) / FS
    bases_referencia = []
    for frequencia in frequencias_alvos:
        senos_e_cossenos = np.column_stack([funcao_trigonometrica(2 * np.pi * harmonico * frequencia * tempo_s) for harmonico in range(1, CCA_NH + 1) for funcao_trigonometrica in (np.sin, np.cos)])
        bases_referencia.append(np.linalg.qr(senos_e_cossenos - senos_e_cossenos.mean(axis=0))[0])
    return np.array(bases_referencia)


def correlacao_canonica(sinais_uV: np.ndarray, bases_referencia: np.ndarray) -> np.ndarray:
    """Maior correlação canônica entre cada época (N, canais, amostras) e a referência de cada alvo -> (N, alvos)."""
    sinais_uV = sinais_uV - sinais_uV.mean(axis=-1, keepdims=True)
    bases_dos_sinais = np.array([np.linalg.qr(sinais_da_epoca.T)[0] for sinais_da_epoca in sinais_uV])                # (N, amostras, canais)
    matriz_entre_bases = np.einsum("ntc,ktm->nkcm", bases_dos_sinais, bases_referencia)
    return np.linalg.svd(matriz_entre_bases, compute_uv=False)[..., 0]


def pontuacoes_fbcca(sinais_por_subbanda: np.ndarray, bases_referencia: np.ndarray) -> np.ndarray:
    """Soma ponderada das correlações das sub-bandas: sum_m (m^-1.25 + 0.25) * rho_m^2."""
    pesos = np.arange(1, sinais_por_subbanda.shape[1] + 1) ** -1.25 + 0.25
    return sum(peso * correlacao_canonica(sinais_por_subbanda[:, indice_subbanda], bases_referencia) ** 2 for indice_subbanda, peso in enumerate(pesos))


def frequencias_dos_alvos(metadados: pd.DataFrame) -> np.ndarray:
    return np.array([metadados.loc[metadados["target"] == indice_alvo, "freq"].iloc[0] for indice_alvo in range(metadados["target"].max() + 1)])


def stage7_fbcca(sujeito: int) -> pd.DataFrame:
    epocas = mne.read_epochs(OUT_DIR / f"{prefixo_sujeito(sujeito)}_clean-epo.fif", preload=True)   # limpo (etapa 2), sem filtro: o banco de filtros filtra
    rotulos_alvo = epocas.metadata["target"].to_numpy()
    frequencias_alvos = frequencias_dos_alvos(epocas.metadata)
    sinais_por_subbanda = banco_de_filtros(epocas.get_data() * 1e6)
    inicio_janela = int(round(PRE_S * FS)) + LATENCY_SAMPLES

    linhas_resultado = []
    for nome_conjunto_canais, canais_do_conjunto in CHANNEL_SETS.items():
        posicoes_canais = [epocas.ch_names.index(canal) for canal in canais_do_conjunto]
        for janela_s in WINDOWS_S:
            n_amostras_janela = int(round(janela_s * FS))
            alvo_previsto = pontuacoes_fbcca(sinais_por_subbanda[:, :, posicoes_canais, inicio_janela:inicio_janela + n_amostras_janela], referencias_cca(frequencias_alvos, n_amostras_janela)).argmax(axis=1)
            acuracia = float((alvo_previsto == rotulos_alvo).mean())
            linhas_resultado.append({"sujeito": sujeito, "canais": nome_conjunto_canais, "janela_s": janela_s, "acuracia_%": 100 * acuracia,
                         "ITR_bpm": itr_bpm(N_TARGETS, acuracia, janela_s + GAZE_SHIFT_S)})
    tabela = pd.DataFrame(linhas_resultado)
    tabela.to_csv(OUT_DIR / f"{prefixo_sujeito(sujeito)}_fbcca.csv", index=False)
    print(f"\n[S{sujeito}] FBCCA (acurácia %, linhas = canais, colunas = janela em s):")
    print(tabela.pivot(index="canais", columns="janela_s", values="acuracia_%").loc[list(CHANNEL_SETS)].to_string(float_format=lambda v: f"{v:.1f}"))
    return tabela


def plot_vs_window(metodos: dict, nome_arquivo: str, titulo: str) -> None:
    """methods: {nome: DataFrame(sujeito, canais, janela_s, acuracia_%, ITR_bpm)}.
    Linha de cima = acurácia, de baixo = ITR; uma coluna por conjunto de canais. Barras = desvio entre sujeitos."""
    figura, eixos = plt.subplots(2, len(CHANNEL_SETS), figsize=(4.6 * len(CHANNEL_SETS), 7), sharex=True, squeeze=False)
    for coluna, nome_conjunto_canais in enumerate(CHANNEL_SETS):
        for linha, (coluna_da_tabela, rotulo_eixo_y) in enumerate((("acuracia_%", "Acurácia (%)"), ("ITR_bpm", "ITR (bits/min)"))):
            eixo = eixos[linha, coluna]
            for nome_metodo, tabela in metodos.items():
                agrupado_por_janela = tabela[tabela["canais"] == nome_conjunto_canais].groupby("janela_s")[coluna_da_tabela]
                media, desvio_padrao = agrupado_por_janela.mean(), agrupado_por_janela.std().fillna(0)
                eixo.errorbar(media.index, media.values, yerr=desvio_padrao.values, marker="o", capsize=3, label=nome_metodo)
            eixo.set_title(f"{nome_conjunto_canais}" if linha == 0 else "")
            eixo.set_ylabel(rotulo_eixo_y)
            eixo.set_xticks(WINDOWS_S)
            eixo.grid(True, alpha=0.4)
            if linha == 1:
                eixo.set_xlabel("Janela (s)")
    eixos[0, 0].legend()
    figura.suptitle(titulo)
    figura.tight_layout()
    save_fig(figura, nome_arquivo)


def load_fbcca(sujeitos) -> pd.DataFrame | None:
    arquivos = [OUT_DIR / f"{prefixo_sujeito(sujeito)}_fbcca.csv" for sujeito in sujeitos if (OUT_DIR / f"{prefixo_sujeito(sujeito)}_fbcca.csv").exists()]
    return pd.concat([pd.read_csv(arquivo) for arquivo in arquivos]) if arquivos else None


# ----------------------------------------------------------------------------
# DB-AFDNet / FB-DB-AFDNet (Yang et al., 2026) - código do projeto (db_afdnet.py), sem alterações de lógica
# ----------------------------------------------------------------------------
# Resumo: a rede recebe o espectro complexo (parte real e imaginária) de cada sub-banda do banco de
# filtros, passa por blocos de atenção (DIAN: por canal e por frequência) e funde as sub-bandas com
# pesos aprendidos. A validação é LOSO: treina com todos os sujeitos menos um e testa no que ficou de fora.
class ChannelAttention(nn.Module):
    """Gates aprendidos por canal (DIAN), sem afirmar que representam remoção de ruído."""

    def __init__(self, n_canais: int, fator_reducao: int = 2) -> None:
        super().__init__()
        # tamanho da camada oculta (gargalo) da atenção por canal; ver CHANNEL_ATT_FULL_BELOW
        tamanho_oculto = n_canais if n_canais <= CHANNEL_ATT_FULL_BELOW else max(2, n_canais // fator_reducao)
        self.camada_reducao = nn.Linear(n_canais, tamanho_oculto, bias=False)
        self.camada_expansao = nn.Linear(tamanho_oculto, n_canais, bias=False)

    def forward(self, entrada: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # entrada: (lote, canais, bins_de_frequência)
        media_por_canal = entrada.abs().mean(dim=-1)
        portao = torch.sigmoid(self.camada_expansao(funcional.relu(self.camada_reducao(media_por_canal)))).unsqueeze(-1)
        return entrada * portao, portao


class PSA(nn.Module):
    """Pyramid Split Attention multi-escala rápida sem overhead MKL-DNN.

    Combina escala fina (pico harmônico exato de `0,2 Hz`) e contraste de vizinhança (`kernel=5`,
    equivalente neural à Narrow-band SNR local), ponderados por Squeeze-and-Excitation + Softmax.
    """

    def __init__(self, n_canais: int = 16, fator_reducao: int = 2) -> None:
        super().__init__()
        assert n_canais % 2 == 0
        metade = n_canais // 2
        self.lin_sharp = nn.Linear(metade, metade)
        self.lin_ctx = nn.Linear(metade, metade)
        tamanho_oculto = max(2, n_canais // fator_reducao)
        self.se_reducao = nn.Linear(n_canais, tamanho_oculto, bias=False)
        self.se_expansao = nn.Linear(tamanho_oculto, n_canais, bias=False)

    def forward(self, entrada: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # entrada: (lote, canais, bins_de_frequência)
        tamanho_lote, n_canais_entrada, n_bins_freq = entrada.size()
        metade = n_canais_entrada // 2
        metade_fina, metade_contexto = entrada[:, :metade, :], entrada[:, metade:, :]

        # Ramo 1: resolução fina 1x1; Ramo 2: contraste multi-escala contra média de 5 bins vizinhos
        saida_fina = self.lin_sharp(metade_fina.transpose(1, 2)).transpose(1, 2)
        fundo_local = funcional.avg_pool1d(metade_contexto, kernel_size=5, stride=1, padding=2)
        saida_contexto = self.lin_ctx((metade_contexto - 0.5 * fundo_local).transpose(1, 2)).transpose(1, 2)

        espectro_combinado = torch.cat([saida_fina, saida_contexto], dim=1)  # (B, C, F)
        vetor_se = torch.sigmoid(self.se_expansao(funcional.relu(self.se_reducao(espectro_combinado.mean(dim=-1)))))  # (B, C)
        atencao_ramos = funcional.softmax(vetor_se.view(tamanho_lote, 2, metade), dim=1).unsqueeze(-1)  # (B, 2, half, 1)
        saida = (espectro_combinado.view(tamanho_lote, 2, metade, n_bins_freq) * atencao_ramos).reshape(tamanho_lote, n_canais_entrada, n_bins_freq)
        return saida, atencao_ramos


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
        self.channel_attention = ChannelAttention(n_canais=n_channels, fator_reducao=2)
        self.proj_in = nn.Linear(n_channels, hidden_channels)
        self.norm_in = nn.LayerNorm(hidden_channels)
        self.psa = PSA(n_canais=hidden_channels, fator_reducao=2)
        self.drop = nn.Dropout(dropout_rate)

        metade = hidden_channels // 2
        self.proj_shared = nn.Linear(metade, out_channels)
        self.proj_spec = nn.Linear(metade, out_channels)

    def forward(self, entrada: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # entrada: (lote, canais, bins_de_frequência)
        entrada, atencao_canais = self.channel_attention(entrada)
        oculto = self.drop(funcional.gelu(self.norm_in(self.proj_in(entrada.transpose(1, 2))))).transpose(1, 2)  # (B, H, F)
        oculto, atencao_psa = self.psa(oculto)
        oculto_compartilhado, oculto_especifico = torch.chunk(oculto, 2, dim=1)  # (B, H/2, F) cada
        saida_compartilhada = funcional.gelu(self.proj_shared(oculto_compartilhado.transpose(1, 2)))  # (B, F, out_channels)
        saida_especifica = funcional.gelu(self.proj_spec(oculto_especifico.transpose(1, 2)))    # (B, F, out_channels)
        return saida_compartilhada, saida_especifica, atencao_canais, atencao_psa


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
        argumentos_decodificador = dict(
            n_channels=n_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            freq_bins=freq_bins,
            dropout_rate=dropout_rate,
        )
        self.branch_real = DIANDecoder(**argumentos_decodificador)
        self.branch_imag = DIANDecoder(**argumentos_decodificador)

        dim_achatada = 4 * out_channels * freq_bins
        dim_intermediaria = 3 * num_classes
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(dim_achatada, dim_intermediaria),
            nn.LayerNorm(dim_intermediaria),
            nn.GELU(),
            nn.Linear(dim_intermediaria, num_classes),
        )

    def forward(
        self,
        fft_real: torch.Tensor,
        fft_imag: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        compartilhado_real, especifico_real, atencao_canais_real, atencao_psa_real = self.branch_real(fft_real)
        compartilhado_imag, especifico_imag, atencao_canais_imag, atencao_psa_imag = self.branch_imag(fft_imag)
        logits = self.classifier(torch.cat([compartilhado_real, compartilhado_imag, especifico_real, especifico_imag], dim=-1))
        return logits, [especifico_real, compartilhado_real], [especifico_imag, compartilhado_imag], [atencao_canais_real, atencao_canais_imag], [atencao_psa_real, atencao_psa_imag]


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
            priors = torch.tensor([math.pow(posicao_subbanda, -1.25) + 0.25 for posicao_subbanda in range(1, n_subbands + 1)], dtype=torch.float32)
            priors = priors / priors.sum()
            self.subband_weights = nn.Parameter(priors.view(1, n_subbands, 1))
        else:
            self.register_parameter("subband_weights", None)

    def forward(self, espectro_real_imag: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], List, List, List, List]:
        """Entrada `spec_ri`: `(B, n_subbands, 2, C, freq_bins)` onde eixo 2 = `[Real, Imag]`."""
        branch_logits, real_feats, imag_feats, atencoes_canais, atencoes_psa = [], [], [], [], []
        for indice_subbanda, branch in enumerate(self.branches):
            logits_ramo, feats_real_ramo, feats_imag_ramo, atencao_canais_ramo, atencao_psa_ramo = branch(espectro_real_imag[:, indice_subbanda, 0], espectro_real_imag[:, indice_subbanda, 1])
            branch_logits.append(logits_ramo)
            real_feats.append(feats_real_ramo)
            imag_feats.append(feats_imag_ramo)
            atencoes_canais.append(atencao_canais_ramo)
            atencoes_psa.append(atencao_psa_ramo)

        if self.subband_weights is not None:
            stacked = torch.stack(branch_logits, dim=1)  # (B, n_sb, num_classes)
            fused = torch.sum(stacked * self.subband_weights, dim=1)
        else:
            fused = branch_logits[0]
        return fused, branch_logits, real_feats, imag_feats, atencoes_canais, atencoes_psa


class SharedAndSpecificLoss(nn.Module):
    """Função de perda conjunta de Yang et al. (2026): Cross-Entropy + Sub-bandas + Similaridade DIAN + Ortogonalidade."""

    def __init__(self, label_smoothing: float = 0.05, peso_subbandas: float = 0.25, peso_similaridade: float = 0.15, peso_ortogonalidade: float = 0.15) -> None:
        super().__init__()
        self.perda_entropia_cruzada = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.w_sub = peso_subbandas
        self.w_sim = peso_similaridade
        self.w_orth = peso_ortogonalidade

    @staticmethod
    def _orth_loss(spec: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        spec_flat = spec.flatten(1)
        shared_flat = shared.flatten(1)
        espectro_centrado = funcional.normalize(spec_flat - spec_flat.mean(dim=1, keepdim=True), p=2, dim=1)
        compartilhado_centrado = funcional.normalize(shared_flat - shared_flat.mean(dim=1, keepdim=True), p=2, dim=1)
        return torch.mean(torch.abs(torch.sum(espectro_centrado * compartilhado_centrado, dim=1)))

    def forward(self, model_out: Tuple, targets: torch.Tensor) -> torch.Tensor:
        logits, branch_logits, real_feats, imag_feats, atencoes_canais, atencoes_psa = model_out
        loss_cls = self.perda_entropia_cruzada(logits, targets)
        if len(branch_logits) > 1:
            loss_sub = sum(self.perda_entropia_cruzada(logits_ramo, targets) for logits_ramo in branch_logits) / len(branch_logits)
            loss_cls = loss_cls + self.w_sub * loss_sub

        loss_sim = torch.tensor(0.0, device=logits.device)
        for atencao_canais_par, atencao_psa_par in zip(atencoes_canais, atencoes_psa):
            loss_sim = loss_sim + torch.mean((atencao_canais_par[0] - atencao_canais_par[1]) ** 2) + torch.mean((atencao_psa_par[0] - atencao_psa_par[1]) ** 2)

        loss_orth = torch.tensor(0.0, device=logits.device)
        for feats_real_par, feats_imag_par in zip(real_feats, imag_feats):
            loss_orth = loss_orth + self._orth_loss(feats_real_par[0], feats_real_par[1]) + self._orth_loss(feats_imag_par[0], feats_imag_par[1])

        n_subbandas = max(1, len(real_feats))
        return loss_cls + self.w_sim * (loss_sim / n_subbandas) + self.w_orth * (loss_orth / n_subbandas)


def precompute_complex_spectrum(
    sinais_subbandas_uV: np.ndarray,
    n_pontos_fft: int = 1250,
    bin_inicial: int = 40,
    bin_final: int = 320,
) -> np.ndarray:
    """Converte `(N, n_subbands, C, T)` em tensor `(N, n_subbands, 2, C, 280)` (`[Real, Imag]`, `8.0-63.8 Hz`).

    Normaliza cada trial globalmente na matriz `(C, T)` da sub-banda para eliminar variações de
    impedância entre sujeitos no treino Cross-Subject LOSO preservando a razão de potência relativa
    entre canais. `n_fft=1250` gera bins espaçados em `0,2 Hz` via zero-padding, sem aumentar a
    resolução espectral física da janela.
    """
    sinais_centrados = sinais_subbandas_uV - np.mean(sinais_subbandas_uV, axis=-1, keepdims=True)
    global_std = np.std(sinais_centrados, axis=(-2, -1), keepdims=True) + 1e-6
    sinais_normalizados = sinais_centrados / global_std

    espectro_complexo = np.fft.rfft(sinais_normalizados, n=n_pontos_fft, axis=-1)[:, :, :, bin_inicial:bin_final] * (2.0 / sinais_subbandas_uV.shape[-1])
    return np.stack([np.real(espectro_complexo), np.imag(espectro_complexo)], axis=2).astype(np.float32)


def run_loso_cross_subject(
    subject_spectra: Dict[int, np.ndarray],
    subject_labels: Dict[int, np.ndarray],
    n_epocas_treino: int = 28,
    batch_size: int = 256,
    taxa_aprendizado: float = 2.0e-3,
    weight_decay: float = 1e-3,
    window_s: float = 2.0,
    gaze_shift_s: float = 0.55,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """LOSO: treino, validação e teste separados por sujeito."""
    dispositivo = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    sujeitos = sorted(subject_spectra.keys())
    if len(sujeitos) < 3:
        raise ValueError("LOSO com validação independente requer pelo menos 3 sujeitos.")
    espectro_exemplo = subject_spectra[sujeitos[0]]
    _, n_subbandas, _, n_canais, n_bins_freq = espectro_exemplo.shape
    n_classes = int(max(rotulos.max() for rotulos in subject_labels.values()) + 1)

    resultados_por_sujeito: Dict[int, Dict[str, float]] = {}
    portoes_dos_folds: List[np.ndarray] = []

    for sujeito_teste in sujeitos:
        torch.manual_seed(seed + sujeito_teste)
        sujeitos_treino = [sujeito for sujeito in sujeitos if sujeito != sujeito_teste]
        gerador_aleatorio = np.random.default_rng(seed + sujeito_teste)
        sujeitos_treino_embaralhados = list(gerador_aleatorio.permutation(sujeitos_treino))
        n_sujeitos_validacao = min(len(sujeitos_treino) - 1, max(1, int(round(0.10 * len(sujeitos_treino)))))
        sujeitos_validacao = sujeitos_treino_embaralhados[:n_sujeitos_validacao]
        sujeitos_ajuste = sujeitos_treino_embaralhados[n_sujeitos_validacao:]
        espectros_ajuste = np.concatenate([subject_spectra[sujeito] for sujeito in sujeitos_ajuste], axis=0)
        rotulos_ajuste = np.concatenate([subject_labels[sujeito] for sujeito in sujeitos_ajuste], axis=0)
        espectros_validacao = np.concatenate([subject_spectra[sujeito] for sujeito in sujeitos_validacao], axis=0)
        rotulos_validacao = np.concatenate([subject_labels[sujeito] for sujeito in sujeitos_validacao], axis=0)

        espectros_ajuste_tensor = torch.from_numpy(espectros_ajuste).to(dispositivo)
        rotulos_ajuste_tensor = torch.from_numpy(rotulos_ajuste.astype(np.int64)).to(dispositivo)
        espectros_validacao_tensor = torch.from_numpy(espectros_validacao).to(dispositivo)
        rotulos_validacao_tensor = torch.from_numpy(rotulos_validacao.astype(np.int64)).to(dispositivo)

        espectros_teste_tensor = torch.from_numpy(subject_spectra[sujeito_teste]).to(dispositivo)
        rotulos_teste = subject_labels[sujeito_teste].astype(np.int64)

        modelo = FBDBAFDNet(
            n_channels=n_canais,
            n_subbands=n_subbandas,
            freq_bins=n_bins_freq,
            hidden_channels=16,
            out_channels=2,
            dropout_rate=0.25,
            num_classes=n_classes,
        ).to(dispositivo)
        criterio = SharedAndSpecificLoss(label_smoothing=0.05)
        otimizador = torch.optim.AdamW(modelo.parameters(), lr=taxa_aprendizado, weight_decay=weight_decay)
        agendador_taxa_aprendizado = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=n_epocas_treino, eta_min=1e-4)

        menor_perda_validacao = float("inf")
        melhor_estado = None
        n_ajuste = espectros_ajuste_tensor.size(0)

        for _ in range(n_epocas_treino):
            modelo.train()
            permutacao_do_lote = torch.randperm(n_ajuste, device=dispositivo)
            for inicio_do_lote in range(0, n_ajuste, batch_size):
                indices_do_lote = permutacao_do_lote[inicio_do_lote : inicio_do_lote + batch_size]
                otimizador.zero_grad()
                saida = modelo(espectros_ajuste_tensor[indices_do_lote])
                perda = criterio(saida, rotulos_ajuste_tensor[indices_do_lote])
                perda.backward()
                otimizador.step()
            agendador_taxa_aprendizado.step()

            modelo.eval()
            with torch.no_grad():
                saida_validacao = modelo(espectros_validacao_tensor)
                perda_validacao = float(funcional.cross_entropy(saida_validacao[0], rotulos_validacao_tensor).item())
                if perda_validacao <= menor_perda_validacao:
                    menor_perda_validacao = perda_validacao
                    melhor_estado = {nome_parametro: tensor_parametro.detach().cpu().clone() for nome_parametro, tensor_parametro in modelo.state_dict().items()}

        if melhor_estado is not None:
            modelo.load_state_dict(melhor_estado)

        modelo.eval()
        with torch.no_grad():
            logits_teste, _, _, _, atencoes_canais, _ = modelo(espectros_teste_tensor)
            previsoes = logits_teste.argmax(dim=1).cpu().numpy()
            portoes_do_fold = torch.stack([
                0.5 * (atencao_canal[0] + atencao_canal[1]).mean(dim=0).squeeze(-1)
                for atencao_canal in atencoes_canais
            ], dim=0).mean(dim=0).cpu().numpy()
            portoes_dos_folds.append(portoes_do_fold)

        acuracia = float(np.mean(previsoes == rotulos_teste))
        f1_macro = float(f1_score(rotulos_teste, previsoes, average="macro", zero_division=0))
        itr = itr_bpm(n_classes, acuracia, window_s + gaze_shift_s)
        resultados_por_sujeito[sujeito_teste] = {
            "acc_pct": acuracia * 100.0,
            "f1_pct": f1_macro * 100.0,
            "itr_bpm": itr,
        }
        print(f"    [fold LOSO S{sujeito_teste:02d}, {n_subbandas}sb, {n_canais}ch] acc={acuracia*100:5.1f}% | ITR={itr:5.1f} bpm", flush=True)

    acuracias_por_sujeito = np.array([resultados_por_sujeito[sujeito]["acc_pct"] for sujeito in sujeitos], dtype=float)
    itrs_por_sujeito = np.array([resultados_por_sujeito[sujeito]["itr_bpm"] for sujeito in sujeitos], dtype=float)
    f1_por_sujeito = np.array([resultados_por_sujeito[sujeito]["f1_pct"] for sujeito in sujeitos], dtype=float)
    portoes_medios = np.mean(np.stack(portoes_dos_folds, axis=0), axis=0)

    return {
        "per_subject": resultados_por_sujeito,
        "mean_acc_pct": float(np.mean(acuracias_por_sujeito)),
        "sem_acc_pct": float(np.std(acuracias_por_sujeito, ddof=1) / math.sqrt(max(len(acuracias_por_sujeito), 1))),
        "mean_f1_pct": float(np.mean(f1_por_sujeito)),
        "mean_itr_bpm": float(np.mean(itrs_por_sujeito)),
        "channel_gates": portoes_medios,
    }


# ----------------------------------------------------------------------------
# Etapa 8 - Rede neural DB-AFDNet, cross-subject (leave-one-subject-out)
# ----------------------------------------------------------------------------
def stage8_neural(sujeitos) -> pd.DataFrame | None:
    if len(sujeitos) < 3:
        print("[etapa 8] o LOSO precisa de pelo menos 3 sujeitos (--subjects 1 2 3 ...).")
        return None

    inicio_janela = int(round(PRE_S * FS)) + LATENCY_SAMPLES
    linhas_resultado = []
    # Um par (conjunto de canais, janela) por vez. Os espectros de TODOS os sujeitos de um par ocupam centenas
    # de MB; guardar os 12 pares ao mesmo tempo com 70 sujeitos passaria de 5 GB. Aqui só um par fica na
    # memória e é descartado antes do próximo. O custo é reler e filtrar os arquivos a cada par (poucos segundos).
    for nome_conjunto_canais, canais_do_conjunto in CHANNEL_SETS.items():
        for janela_s in WINDOWS_S:
            print(f"[etapa 8] LOSO {nome_conjunto_canais}, janela {janela_s} s ...", flush=True)
            espectros_por_sujeito, rotulos_por_sujeito = {}, {}
            for sujeito in sujeitos:
                epocas = mne.read_epochs(OUT_DIR / f"{prefixo_sujeito(sujeito)}_clean-epo.fif", preload=True)   # limpo, sem filtro
                metadados = epocas.metadata
                posicoes_canais = [epocas.ch_names.index(canal) for canal in canais_do_conjunto]
                # rótulo = posição da frequência na ordem crescente (igual para todos os sujeitos)
                rotulos_por_sujeito[sujeito] = np.argsort(np.argsort(frequencias_dos_alvos(metadados)))[metadados["target"].to_numpy()]
                sinais_por_subbanda = banco_de_filtros(epocas.get_data()[:, posicoes_canais] * 1e6)          # só os canais deste conjunto
                espectros_por_sujeito[sujeito] = precompute_complex_spectrum(sinais_por_subbanda[:, :, :, inicio_janela:inicio_janela + int(round(janela_s * FS))])
            resultado = run_loso_cross_subject(
                espectros_por_sujeito, rotulos_por_sujeito, n_epocas_treino=LOSO_EPOCHS, batch_size=LOSO_BATCH_SIZE,
                taxa_aprendizado=LOSO_LR, weight_decay=LOSO_WEIGHT_DECAY, window_s=janela_s, seed=LOSO_SEED,
            )
            for numero_sujeito, resultado_sujeito in resultado["per_subject"].items():
                linhas_resultado.append({"sujeito": numero_sujeito, "canais": nome_conjunto_canais, "janela_s": janela_s,
                             "acuracia_%": resultado_sujeito["acc_pct"], "ITR_bpm": resultado_sujeito["itr_bpm"]})
            del espectros_por_sujeito, rotulos_por_sujeito, resultado                                       # libera a memória antes do próximo par
    tabela = pd.DataFrame(linhas_resultado)
    tabela.to_csv(OUT_DIR / f"neural_loso{TAG}.csv", index=False)
    print("\nDB-AFDNet LOSO (acurácia % média entre sujeitos):")
    print(tabela.groupby(["canais", "janela_s"])["acuracia_%"].mean().unstack().loc[list(CHANNEL_SETS)].to_string(float_format=lambda v: f"{v:.1f}"))
    return tabela


# ----------------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------------
def main():
    global RAW_DIR, SHOW, APPLY_EOG_REGRESSION, APPLY_CAR, TAG
    parser_argumentos = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser_argumentos.add_argument("--subjects", type=int, nargs="+", default=[1])
    parser_argumentos.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7], choices=range(1, 9))
    parser_argumentos.add_argument("--raw-dir", type=Path, default=Path(os.environ.get("BETA_DIR", RAW_DIR)))
    parser_argumentos.add_argument("--show", action="store_true", help="mostra os gráficos além de salvar em figs/")
    parser_argumentos.add_argument("--no-eog", action="store_true", help="não aplica a regressão ocular")
    parser_argumentos.add_argument("--no-car", action="store_true", help="não aplica o CAR")
    argumentos = parser_argumentos.parse_args()
    RAW_DIR, SHOW = argumentos.raw_dir, argumentos.show
    APPLY_EOG_REGRESSION, APPLY_CAR = not argumentos.no_eog, not argumentos.no_car
    TAG = ("_noeog" if argumentos.no_eog else "") + ("_nocar" if argumentos.no_car else "")   # ver prefixo_sujeito()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    resultados_classificacao = []
    for sujeito in argumentos.subjects:
        if 1 in argumentos.stages:
            stage1_load(sujeito, RAW_DIR)
        if 2 in argumentos.stages:
            stage2_preprocess(sujeito)
        if 3 in argumentos.stages:
            stage3_visualize(sujeito)
        if 4 in argumentos.stages:
            stage4_features(sujeito)
        if 5 in argumentos.stages:
            stage5_viz_selection(sujeito)
        if 6 in argumentos.stages:
            resultados_classificacao.append(stage6_classify(sujeito))
        if 7 in argumentos.stages:
            stage7_fbcca(sujeito)

    fbcca = load_fbcca(argumentos.subjects) if {7, 8} & set(argumentos.stages) else None
    if 7 in argumentos.stages and fbcca is not None:
        plot_vs_window({"FBCCA": fbcca}, f"7_fbcca_canais_janelas{TAG}",
                       f"FBCCA (sem treino) - {len(argumentos.subjects)} sujeito(s)")
    if 8 in argumentos.stages:
        tabela_neural = stage8_neural(argumentos.subjects)
        if tabela_neural is not None:
            metodos = {"DB-AFDNet (LOSO)": tabela_neural}
            if fbcca is not None:
                metodos["FBCCA"] = fbcca
            plot_vs_window(metodos, f"8_neural_vs_fbcca{TAG}", "DB-AFDNet (cross-subject) x FBCCA")

    if len(resultados_classificacao) > 1:
        todos_resultados = pd.concat(resultados_classificacao)
        todos_resultados.to_csv(OUT_DIR / f"classification_all_subjects{TAG}.csv", index=False)
        print("\nMédia entre sujeitos:")
        print(todos_resultados.drop(columns="sujeito").groupby("Normalização", sort=False).mean().to_string(float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()