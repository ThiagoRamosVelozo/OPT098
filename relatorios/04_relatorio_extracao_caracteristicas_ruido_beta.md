# Relatório 04 — Extração de Características Espectrais e Ruídos Separados em Features

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 4.**

## 1. Como Separamos os Ruídos e os Transformamos em Características?
Atendendo diretamente à recomendação da banca/professor, cada tentativa $X$ é decomposta em **componentes espectrais de sinal** e **4 características explícitas dos ruídos removidos**:

1. **`NOISE_LOW_EOG_DB` (`0,5 – 8,0 Hz`):** Energia em dB removida abaixo da banda SSVEP (captura piscadas, movimentos oculares de troca de olhar e flutuação lenta de linha de base).
2. **`NOISE_HIGH_EMG_DB` (`64,0 – 100,0 Hz`):** Energia em dB removida acima de `64 Hz` (captura contração muscular cervical/facial).
3. **`NOISE_BASAL_DB` (`Pré + Pós-estímulo`):** Nível de ruído de fundo do voluntário medido nos intervalos sem cintilação (`-0,5 a 0,0 s` e descanso pós-estímulo).
4. **`NOISE_INBAND_MEC_DB` e `SSVEP_MEC_RATIO_DB` (*Minimum Energy Combination*, Friman et al., 2007):**
   * Projeta o sinal de cada canal no subespaço ortonormal das senoides harmônicas ($1f..5f$) da frequência-alvo: $\hat{S} = Q Q^T X$;
   * Isola matematicamente o **ruído cerebral *in-band* puro** $\tilde{N} = X - \hat{S}$ (que contém o ritmo Alfa espontâneo não sincronizado ao estímulo!) e grava tanto sua potência quanto a razão `Sinal Projetado / Ruído Residual` em dB!
5. **`FMD, FMN, MMDF, MMNF` (*Phinyomark et al., 2012*):** Frequências mediana e média ponderadas pela potência (Welch) e pela amplitude espectral em `7–80 Hz`.

## 2. Tabela Comparativa `HIT` × `MISS` por Canal Occipital (`S1`)

| Canal | Resultado | FMD (Hz) | FMN (Hz) | MMDF (Hz) | MMNF (Hz) | Ruído EOG <8Hz (dB) | Ruído EMG >64Hz (dB) | Ruído MEC In-Band (dB) | Razão MEC SSVEP/Ruído (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| O1 | MISS | 22.14 | 28.22 | 31.48 | 35.22 | 14.58 | 14.15 | 15.61 | -6.63 |
| O1 | HIT | 21.53 | 27.55 | 31.28 | 35.17 | 14.36 | 14.72 | 15.80 | -4.53 |
| O2 | MISS | 27.16 | 31.54 | 34.40 | 36.97 | 14.76 | 17.59 | 18.27 | -8.41 |
| O2 | HIT | 25.07 | 30.15 | 33.94 | 36.60 | 14.56 | 17.41 | 18.10 | -5.98 |
| OZ | MISS | 20.81 | 27.09 | 30.60 | 34.66 | 14.19 | 14.29 | 15.73 | -5.48 |
| OZ | HIT | 20.01 | 25.89 | 30.13 | 34.36 | 14.02 | 14.43 | 15.70 | -3.11 |
| PO3 | MISS | 18.34 | 23.40 | 25.50 | 31.39 | 12.90 | 7.85 | 12.13 | -10.15 |
| PO3 | HIT | 18.31 | 23.36 | 26.03 | 31.71 | 12.79 | 8.34 | 11.94 | -7.87 |
| PO4 | MISS | 18.67 | 24.16 | 26.67 | 32.13 | 13.21 | 9.33 | 12.97 | -10.76 |
| PO4 | HIT | 19.00 | 24.15 | 26.89 | 32.18 | 12.63 | 9.35 | 12.76 | -8.36 |
| PO5 | MISS | 20.82 | 26.05 | 28.26 | 33.19 | 13.25 | 8.70 | 12.43 | -13.15 |
| PO5 | HIT | 20.70 | 26.02 | 28.40 | 33.44 | 13.03 | 9.01 | 12.28 | -11.97 |
| PO6 | MISS | 24.71 | 30.19 | 33.00 | 36.16 | 14.48 | 14.37 | 15.80 | -11.69 |
| PO6 | HIT | 24.95 | 30.03 | 32.61 | 35.94 | 14.11 | 14.42 | 15.77 | -9.86 |
| POZ | MISS | 17.46 | 22.35 | 24.77 | 30.81 | 12.84 | 8.07 | 12.16 | -8.39 |
| POZ | HIT | 17.20 | 21.97 | 25.06 | 30.83 | 12.38 | 8.15 | 11.84 | -5.55 |
| PZ | MISS | 17.21 | 19.99 | 22.45 | 27.77 | 9.93 | 0.57 | 9.26 | -10.29 |
| PZ | HIT | 16.92 | 19.70 | 22.09 | 27.57 | 9.78 | 0.82 | 9.03 | -9.06 |

## 3. Visualização das Bandas de Ruído Extraídas e Matriz Diagonal `40×40` Pós-Chebyshev

![Decomposição dos Ruídos e Diagonal SNR](figs/S1_4a_ruidos_e_diagonal_snr.png)

## 4. Arquivos Gerados na Etapa 4
* `experiments/results/beta_out/S{n}_features.csv.gz` (`10240` linhas por sujeito = `160 trials × 64 canais`)
* `experiments/results/beta_out/S{n}_trials.csv` (`160` linhas por sujeito com scores CCA/FBCCA, SNRs e ruídos occipitais)
