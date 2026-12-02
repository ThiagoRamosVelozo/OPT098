# Relatório 05 — Consolidação Populacional, Seleção de Características e Classificação ML (`SVM`)

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 5.**

## 1. Sumário Estatístico Populacional (`n = 10` Voluntários)

```text
==========================================================================
RELATÓRIO POPULACIONAL CONSOLIDADO (10 sujeitos — Média ± EPM)
==========================================================================
CCA Simples (1.0s) ........ 42.00% ± 7.03% | ITR máx individual:  76.42 bpm
FBCCA Chebyshev (1.0s) .... 48.62% ± 5.05% | ITR máx individual:  90.87 bpm
SVM Filtro Simples (9ch) .. 35.25% ± 7.88%
SVM Denoised + Ruído (9ch). 46.69% ± 10.36% (+11.44 pts!)
SVM Denoised (64 / 5 / 3ch) 64ch=51.88% | 5ch=46.38% | 3ch=40.50%
Pico da curva média ITR ... CCA: 70.7 bpm @1.8s | FBCCA: 85.6 bpm @1.8s

Validação da SNR calculada vs. valor oficial gravado em suppl_info (MAE em dB):
  variante occ     -> erro estreita: 0.328 dB | erro ampla: 0.389 dB
  variante all64   -> erro estreita: 2.789 dB | erro ampla: 3.448 dB
  variante avgsig  -> erro estreita: 0.369 dB | erro ampla: 0.308 dB
```

## 2. Efeito dos Seletores de Características (`S1` — 40 Alvos, Chance = 2,50%)

| Pipeline de Seleção + SVM (4-Bloco Leave-One-Out) | 9ch Filtro Simples (%) | 64ch Denoised + Ruído (%) | 9ch Denoised + Ruído (%) |
| --- | --- | --- | --- |
| SVM Puro (Sem Seleção) | 48.12 | 40.00 | 70.00 |
| VarianceThreshold + SVM | 48.12 | 53.12 | 76.25 |
| SelectKBest (k=240) + SVM | 61.25 | 86.88 | 90.62 |
| SelectPercentile (20%) + SVM | 57.50 | 76.88 | 93.75 |
| RFE (n=180) + SVM | 61.25 | 91.88 | 92.50 |

## 3. Comparativo Antes × Depois da Limpeza/Features de Ruído e Redução de Canais (`n = 10`)

| Sujeito | SVM Simples 9ch (%) | SVM Denoised 64ch (%) | SVM Denoised 9ch (%) | SVM Denoised 5ch (%) | SVM Denoised 3ch (%) | Ganho Denoising 9ch (pts) |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 58.75 | 91.25 | 92.50 | 92.50 | 88.12 | 33.75 |
| S2 | 43.75 | 77.50 | 78.12 | 78.12 | 46.88 | 34.38 |
| S3 | 74.37 | 91.88 | 95.00 | 95.00 | 94.38 | 20.63 |
| S4 | 13.75 | 49.38 | 45.62 | 45.63 | 47.50 | 31.88 |
| S5 | 8.12 | 31.25 | 21.25 | 20.62 | 24.38 | 13.13 |
| S6 | 23.75 | 55.62 | 61.87 | 57.50 | 26.25 | 38.12 |
| S7 | 8.12 | 70.00 | 17.50 | 18.75 | 15.62 | 9.38 |
| S8 | 15.00 | 10.00 | 12.50 | 12.50 | 11.25 | -2.50 |
| S9 | 65.62 | 30.00 | 26.25 | 28.12 | 31.87 | -39.38 |
| S10 | 41.25 | 11.88 | 16.25 | 15.00 | 18.75 | -25.00 |

## 4. Figuras Populacionais e de Seleção/Canais

### 4.1. Curvas Populacionais (`CCA` vs. `FBCCA`), Regressão `SNR × ITR` e Auditoria contra `.mat`
![Relatório Populacional A1](figs/A1_populacao.png)

### 4.2. Projeção PCA 2D e Ganho do Denoising + Redução Espacial (`64 vs 9 vs 5 vs 3 Canais`)
![Seleção SVM e Canais A2](figs/A2_selecao_svm_canais.png)
