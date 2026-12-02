# Relatório 03 — Visualizações por Canal, CCA vs. FBCCA, ITR e Validação da SNR

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 3.**

## 1. Desempenho por Voluntário (`1,0 s`) e Validação da SNR contra `suppl_info`

| Sujeito | CCA 1.0s (%) | ITR CCA (bpm) | FBCCA 1.0s (%) | ITR FBCCA (bpm) | Melhor ITR FBCCA | Janela Pico (s) | Wide SNR Occ (dB) | Wide SNR .mat (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 68.12 | 105.84 | 71.25 | 113.69 | 129.84 | 1.40 | -12.87 | -12.48 |
| S2 | 56.25 | 78.23 | 65.00 | 98.24 | 109.01 | 1.40 | -15.41 | -15.00 |
| S3 | 75.00 | 123.46 | 71.25 | 113.69 | 138.03 | 1.40 | -12.51 | -12.06 |
| S4 | 28.75 | 26.73 | 41.88 | 49.12 | 85.52 | 2.00 | -16.16 | -15.77 |
| S5 | 16.88 | 10.59 | 43.12 | 51.47 | 89.95 | 2.00 | -17.10 | -16.77 |
| S6 | 45.62 | 56.27 | 43.12 | 51.47 | 89.00 | 1.60 | -16.10 | -15.74 |
| S7 | 15.62 | 9.18 | 33.75 | 34.76 | 68.79 | 1.80 | -16.78 | -16.40 |
| S8 | 23.75 | 19.39 | 28.75 | 26.73 | 59.95 | 1.80 | -14.66 | -14.33 |
| S9 | 62.50 | 92.34 | 55.00 | 75.51 | 77.95 | 1.20 | -13.74 | -13.33 |
| S10 | 27.50 | 24.83 | 33.12 | 33.72 | 60.63 | 2.00 | -14.46 | -14.03 |

> **Ganho médio imediato do Banco de Filtros Chebyshev (`FBCCA` vs `CCA` em `1,0 s`):**
> * **CCA Simples (`6–80 Hz`):** `42.00%` (`54.7 bpm`)
> * **FBCCA (`3 sub-bandas Chebyshev`):** **`48.62%`** (**`64.8 bpm`**) — salto médio de **`+6.62` pontos percentuais** apenas isolando o ruído Alfa das sub-bandas harmônicas!

## 2. Diagnóstico Visual Detalhado da Amostra (`S1`, Trial `0`)

### 2.1. Espectro de Amplitude nos 9 Canais Occipitais (Estilo Fig. 2C do Artigo BETA)
![Espectro 3x3 do Trial](figs/S1_3a_espectro_trial.png)

### 2.2. Pontuação nos 40 Alvos: CCA Simples vs. FBCCA Chebyshev
![Correlação CCA vs FBCCA](figs/S1_3b_cca_fbcca_trial.png)

### 2.3. Distribuição de SNR Ampla em `Hits` vs. `Misses` por Canal Occipital
![SNR Hits vs Misses](figs/S1_3c_snr_hits_misses.png)

### 2.4. Acertos por Frequência-Alvo e Curva de Ganho por Janela Temporal
![Resumo Hits Misses e Janelas](figs/S1_3d_hits_misses_resumo.png)
