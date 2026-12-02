# Notebooks Separados por Etapa (`01` a `05`) — Conectados ao Motor Centralizado `a.py`

Este diretório contém os **5 notebooks Jupyter executados (`01` a `05`)** adaptados da trilha **[bneurd/tutoriais](https://github.com/bneurd/tutoriais)** e aprimorados com os métodos de filtragem anti-ruído e extração explícita de ruídos fundamentados nos artigos **BETA** (*Liu et al., 2020*) e **DB-AFDNet** (*Yang et al., 2026*).

Toda a criação, execução e diagnóstico está centralizada em [`a.py`](../../a.py), que gera em paralelo tanto estes **5 notebooks (`.ipynb`)** quanto os **5 relatórios detalhados em Markdown** em [`relatorios/`](../../relatorios/README.md):

```powershell
.\.venv\Scripts\python.exe -u a.py
```

---

## 1. Mapeamento das 5 Etapas: Notebooks (`.ipynb`) $\leftrightarrow$ Relatórios Detalhados (`.md`)

| Etapa | Notebook Executado (`notebooks/tutoriais_beta/`) | Relatório Detalhado (`relatorios/`) | Conteúdo Centralizado em `a.py` |
| :---: | :--- | :--- | :--- |
| **01** | [`01_intro_e_carregamento_beta.ipynb`](./01_intro_e_carregamento_beta.ipynb) | [`01_relatorio_carregamento_beta.md`](../../relatorios/01_relatorio_carregamento_beta.md) | `load_data`, `describe`, `plot_stage1_overview`: auditoria de `S1..S10`, conversão `(64, 750, 4, 40)` $\rightarrow$ `mne.EpochsArray`, metadados oficiais `suppl_info` e exportação `.npy`. |
| **02** | [`02_preprocessamento_e_mne_beta.ipynb`](./02_preprocessamento_e_mne_beta.ipynb) | [`02_relatorio_preprocessamento_beta.md`](../../relatorios/02_relatorio_preprocessamento_beta.md) | `preprocess`, `chebyshev_subband_filter`, `plot_preprocessing`: `CAR` (64 canais), banco Chebyshev Tipo I (`8–64`, `16–64`, `24–64 Hz`, `40 dB` stopband), corte de latência (`128 ms`), grades `3×3` ANTES × DEPOIS e janelas ruído vs. SSVEP. |
| **03** | [`03_classificador_por_frequencia_beta.ipynb`](./03_classificador_por_frequencia_beta.ipynb) | [`03_relatorio_visualizacoes_cca_snr_beta.md`](../../relatorios/03_relatorio_visualizacoes_cca_snr_beta.md) | `analyze`, `cca_rho`, `fbcca_rho`, `itr_bpm`, `plot_visualizations`: `CCA` vs. `FBCCA` multi-janela (`0,2s` a `2,0s`), `ITR` de Wolpaw, validação exata de `SNR` contra `suppl_info` e diagnósticos `3a–3d` (`Hits` vs. `Misses`). |
| **04** | [`04_extracao_caracteristicas_snr_beta.ipynb`](./04_extracao_caracteristicas_snr_beta.ipynb) | [`04_relatorio_extracao_caracteristicas_ruido_beta.md`](../../relatorios/04_relatorio_extracao_caracteristicas_ruido_beta.md) | `extract_features`, `mec_inband_noise_variance`, `plot_stage4_features`: `FMD, FMN, MMDF, MMNF` + **4 features explícitas dos ruídos retirados** (`NOISE_LOW_EOG_DB`, `NOISE_HIGH_EMG_DB`, `NOISE_BASAL_DB`, `NOISE_INBAND_MEC_DB` / `SSVEP_MEC_RATIO_DB`) e diagonal `40×40`. |
| **05** | [`05_selecao_tunning_svm_beta.ipynb`](./05_selecao_tunning_svm_beta.ipynb) | [`05_relatorio_populacao_selecao_svm_beta.md`](../../relatorios/05_relatorio_populacao_selecao_svm_beta.md) | `run_all_subjects`, `evaluate_selectors_and_svm`, `plot_population_figures`: curvas populacionais (`A1`), projeção `PCA 2D`, seletores (`VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `RFE`) + `SVM` e redução de canais (`64 / 9 / 5 / 3 ch`, `A2`). |

---

## 2. Síntese dos Resultados Obtidos (`S1` a `S10` — 40 Alvos, Chance = 2,50%)

* **Ganho do Banco de Filtros Chebyshev sem Treinamento (`CCA` vs. `FBCCA` em `1,0 s`):**
  * `CCA` Simples (`6–80 Hz`): `42,00% ± 7,03%` (`54,7 bpm`, pico médio `70,7 bpm`)
  * `FBCCA` Chebyshev (`8–64 / 16–64 / 24–64 Hz`): **`48,62% ± 5,05%`** (**`64,8 bpm`**, pico médio **`85,6 bpm`**)
* **Auditoria Matemática da SNR vs. `.mat` Oficial (`suppl_info`):**
  * Erro absoluto médio (`MAE`) de apenas **`0,308 dB`** (ampla, `avgsig`) e **`0,328 dB`** (estreita, `occ`).
* **Seleção de Características + `SVM` em `S1` (Validação *Leave-One-Block-Out*):**
  * Filtro Simples (`9ch`, sem denoising): `61,25%` (`SelectKBest` / `RFE`)
  * Denoised Chebyshev + Features de Ruído (`9ch`): **`90,62%`** (`SelectKBest`), **`92,50%`** (`RFE`) e **`93,75%`** (`SelectPercentile 20%`)!
* **Média Populacional `SVM` (`S1..S10`) e Redução Espacial de Eletrodos:**
  * `9ch` Filtro Simples: `35,25% ± 7,88%` $\rightarrow$ `9ch` Denoised + Ruído: **`46,69% ± 10,36%`** (**`+11,44` pontos percentuais**, atingindo **`95,00%`** em `S3` e **`92,50%`** em `S1`)
  * Comparativo espacial Denoised + Ruído: `64ch = 51,88%` | `9ch = 46,69%` | `5ch = 46,38%` | `3ch = 40,50%`.
