# Notebooks Separados por Etapa (`01` a `06`) — Pipeline Completo (Victor + Thiago)

Este diretório contém os **6 notebooks Jupyter executados (`01` a `06`)** conectados centralizadamente ao [`a.py`](../../a.py), integrando os módulos compartilhados [`src/data/denoising.py`](../../src/data/denoising.py) e [`src/models/db_afdnet.py`](../../src/models/db_afdnet.py), alinhados às atualizações recentes do repositório `bneurd/tutoriais` do Prof. Rodrigo Hübner (`05-viz_selection.ipynb` e `06-classification.ipynb`) e às melhorias do notebook do Thiago (`BETADATASET.ipynb`), espelhando os **6 relatórios detalhados em Markdown** de [`relatorios/`](../../relatorios/README.md).

O pipeline opera **100% offline** sobre os arquivos locais de `data/raw/` (`S1.mat` a `S10.mat`) e guarda em cache local (`data/processed/` e `experiments/results/beta_out/`) tanto os espectros filtrados quanto o sumário `LOSO` da rede neural:

```powershell
.\.venv\Scripts\python.exe -u a.py
```

---

## 1. Mapeamento das 6 Etapas: Notebooks (`.ipynb`) $\leftrightarrow$ Relatórios Detalhados (`.md`)

| Etapa | Notebook Executado (`notebooks/tutoriais_beta/`) | Relatório Detalhado (`relatorios/`) | Conteúdo Centralizado (`a.py` + `src/`) |
| :---: | :--- | :--- | :--- |
| **01** | [`01_intro_e_carregamento_beta.ipynb`](./01_intro_e_carregamento_beta.ipynb) | [`01_relatorio_carregamento_beta.md`](../../relatorios/01_relatorio_carregamento_beta.md) | Auditoria de `S1..S10` (0 `NaN`/`Inf`), canais frontais `EOG` (`FP1, FPZ, FP2, AF3, AF4`) vs. occipitais (`9ch, 5ch, 3ch`), janela padronizada `FEATURE_WINDOW_S = 2,0 s` e figura `1a` (`OZ` vs. `FPZ`). |
| **02** | [`02_preprocessamento_e_mne_beta.ipynb`](./02_preprocessamento_e_mne_beta.ipynb) | [`02_relatorio_preprocessamento_beta.md`](../../relatorios/02_relatorio_preprocessamento_beta.md) | **`car_clean` Anatômico + `MAD` em `log-SD`** (detecta referência morta `CZ` e mastoide solto `M1 = 1039 µV` em `S9`), **Projeção Ocular Frontal `SSP`** no MNE (`FP1/FPZ/FP2`), **Banco Chebyshev Tipo I** (`8–64`, `16–64`, `24–64 Hz` + latência `128 ms`) e evento único em 8 canais (`2a–2d`). |
| **03** | [`03_classificador_por_frequencia_beta.ipynb`](./03_classificador_por_frequencia_beta.ipynb) | [`03_relatorio_visualizacoes_cca_snr_beta.md`](../../relatorios/03_relatorio_visualizacoes_cca_snr_beta.md) | Comparativo Antes (`CCA Simples`) vs. Depois (`FBCCA` limpo) em **`9`, `5` e `3` canais**, `ITR` de Wolpaw, auditoria da `SNR` contra o `.mat` (`MAE = 0,308 dB`) e `Hits × Misses` inclusive controlado por frequência-alvo (`3a–3e`). |
| **04** | [`04_extracao_caracteristicas_snr_beta.ipynb`](./04_extracao_caracteristicas_snr_beta.ipynb) | [`04_relatorio_extracao_caracteristicas_ruido_beta.md`](../../relatorios/04_relatorio_extracao_caracteristicas_ruido_beta.md) | Extração das **18 características por canal** (`WAMP, VAR, RMS, WL, ZC` + `FMD, FMN, MMDF, MMNF` + **6 features explícitas de ruído/MEC** + **3 SNRs Chebyshev**), exportação de `beta_s1_features.npy` e diagonal `40×40` (`4a`). |
| **05** | [`05_selecao_tunning_svm_beta.ipynb`](./05_selecao_tunning_svm_beta.ipynb) | [`05_relatorio_populacao_selecao_svm_beta.md`](../../relatorios/05_relatorio_populacao_selecao_svm_beta.md) | **`ECDF` com `signed_log1p`** (`A4`), **Ranking quantitativo `ROC AUC`** (`A5` — liderado por `SNR_SB2_DB = 0,860` e `SSVEP_MEC_RATIO_DB = 0,785`), `PCA 2D` e comparativo dos **5 seletores** (`VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `GenericUnivariateSelect`, `RFE`). |
| **06** | [`06_classificacao_svm_dbafdnet_beta.ipynb`](./06_classificacao_svm_dbafdnet_beta.ipynb) | [`06_relatorio_classificacao_svm_dbafdnet_beta.md`](../../relatorios/06_relatorio_classificacao_svm_dbafdnet_beta.md) | Impacto da normalização (`SVM` **Sem Normalização vs. Com `StandardScaler`**, subindo de `24,38%` para `87,50%` em `S1`), **`SVM` Antes × Depois** em `9, 5 e 3 ch` (`A2`) e Rede **`FB-DB-AFDNet + DIAN`** em **Cross-Subject `LOSO`** para `9, 5 e 3 ch` (`A3`). |

---

## 2. Resultados Consolidados (`S1` a `S10` — 40 Alvos, Chance = 2,50%)

| Família de Modelo | 9 Canais (Antes $\rightarrow$ Depois) | 5 Canais (Antes $\rightarrow$ Depois) | 3 Canais `O1, OZ, O2` (Antes $\rightarrow$ Depois) |
| :--- | :---: | :---: | :---: |
| **Sem Treino (`CCA` $\rightarrow$ `FBCCA`, `2,0 s`)** | `67,69%` $\rightarrow$ **`79,56%`** (`+11,88` pts) | `64,88%` $\rightarrow$ **`76,00%`** (`+11,12` pts) | `63,19%` $\rightarrow$ **`74,38%`** (`+11,19` pts) |
| **Intra-Sujeito (`SVM + SelectKBest`)** | `33,38%` $\rightarrow$ **`58,31%`** (`+24,94` pts) | `34,44%` $\rightarrow$ **`56,12%`** (`+21,69` pts) | `29,94%` $\rightarrow$ **`52,25%`** (`+22,31` pts) |
| **Cross-Subject `LOSO` (`DB-AFDNet` $\rightarrow$ `FB-DB-AFDNet + DIAN`)** | `27,00%` $\rightarrow$ **`33,56%`** (`+6,56` pts, `22,1 bpm`) | `23,88%` $\rightarrow$ **`31,12%`** (`+7,25` pts, `19,2 bpm`) | `28,19%` $\rightarrow$ **`36,50%`** (`+8,31` pts, **`24,7 bpm`**) |
