# Relatórios Detalhados do Pipeline BETA (Etapas 01 a 06 — Victor + Thiago)

Todos os relatórios abaixo seguem exatamente a organização metodológica orientada pelo Prof. Rodrigo Hübner (`bneurd/tutoriais`), auditados contra o artigo original do dataset BETA (*Liu et al., 2020*) e gerados centralizadamente a partir do motor [`a.py`](../a.py) consumindo [`src/data/denoising.py`](../src/data/denoising.py) e [`src/models/db_afdnet.py`](../src/models/db_afdnet.py):

1. [**Etapa 01 — Carregamento de Dados, Metadados e Auditoria contra o Artigo Original do BETA**](./01_relatorio_carregamento_beta.md)
2. [**Etapa 02 — Pré-Processamento (`car_clean` + `SSP` Ocular Frontal + Banco Chebyshev)**](./02_relatorio_preprocessamento_beta.md)
3. [**Etapa 03 — Visualizações dos Dados, Padrões SSVEP e `Hits × Misses`**](./03_relatorio_visualizacoes_cca_snr_beta.md)
4. [**Etapa 04 — Extração das Características (Análise Crítica de `04-features.ipynb` + Ruídos e Sub-bandas)**](./04_relatorio_extracao_caracteristicas_ruido_beta.md)
5. [**Etapa 05 — Avaliação Visual (`ECDF`, `ROC AUC`, `PCA`) e Seleção das Características**](./05_relatorio_populacao_selecao_svm_beta.md)
6. [**Etapa 06 — Classificação (`StandardScaler` + `SVM` e Rede Cross-Subject `FB-DB-AFDNet + DIAN`)**](./06_relatorio_classificacao_svm_dbafdnet_beta.md)
