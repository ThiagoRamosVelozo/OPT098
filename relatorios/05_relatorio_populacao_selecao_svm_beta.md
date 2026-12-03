# Relatório 05 — Etapa 5: Avaliação Visual (`ECDF`, `ROC AUC`, `PCA`) e Seleção das Características

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 5 (alinhado à atualização de `SomeFeatures/05-viz_selection.ipynb` do Prof. Rodrigo Hübner).**

## 1. Distribuição Acumulada Empírica (`ECDF`) com Transformação `signed_log1p` (`Hit × Miss`)

![ECDF das Características Hit vs Miss](figs/A4_ecdf_features_hit_miss.png)

* **Por que usamos este gráfico:** Como orientado pelo professor em `05-viz_selection.ipynb`, histogramas dependem da largura dos *bins* e sofrem com escalas muito diferentes (`WL` na casa de `2.000` vs. `SNR` em `-12 dB`). A transformação $\operatorname{sign}(x)\ln(1+|x|)$ combinada à curva de degraus `ECDF` exibe 100% dos pontos amostrais na mesma régua de probabilidade acumulada (`0` a `1`).
* **Como interpretá-lo:** Quanto **maior a distância horizontal/vertical** entre a curva verde (`Hit`) e a curva vermelha (`Miss`), maior o poder discriminativo daquela característica. Veja na **1ª linha** (`SSVEP_MEC_RATIO_DB`, `SNR_SB1_DB`, `SNR_SB2_DB`) como as duas curvas ficam completamente abertas sem se cruzar; na **3ª linha** (`FMD, FMN, MMDF, MMNF`) há separação intermediária consistente; já na **4ª linha** (`VAR, RMS, WL, WAMP` — atributos clássicos de EMG de superfície) as curvas verde e vermelha se entrelaçam quase sobrepostas, confirmando visualmente o descarte de `WAMP` e `WL` feito na Etapa 4!

---

## 2. Ranking Quantitativo das 18 Características por `ROC AUC` (`Hit × Miss`)

Usando `sklearn.metrics.roc_auc_score` (`separabilidade = max(AUC, 1 - AUC)`, onde `0,500` representa puro acaso e `1,000` separação perfeita), ordenamos objetivamente todas as 18 características extraídas na Etapa 4:

| Rank | Característica | ROC_AUC_Separabilidade |
| --- | --- | --- |
| 1 | SNR_SB2_DB | 0.860 |
| 2 | SSVEP_MEC_RATIO_DB | 0.785 |
| 3 | SNR_SB1_DB | 0.777 |
| 4 | ZC | 0.658 |
| 5 | FMN | 0.635 |
| 6 | FMD | 0.631 |
| 7 | MMDF | 0.585 |
| 8 | MMNF | 0.578 |
| 9 | VAR | 0.564 |
| 10 | RMS | 0.562 |
| 11 | NOISE_INBAND_MEC_DB | 0.541 |
| 12 | NOISE_FRONTAL_SSP_DB | 0.537 |
| 13 | SNR_SB3_DB | 0.528 |
| 14 | NOISE_LOW_EOG_DB | 0.520 |
| 15 | NOISE_HIGH_EMG_DB | 0.510 |
| 16 | WL | 0.508 |
| 17 | WAMP | 0.505 |
| 18 | NOISE_BASAL_DB | 0.504 |

![Ranking ROC AUC das 18 Características](figs/A5_roc_auc_ranking.png)

* **Como interpretar o ranking `A5`:** As barras azul-escuras (`AUC >= 0,65`) mostram que a **Sub-banda 2 de Chebyshev (`SNR_SB2_DB`, `16–64 Hz`, livre de Alfa espontâneo)** é a característica isolada mais forte (`0,860`), seguida pela razão sinal-ruído ortogonal **`SSVEP_MEC_RATIO_DB` (`0,785`)**, **`SNR_SB1_DB` (`0,777`)** e pela taxa de cruzamentos por zero **`ZC` (`0,658`)**, seguidas pelas 4 frequências médias/medianas espectrais de Phinyomark (`FMN, FMD, MMDF, MMNF`). Já `WL` (`0,508`) e `WAMP` (`0,505`) encostam na linha tracejada vermelha de inutilidade estatística (`0,50`). *(Nota: as features de ruído bruto `NOISE_*` não têm como função prever sozinhas se houve `Hit`, mas sim atuar como **variáveis de calibração/covariáveis de controle** dentro do classificador multivariado para descontar a poluição de cada canal!)*

---

## 3. Comparativo Completo dos 5 Seletores de Características (`Desafio 1` de `05-viz_selection.ipynb`, `S1`)

Avaliamos todos os 5 métodos de seleção de atributos propostos pelo professor em validação cruzada *Leave-One-Block-Out* (40 alvos, chance = `2,50%`), sempre ajustando o seletor apenas nos 3 blocos de treino de cada *fold* (zero vazamento de dados):

| Pipeline de Seleção + SVM (4-Bloco) | 9ch Antes (Simples %) | 64ch Depois (Denoised+Ruído %) | 9ch Depois (Denoised+Ruído %) |
| --- | --- | --- | --- |
| SVM Puro (Sem Seleção) | 34.38 | 73.75 | 82.50 |
| VarianceThreshold + SVM | 34.38 | 73.75 | 82.50 |
| SelectKBest (k=240) + SVM | 50.62 | 85.00 | 87.50 |
| SelectPercentile (20%) + SVM | 50.63 | 82.50 | 85.62 |
| GenericUnivariateSelect (k=240) + SVM | 50.62 | 85.00 | 87.50 |
| RFE (n=180) + SVM | 28.12 | 84.38 | 86.25 |

* **Interpretação:** Os seletores ANOVA-F univariados (`SelectKBest` e `GenericUnivariateSelect`) elevam a acurácia de `82,50%` para **`87,50%`** em `9` canais (`90,00%` com `k=320`) e fazem a montagem cheia de `64` canais saltar de `73,75%` para **`85,00%`** ao podar automaticamente canais frontais/temporais sem resposta visual!

---

## 4. Projeção `PCA 2D` Pós-Limpeza e Comparativo por Subconjunto de Canais (`9, 5 e 3 ch`)

![Projeção PCA 2D e Seleção SVM A2](figs/A2_selecao_svm_canais.png)

* **Como interpretar `A2`:** No painel esquerdo, projetando as características pós-limpeza em apenas 2 componentes principais (`PC1 × PC2`), seis frequências SSVEP distintas formam agrupamentos (*clusters*) bem separados no espaço de atributos. No painel direito, vemos na média dos 10 sujeitos que o ganho da limpeza + seleção no `SVM` supera **+21 a +25 pontos percentuais** tanto em `9` quanto em `5` e `3` canais!
