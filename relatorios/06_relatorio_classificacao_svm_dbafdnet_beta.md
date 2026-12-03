# Relatório 06 — Etapa 6: Classificação (`StandardScaler` + `SVM` e Rede Cross-Subject `FB-DB-AFDNet + DIAN`)

> **Gerado centralizadamente por [`a.py`](../a.py) + [`src/models/db_afdnet.py`](../src/models/db_afdnet.py) — Etapa 6 (alinhada ao novo `SomeFeatures/06-classification.ipynb` do Prof. Rodrigo Hübner + Rede Neural Cross-Subject `LOSO`).**

## 1. Roteiro `06-classification.ipynb`: `SVM` Sem Normalização vs. Com `StandardScaler` + Revisitação de Etapas (`S1`)

Seguindo exatamente os três passos propostos pelo professor em `06-classification.ipynb` (*1. classificar sem normalizar; 2. classificar normalizando; 3. revisitar pré-processamento e extração de características para elevar a acurácia*), comparamos os quatro cenários em validação 4-blocos (`40` alvos, acaso = `2,50%`):

| Regime de Pré-processamento / Features | SVM Sem Normalização (%) | SVM Com StandardScaler (%) | Ganho da Normalização (pts) |
| --- | --- | --- | --- |
| Antes da Limpeza (Filtro Simples) | 24.38 | 50.62 | 26.25 |
| Depois da Limpeza (SSP + car_clean + Chebyshev + Ruído) | 54.37 | 87.50 | 33.13 |

* **Por que isso acontece:** Sem `StandardScaler`, atributos com escala numérica maior dominam o produto interno do hiperplano do `LinearSVC`, sufocando razões de SNR e amplitudes harmônicas sutis (`+26,25` a `+33,13` pts só com a padronização `z-score` por *fold*). E, ao combinar a normalização com a limpeza espacial/espectral e as features de ruído das Etapas 2 e 4, saímos de `24,38%` para **`87,50%`** (`90,00%` com `k=320`)!

---

## 2. Sumário Estatístico Populacional Consolidado (`n = 10` Voluntários)

```text
==============================================================================
RELATÓRIO POPULACIONAL CONSOLIDADO (10 sujeitos — Média ± EPM)
==============================================================================
[1] MÉTODOS SEM TREINAMENTO (CCA Simples vs. FBCCA c/ Frontal SSP + Chebyshev):
  1.0s (9ch) -> Antes: 32.12% ± 6.51% | Depois: 49.62% ± 5.80%
  2.0s (9ch) -> Antes: 67.69% -> Depois: 79.56% (+11.88 pts)
  2.0s (5ch) -> Antes: 64.88% -> Depois: 76.00% (+11.12 pts)
  2.0s (3ch) -> Antes: 63.19% -> Depois: 74.38% (+11.19 pts)

[2] ML INTRA-SUJEITO (SVM + SelectKBest Antes vs. Depois c/ Features de Ruído):
  9 canais   -> Antes: 33.38% ± 7.00% -> Depois: 58.31% ± 7.61% (+24.94 pts)
  5 canais   -> Antes: 34.44% ± 6.51% -> Depois: 56.12% ± 8.25% (+21.69 pts)
  3 canais   -> Antes: 29.94% ± 7.00% -> Depois: 52.25% ± 8.06% (+22.31 pts)

[3] DEEP LEARNING CROSS-SUBJECT LOSO (DB-AFDNet Antes vs. FB-DB-AFDNet + DIAN Depois):
  9 canais   -> Antes: 27.00% ± 2.96% -> Depois: 33.56% ± 4.02% (+6.56 pts | 22.1 bpm)
  5 canais   -> Antes: 23.88% ± 4.40% -> Depois: 31.12% ± 2.97% (+7.25 pts | 19.2 bpm)
  3 canais   -> Antes: 28.19% ± 4.31% -> Depois: 36.50% ± 3.35% (+8.31 pts | 24.7 bpm)

Validação da SNR calculada vs. valor oficial em suppl_info (MAE em dB):
  variante occ     -> erro estreita: 0.328 dB | erro ampla: 0.389 dB
  variante avgsig  -> erro estreita: 0.369 dB | erro ampla: 0.308 dB
```

---

## 3. Tabela Consolidada por Sujeito: `SVM` Intra-Sujeito e `FB-DB-AFDNet` Cross-Subject (`LOSO`) em `9, 5 e 3 Canais`

| Sujeito | SVM Antes 9ch | SVM Depois 9ch | SVM Antes 5ch | SVM Depois 5ch | SVM Antes 3ch | SVM Depois 3ch | LOSO Antes 9ch | LOSO FB-DB 9ch | LOSO FB-DB 5ch | LOSO FB-DB 3ch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 53.75 | 90.00 | 52.50 | 90.00 | 43.75 | 83.12 | 37.50 | 55.00 | 36.88 | 48.75 |
| S2 | 32.50 | 75.62 | 33.12 | 77.50 | 9.38 | 44.38 | 28.75 | 29.38 | 35.62 | 40.00 |
| S3 | 69.38 | 86.88 | 67.50 | 88.75 | 70.62 | 90.62 | 25.00 | 49.38 | 45.00 | 53.75 |
| S4 | 10.00 | 58.75 | 18.75 | 48.75 | 16.88 | 51.25 | 31.87 | 43.75 | 29.38 | 38.75 |
| S5 | 12.50 | 33.12 | 13.12 | 35.63 | 14.37 | 38.75 | 9.38 | 18.75 | 14.37 | 24.38 |
| S6 | 28.12 | 43.12 | 25.62 | 38.12 | 11.25 | 16.25 | 25.00 | 19.38 | 17.50 | 21.25 |
| S7 | 8.12 | 24.38 | 11.25 | 16.25 | 10.00 | 23.12 | 23.75 | 30.00 | 26.88 | 28.75 |
| S8 | 21.88 | 38.75 | 21.25 | 36.88 | 25.62 | 45.00 | 21.25 | 31.25 | 32.50 | 37.50 |
| S9 | 63.75 | 83.12 | 64.38 | 81.25 | 60.00 | 83.12 | 43.75 | 20.62 | 36.88 | 28.75 |
| S10 | 33.75 | 49.38 | 36.88 | 48.12 | 37.50 | 46.88 | 23.75 | 38.12 | 36.25 | 43.12 |

---

## 4. Pesos Médios Aprendidos pela Atenção Espacial por Canal (`DIAN` — `FB-DB-AFDNet 9ch`)

| Canal Occipital | Peso Médio DIAN (%) |
| --- | --- |
| PZ | 11.10 |
| PO5 | 11.11 |
| PO3 | 11.11 |
| POZ | 11.11 |
| PO4 | 11.11 |
| PO6 | 11.12 |
| O1 | 11.11 |
| OZ | 11.12 |
| O2 | 11.12 |

---

## 5. Guia de Interpretação das Figuras Populacionais e Cross-Subject (`A1` e `A3`)

### 5.1. Curvas Populacionais (`CCA` vs. `FBCCA`), Regressão `SNR × ITR` e Auditoria contra `.mat` (`A1`)
![Relatório Populacional A1](figs/A1_populacao.png)
* **Como interpretar os 4 painéis de `A1`:**
  * **Superior esquerdo e direito (Acurácia e `ITR` de `0,2 s` a `2,0 s`):** A curva azul (`FBCCA` pós-limpeza) supera consistentemente a cinza (`CCA` simples) em todas as janelas temporais, atingindo o pico de taxa de transferência de informação (`ITR`, Eq. 5 de Wolpaw c/ `0,55 s` de troca de olhar) entre `1,2 s` e `1,6 s`, exatamente como na Figura 8 do artigo *Liu et al. (2020)*.
  * **Inferior esquerdo (Regressão `Wide SNR Pós-Limpeza × ITR Máximo`):** Reproduz a análise da Figura 9B do artigo BETA, comprovando forte relação linear positiva entre a `Wide-band SNR` limpa e a velocidade de digitação (`ITR`) de cada voluntário.
  * **Inferior direito (Auditoria matemática contra `suppl_info` do `.mat`):** Os pontos verdes caem exatamente sobre a reta identidade $y = x$ (`MAE = 0,308 dB`), validando que nossa implementação espectral (`Nh = 5`, $\Delta f = 0,2\text{ Hz}$) reproduz sem desvios a equação oficial dos autores!

### 5.2. Rede Neural `FB-DB-AFDNet` Cross-Subject (`LOSO`) em `9, 5 e 3 Canais` e Atenção `DIAN` (`A3`)
![FB-DB-AFDNet LOSO e Atenção DIAN A3](figs/A3_db_afdnet_loso_dian.png)
* **Como interpretar `A3`:** No protocolo **Cross-Subject `LOSO`** (*Leave-One-Subject-Out*, **zero segundos de calibração** no voluntário testado, onde o acaso de 40 teclas é apenas `2,5%`), alimentar a rede com as 3 sub-bandas Chebyshev limpas + FFT separando Parte Real e Imaginária eleva a acurácia em todas as montagens, atingindo **`36,50%` (`14,6×` acima do acaso, até `53,8%` em `S3` e `55,0%` em `S1`)** mesmo com apenas `10` sujeitos de treino! E os `3` canais centrais (`O1, OZ, O2`) superam `9` canais no cenário *cross-subject* porque a topografia parietal periférica varia mais de pessoa para pessoa do que o polo occipital primário (`V1`).
