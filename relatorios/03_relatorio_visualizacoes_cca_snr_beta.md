# Relatório 03 — Etapa 3: Visualizações dos Dados, Padrões SSVEP e `Hits × Misses`

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 3 (organizada conforme `03_visualization.ipynb` do Prof. Rodrigo Hübner + análise de controle por alvo do Thiago).**

## 1. Objetivo das Visualizações na Etapa 3
Com o sinal já limpo na Etapa 2, a Etapa 3 visualiza **quais padrões físicos diferenciam uma classe da outra** (entre os 40 alvos de `8,0` a `15,8 Hz`) e **o que diferencia um acerto (`Hit`) de um erro (`Miss`)**, orientando diretamente quais características devemos extrair na Etapa 4 — além de validar matematicamente nossa implementação da `SNR` e da `ITR` contra os valores oficiais de *Liu et al. (2020)*.

## 2. Comparativo Antes (`CCA Simples`) × Depois (`FBCCA + car_clean + SSP + Chebyshev`) em `9`, `5` e `3` Canais (`2,0 s`)

| Sujeito | CCA 9ch (%) | FBCCA 9ch (%) | CCA 5ch (%) | FBCCA 5ch (%) | CCA 3ch (%) | FBCCA 3ch (%) | Wide SNR Antes (dB) | Wide SNR Depois (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 90.00 | 90.62 | 84.38 | 84.38 | 97.50 | 95.00 | -12.87 | -12.36 |
| S2 | 75.00 | 81.25 | 70.62 | 73.12 | 60.00 | 66.88 | -15.41 | -13.23 |
| S3 | 94.38 | 95.62 | 90.00 | 94.38 | 90.00 | 95.00 | -12.51 | -10.98 |
| S4 | 62.50 | 80.00 | 42.50 | 63.12 | 50.00 | 71.25 | -16.16 | -13.64 |
| S5 | 46.25 | 76.25 | 51.25 | 83.75 | 63.12 | 90.00 | -17.10 | -15.18 |
| S6 | 69.38 | 73.12 | 61.88 | 64.38 | 33.12 | 31.25 | -16.10 | -14.48 |
| S7 | 38.75 | 60.62 | 46.25 | 60.62 | 26.88 | 50.00 | -16.78 | -14.83 |
| S8 | 50.00 | 63.75 | 46.25 | 61.88 | 60.00 | 72.50 | -14.66 | -13.20 |
| S9 | 86.25 | 95.62 | 91.25 | 98.12 | 80.00 | 91.25 | -13.74 | -12.05 |
| S10 | 64.38 | 78.75 | 64.38 | 76.25 | 71.25 | 80.62 | -14.46 | -12.72 |

* **Média `9` canais:** `67.69%` $\rightarrow$ **`79.56%`** (`+11.88` pts)
* **Média `5` canais:** `64.88%` $\rightarrow$ **`76.00%`** (`+11.12` pts)
* **Média `3` canais (`O1, OZ, O2` c/ `car_clean`):** `63.19%` $\rightarrow$ **`74.38%`** (`+11.19` pts)
* **Ganho médio de `Wide-band SNR` nos occipitais após limpeza:** `-14.98 dB` $\rightarrow$ **`-13.27 dB`** (`+1,71 dB` em todos os 10 voluntários)!

---

## 3. Guia de Interpretação dos Gráficos da Etapa 3 (`S1`, Trial `0`)

### 3.1. Espectro de Amplitude FFT com Zero-Padding `0,2 Hz` nos 9 Canais Occipitais (`3a`)
![Espectro 3x3 do Trial](figs/S1_3a_espectro_trial.png)
* **Por que usamos e como interpretar:** Reproduz a resolução espectral exata de $\Delta f = 0,2\text{ Hz}$ (`1250` pontos FFT = `5 s` com zero-padding, Seção `4.2` de *Liu et al., 2020*) em cada canal occipital. As linhas tracejadas marcam $1f..5f$. Observe que em `OZ`, `O1`, `O2` e `POZ` o segundo harmônico ($2f = 17,2\text{ Hz}$) chega a ser **mais alto e mais limpo** que o fundamental ($8,6\text{ Hz}$), pois a banda `16–64 Hz` não sofre interferência do ritmo Alfa endógeno (`8–13 Hz`). Isso mostra visualmente por que features baseadas em sub-bandas harmônicas serão altamente discriminativas na Etapa 4!

### 3.2. Perfil de Decisão nos 40 Alvos: Antes (`CCA`) vs. Depois (`FBCCA`) (`3b`)
![Correlação CCA vs FBCCA](figs/S1_3b_cca_fbcca_trial.png)
* **Por que usamos e como interpretar:** Plota a pontuação atribuída a cada uma das 40 frequências candidatas (`8,0` a `15,8 Hz`) para um único trial. No `CCA` simples de banda única (esquerda), alvos vizinhos na faixa Alfa competem perigosamente com a frequência verdadeira (linha vermelha). No `FBCCA` pós-limpeza (direita), a combinação ponderada das 3 sub-bandas Chebyshev suprime os falsos picos laterais e isola com folga o alvo verdadeiro.

### 3.3. Distribuição `Hits × Misses` Antes vs. Depois da Limpeza por Canal (`3c`)
![SNR Hits vs Misses Antes e Depois](figs/S1_3c_snr_hits_misses.png)
* **Por que usamos e como interpretar:** Compara os *boxplots* de `Wide-band SNR` das tentativas acertadas (`Hit`, verde) contra as erradas (`Miss`, vermelho) antes (painel superior) e depois da limpeza (painel inferior). Após `SSP + car_clean + Chebyshev`, não apenas o número de acertos em `1,0 s` salta de `66/160` (`41,2%`) para `98/160` (`61,3%`), como a mediana dos `Hits` descola nitidamente para cima dos `Misses` nos canais `OZ, O1, O2, POZ`.

### 3.4. Escalabilidade para `9`, `5` e `3` Canais e Janelas de `0,2 s` a `2,0 s` (`3d`)
![Resumo Canais e Janelas](figs/S1_3d_hits_misses_resumo.png)
* **Por que usamos e como interpretar:** Demonstra à esquerda que nossa proteção espacial do `CAR` (`car_clean`) permite operar até com um *headset* mínimo de apenas **3 eletrodos secos (`O1, OZ, O2`)** mantendo alta acurácia, e à direita como a acurácia cresce conforme aumentamos a janela pós-latência de `0,2 s` até `2,0 s`.

### 3.5. `Hits × Misses` Controlado pelo Efeito $1/f$ da Frequência-Alvo (`3e` — incorporado do Thiago)
![Hits vs Misses Controlado por Frequência-Alvo](figs/S1_3e_hits_misses_controlado_alvo.png)
* **Por que usamos e como interpretar:** Como o próprio artigo do BETA demonstra na Figura 5 (Seção `4.2`), frequências mais baixas (`8–10 Hz`) e a tecla `SPACE` (`15,8 Hz`, maior área luminosa na tela) possuem SNR naturalmente maior que `14–15,6 Hz` devido ao decaimento fisiológico $1/f$ do EEG. No painel esquerdo vemos a `Wide SNR` pós-limpeza absoluta; no painel direito subtraímos a média dos 4 blocos de cada frequência-alvo ($\Delta\text{SNR}$ dentro do mesmo alvo). Como os `Hits` continuam acima da linha `0 dB` nos canais occipitais mesmo dentro da mesma tecla, fica provado que os erros decorrem também de flutuações momentâneas de atenção/ruído em trials específicos — justificando incluir **features explícitas do ruído instantâneo do trial** na Etapa 4!
