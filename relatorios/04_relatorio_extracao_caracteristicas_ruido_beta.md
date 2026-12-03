# Relatório 04 — Etapa 4: Extração das Características (Análise Crítica de `04-features.ipynb` + Features de Ruído e Sub-bandas)

> **Gerado centralizadamente por [`a.py`](../a.py) + [`src/data/denoising.py`](../src/data/denoising.py) — Etapa 4 (alinhada a `SomeFeatures/04-features.ipynb` do Prof. Rodrigo Hübner, com justificativa biofísica e estatística de manutenção vs. descarte).**

## 1. Retomada das Características do Professor (`04-features.ipynb` — Phinyomark et al., 2008): O Que Faz Sentido Manter e O Que Descartar no SSVEP

No notebook `SomeFeatures/04-features.ipynb`, o Prof. Rodrigo Hübner apresenta **9 características clássicas** (além de `log_det` comentada no código) extraídas originalmente do artigo de **Phinyomark, Limsakul & Phukpattaranont (2008), *"EMG Feature Extraction for Tolerance of White Gaussian Noise"***. Para não aplicar fórmulas de eletromiografia (EMG muscular) de forma cega sobre eletroencefalografia visual (SSVEP-EEG de 40 classes, `8,0–15,8 Hz`), implementamos e auditamos todas elas em `S{n}_features.csv.gz` e justificamos abaixo **quais fazem sentido manter** e **quais descartamos na matriz de classificação** (`extract_ml_feature_vectors`):

### 1.1. Características do Domínio do Tempo (`04-features.ipynb`)
Para um segmento discreto $x_1, x_2, \dots, x_N$ (`N = 500` amostras em `2,0 s` pós-latência):

| Característica (`04-features.ipynb`) | Definição Matemática | O que mede fisicamente | Decisão p/ Classificação SSVEP e Justificativa |
| :--- | :--- | :--- | :--- |
| **`ZC`** (*Zero Crossing*) | $\sum_{i=1}^{N-1} \mathbb{I}(x_i x_{i+1} < 0 \wedge \lvert x_i - x_{i+1}\rvert \ge \epsilon)$ | Contagem de inversões de polaridade (com zona morta $\epsilon$ contra ruído térmico). | **MANTIDA (`ROC AUC = 0,658`, Top 4 geral!).** Em uma senóide estacionária SSVEP limpa de frequência $f_0$, o número de cruzamentos por zero é diretamente proporcional à frequência do estímulo ($ZC \approx 2 f_0 T$). |
| **`RMS`** (*Root Mean Square*) | $\sqrt{\frac{1}{N}\sum_{i=1}^{N} \lvert x_i\rvert^2}$ | Amplitude quadrática média (envelope de energia efetiva do canal). | **MANTIDA no CSV/diagnóstico (`AUC = 0,562`), substituída por amplitude específica por sub-banda no SVM.** Mede a intensidade global de ativação occipital, mas sozinha não sabe diferenciar `8,2 Hz` de `15,4 Hz`. |
| **`VAR`** (*Variance of EMG*) | $\frac{1}{N-1}\sum_{i=1}^{N} x_i^2$ | Potência temporal média do sinal centrado ($\mu = 0$). | **DESCARTADA do vetor classificador (`AUC = 0,564`).** Em sinais EEG filtrados passa-alta (média zero), $\text{VAR} = \frac{N}{N-1}\text{RMS}^2$: é matematicamente **colinear/redundante** com `RMS` e infla a dimensionalidade sem informação nova. |
| **`WAMP`** (*Willison Amplitude*) | $\sum_{i=1}^{N-1} \mathbb{I}(\lvert x_i - x_{i+1}\rvert > x_{\text{lim}})$ | Conta saltos abruptos entre amostras adjacentes acima de um limiar. | **DESCARTADA do vetor classificador (`ROC AUC = 0,505` $\approx$ acaso!).** Foi criada para contar disparos impulsivos de unidades motoras em contrações **EMG** (`>100 µV`). No EEG, o SSVEP legítimo é suave e pequeno (`0,05–0,30 µV`, Fig. 2C do artigo BETA); quem dispara `WAMP` são espículas de ruído muscular residual! |
| **`WL`** (*Waveform Length*) | $\sum_{i=1}^{N-1} \lvert x_{i+1} - x_i\rvert$ | Comprimento acumulado da trajetória (aproxima $\sum \lvert dx/dt\rvert$). | **DESCARTADA do vetor classificador (`ROC AUC = 0,508` $\approx$ acaso!).** Como derivada de 1ª ordem amplifica linearmente altas frequências ($\propto f \cdot A(f)$), `WL` no EEG é dominada pelo ruído de fundo residual acima de `40 Hz` em vez do alvo fundamental (`8–15,8 Hz`). |
| **`LOG` / `log_det`** *(comentada em `04-features.ipynb`)* | $\exp\left(\frac{1}{N}\sum_{i=1}^{N} \ln\lvert x_i\rvert\right)$ | Estimador não-linear do grau de força de contração muscular. | **NÃO EXTRAÍDA / DESCARTADA.** Em oscilações senoidais SSVEP que cruzam zero centenas de vezes por segundo, $\ln\lvert x_i\rvert \to -\infty$ nos cruzamentos por zero, gerando instabilidade numérica severa sem significado espectral. |

### 1.2. Características do Domínio da Frequência (`04-features.ipynb`)
Seja $P_j = \lvert X(f_j)\rvert^2$ a PSD e $A_j = \lvert X(f_j)\rvert$ a amplitude espectral na banda `7–80 Hz` *(nota técnica: no snippet didático do tutorial `fmd(w)` calculava apenas a metade da soma `sum(PSD)/2`, que é o limiar de potência acumulada; aqui implementamos também a frequência exata $f_m$ em `Hz` onde o espectro atinge 50% da energia/amplitude, fiel à definição de Phinyomark, 2008)*:

* **`FMD` (*Median Frequency*, `AUC = 0,631`) e `FMN` (*Mean Frequency*, `AUC = 0,635`) — MANTIDAS:** Medem a frequência mediana ($\sum_{j=1}^m P_j = \frac{1}{2}\sum_{j=1}^M P_j$) e o centroide espectral ($\sum f_j P_j / \sum P_j$). Quando o usuário olha para uma tecla mais rápida (`15,8 Hz` vs. `8,0 Hz`), a fundamental e os harmônicos deslocam o centro de massa do espectro de `OZ` sistematicamente!
* **`MMDF` (*Modified Median Frequency*, `AUC = 0,585`) e `MMNF` (*Modified Mean Frequency*, `AUC = 0,578`) — MANTIDAS:** Usam o espectro de amplitude $A_j = \sqrt{P_j}$ em vez de $P_j$, reduzindo o peso quadrático de *outliers* espectrais exatamente como Phinyomark (2008) formulou para tolerância a ruído branco gaussiano.

### 1.3. Características Específicas para SSVEP e Ruídos Explícitos Removidos (Pedido do Professor na Apresentação)
Para resolver o ponto central cobrado na banca (*"transformar os ruídos retirados em característica"* e separar as 40 frequências próximas de `0,2 Hz`), extraímos e levamos para a seleção/classificação:

1. **5 Energias dos Ruídos Retirados por Canal (`dB`):**
   * `NOISE_LOW_EOG_DB` (`0,5–8,0 Hz`): Energia de deriva lenta e artefato ocular abaixo da banda SSVEP;
   * `NOISE_FRONTAL_SSP_DB`: Energia ocular subtraída pela projeção espacial frontal `SSP` (`FP1/FPZ/FP2`);
   * `NOISE_HIGH_EMG_DB` (`64,0–100,0 Hz`): Energia muscular cervical/facial removida acima do teto de `64 Hz`;
   * `NOISE_BASAL_DB`: Energia de fundo nos intervalos sem estímulo (`[-0,5, 0] s` e pós-estímulo);
   * `NOISE_INBAND_MEC_DB` e `SSVEP_MEC_RATIO_DB` (`ROC AUC = 0,785`, **Top 2 geral!**): Usando a projeção ortogonal **MEC** (*Friman et al., 2007*, citado na Seção `4.4.2` do artigo BETA: $\tilde{N} = X - Q(Q^T Q)^{-1}Q^T X$), separamos matematicamente o **ruído de fundo e Alfa espontâneo que caem DENTRO de `8–64 Hz`** da energia senoidal travada nos harmônicos!
2. **SNRs Estreita, Ampla e Amplitude Harmônica nas 3 Sub-bandas Chebyshev (`SNR_SB1_DB`, `SNR_SB2_DB`, `SNR_SB3_DB`):**
   * `SNR_SB2_DB` (`16–64 Hz`) atingiu **`ROC AUC = 0,860` (Top 1 absoluto entre todas as 18 features!)**, confirmando que medir os harmônicos $2f..4f$ após eliminar o ritmo Alfa espontâneo (`8–13 Hz`) é o preditor mais limpo e confiável do dataset BETA.

---

## 2. Tabela `HIT × MISS` por Canal Occipital (`S1`)

| Canal | Resultado | RMS | WL | ZC | FMD (Hz) | MMDF (Hz) | EOG <8Hz (dB) | SSP Frontal (dB) | EMG >64Hz (dB) | MEC In-Band (dB) | SNR SB1 (dB) | SNR SB2 (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| O1 | MISS | 6.71 | 1906.88 | 114.97 | 22.49 | 31.61 | 14.34 | -13.05 | 14.18 | 15.42 | -11.08 | -14.81 |
| O1 | HIT | 7.24 | 2014.25 | 112.13 | 21.26 | 31.20 | 14.47 | -13.45 | 14.80 | 15.55 | -9.03 | -10.35 |
| O2 | MISS | 8.95 | 2764.04 | 126.61 | 27.40 | 34.42 | 14.62 | -14.27 | 17.64 | 18.24 | -12.81 | -15.86 |
| O2 | HIT | 9.05 | 2681.01 | 119.86 | 24.84 | 33.99 | 14.62 | -14.74 | 17.35 | 17.86 | -10.24 | -11.48 |
| OZ | MISS | 7.01 | 1936.88 | 111.31 | 21.06 | 30.71 | 13.99 | -13.94 | 14.32 | 15.57 | -10.08 | -14.09 |
| OZ | HIT | 7.51 | 1977.20 | 105.35 | 19.82 | 29.96 | 14.12 | -14.30 | 14.44 | 15.39 | -7.86 | -9.31 |
| PO3 | MISS | 4.00 | 989.50 | 100.53 | 18.52 | 25.98 | 12.73 | -12.47 | 7.94 | 11.39 | -13.79 | -17.45 |
| PO3 | HIT | 4.01 | 988.24 | 100.38 | 18.44 | 25.95 | 12.88 | -12.74 | 8.35 | 11.23 | -12.18 | -13.42 |
| PO4 | MISS | 4.42 | 1129.23 | 105.00 | 19.41 | 27.15 | 12.75 | -18.11 | 9.48 | 12.30 | -14.54 | -16.59 |
| PO4 | HIT | 4.38 | 1104.34 | 101.26 | 18.84 | 26.90 | 12.83 | -18.60 | 9.26 | 12.06 | -12.66 | -13.58 |
| PO5 | MISS | 4.15 | 1131.34 | 111.53 | 21.35 | 28.69 | 13.11 | -9.97 | 8.88 | 12.00 | -17.57 | -19.68 |
| PO5 | HIT | 4.04 | 1092.85 | 109.38 | 20.91 | 28.60 | 13.09 | -10.57 | 8.95 | 11.70 | -16.23 | -17.16 |
| PO6 | MISS | 6.39 | 1929.46 | 125.52 | 25.76 | 33.54 | 14.19 | -12.87 | 14.69 | 15.60 | -16.03 | -17.47 |
| PO6 | HIT | 6.31 | 1864.55 | 121.11 | 24.69 | 32.44 | 14.24 | -13.59 | 14.23 | 15.35 | -13.95 | -14.46 |
| POZ | MISS | 4.16 | 983.26 | 97.76 | 17.78 | 25.29 | 12.45 | -15.45 | 8.07 | 11.33 | -12.08 | -16.42 |
| POZ | HIT | 4.21 | 973.47 | 93.49 | 17.04 | 24.78 | 12.55 | -15.49 | 8.16 | 11.05 | -9.82 | -11.58 |
| PZ | MISS | 2.70 | 580.11 | 87.68 | 17.33 | 22.52 | 9.79 | -12.12 | 0.60 | 7.95 | -13.59 | -15.33 |
| PZ | HIT | 2.69 | 571.99 | 85.61 | 17.34 | 21.98 | 9.85 | -11.99 | 0.84 | 7.97 | -13.34 | -12.57 |

---

## 3. Figura `4a` — Ruídos Transformados em Features e Diagonal `40×40` Pós-Limpeza (Como Interpretar)

![Decomposição dos Ruídos e Diagonal SNR](figs/S1_4a_ruidos_e_diagonal_snr.png)

* **Painel esquerdo (Perfil espacial dos 4 ruídos removidos):** Quantifica em `dB` quanto cada canal occipital tinha de deriva lenta/ocular `< 8 Hz` (laranja), componente ocular frontal `SSP` (ciano), ruído residual *in-band* `MEC` `8–64 Hz` (vermelho) e ruído muscular `EMG > 64 Hz` (roxo — note como `O1, OZ, O2, PO6`, mais próximos da musculatura da nuca, concentram muito mais `EMG > 64 Hz` que `PZ`, que fica no topo parietal!). Ao transformar essas 4 energias em colunas explícitas do vetor de características, o classificador aprende a descontar canais momentaneamente tensos ou ruidosos.
* **Painel direito (Matriz `40×40` de SNR pós-limpeza):** Cada linha é a frequência real estimulada (`8,0` a `15,8 Hz`) e cada coluna é a frequência candidata avaliada. A **diagonal amarela nítida de ponta a ponta** mostra que, após nossa limpeza, para todas as 40 classes a raia candidata de maior SNR coincide com a frequência verdadeira do estímulo (inclusive destacando o brilho extra no canto superior direito `15,8 Hz`, correspondente à tecla `SPACE` maior descrita na Seção `4.2` do artigo!).
