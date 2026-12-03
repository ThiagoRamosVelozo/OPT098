# Relatório 02 — Etapa 2: Pré-Processamento (`car_clean` + `SSP` Ocular Frontal + Banco Chebyshev)

> **Gerado centralizadamente por [`a.py`](../a.py) + [`src/data/denoising.py`](../src/data/denoising.py) — Etapa 2 (Victor + Thiago + `02_preprocessing.ipynb`).**

## 1. Como os Dados Estão Sendo Pré-Processados e Por Quê

O filtro passa-faixa único simples (`Butterworth` convencional) não resolve o ruído do dataset BETA por três motivos biofísicos comprovados em *Liu et al. (2020)* e *DB-AFDNet*: (i) eletrodos periféricos/soltos contaminam a referência espacial comum; (ii) artefatos oculares frontais vazam para a região occipital; e (iii) o **ritmo Alfa espontâneo (`8–13 Hz`)** cai exatamente em cima das 40 frequências fundamentais (`8,0–15,8 Hz`). Nossa Etapa 2 resolve cada fonte na ordem correta:

1. **`car_clean` Anatômico + Detecção Robusta `MAD` em `log-SD` (incorporado do notebook do Thiago):**
   * **Como funciona:** Excluímos do cálculo da média espacial os 17 canais anatômicos periféricos/frontais (`FP1, FPZ, FP2, AF3, AF4, F7, F8, FT7, FT8, T7, T8, TP7, TP8, M1, M2, CB1, CB2`) e aplicamos o escore robusto `MAD` sobre o logaritmo do desvio-padrão de cada canal (`|z_robusto| > 4,0`), além de detectar canais mortos (`sd < 5%` da mediana) e discrepâncias locais nos occipitais (`> 3×` ou `< 1/3×`).
   * **Por que fazemos assim (sem usar `NaN`s):** Isso captura automaticamente tanto o eletrodo físico de referência `CZ` (`~0 µV`) quanto mastoides flutuantes extremos (como `M1` em `S9`, que tem `std = 1039,4 µV` contra `4,7 µV` do escalpo e arruinaria `OZ` num `CAR` ingênuo!). Diferente do rascunho anterior que zerava canais/trials com `NaN`, nós excluímos o canal ruim da referência espacial e gravamos flags booleanas auditáveis (`canal_ruim` e `artefato`), mantendo 100% das matrizes finitas para MNE, `scikit-learn` e PyTorch.
2. **Projeção Espacial Ocular Frontal (`SSP` / Regressão de Gratton & Coles no MNE):**
   * **Como e por quê:** Antes de descartar os canais da testa, isolamos a banda ocular lenta (`0,5–7,5 Hz`) nos sensores frontais (`FP1, FPZ, FP2, AF3, AF4`), estimamos o componente espacial dominante de piscadas/movimento ocular, subtraímos apenas essa contribuição lenta dos canais corticais (registrando um `mne.Projection` oficial em `epochs.info['projs']`) e aplicamos *soft-clamping* em surtos abruptos `> 200 µV` sem deslocar a fase do SSVEP.
3. **Proteção explícita do `CAR` para `9`, `5` e `3` canais:**
   * O `CAR` limpo é aplicado **uma única vez** sobre os canais saudáveis do escalpo antes de recortar subconjuntos. Recalcular `CAR` apenas sobre `3` canais vizinhos (`O1, OZ, O2`) subtrairia o próprio SSVEP (que chega em fase na região occipital), destruindo a SNR.
4. **Banco de Filtros Chebyshev Tipo I (`40 dB` na *stopband*, teto em `64 Hz`) + Corte de Latência Visual (`128 ms`):**
   * **Por que NÃO cortamos em `30 Hz`:** Em P300 corta-se em `30 Hz`, mas no SSVEP do BETA os harmônicos $2f, 3f, 4f$ vão até `~64 Hz` e são essenciais quando o fundamental está poluído por Alfa. Acima de `64 Hz`, *Liu et al. (2020)* (Seção `4.1`, pág. 5) mostram que a condução de volume atenua os harmônicos e sobra majoritariamente ruído muscular **EMG**.
   * **Por que 3 sub-bandas Chebyshev (`8–64 Hz`, `16–64 Hz`, `24–64 Hz`):** A Sub-banda 2 (`16–64 Hz`) elimina **100% do ritmo Alfa espontâneo (`8–13 Hz`)**, deixando os harmônicos $2f, 3f, 4f$ cristalinos!
   * **Por que `32` amostras (`128 ms`) de latência:** Na Seção `4.3` (Eq. 6), *Liu et al. (2020)* estimaram a latência visual real da via retino-genículo-estriada no BETA em `124,96 ± 14,81 ms` ($\approx 130\text{ ms}$). A `250 Hz`, `32` amostras correspondem a `128 ms` após o *onset* (`0,5 s`), descartando o transitório inicial sem resposta estacionária.

---

## 2. Auditoria `car_clean`, Artefatos `> 200 µV` e Projeção Ocular Frontal (`SSP`) por Voluntário

| Sujeito | Canais Ruins (car_clean) | Trials > 200 µV (Antes) | Trials > 200 µV (Depois) | Trials c/ Surto Suavizado | Var. Ocular Capturada pelo SSP (%) |
| --- | --- | --- | --- | --- | --- |
| S1 | CZ M1 M2 | 0 | 0 | 17 | 30.13 |
| S2 | M1 CPZ M2 | 0 | 0 | 0 | 56.25 |
| S3 | CZ M1 CPZ M2 | 0 | 0 | 1 | 50.23 |
| S4 | CZ M1 CPZ M2 | 0 | 2 | 22 | 9.78 |
| S5 | C1 C2 M1 CPZ CP2 M2 | 0 | 0 | 1 | 48.59 |
| S6 | M1 CPZ M2 PZ | 0 | 5 | 0 | 47.77 |
| S7 | CZ M1 M2 | 0 | 3 | 0 | 44.68 |
| S8 | M1 CPZ M2 | 0 | 8 | 85 | 0.20 |
| S9 | M1 | 0 | 0 | 69 | 0.40 |
| S10 | C2 M1 M2 | 2 | 2 | 159 | 0.21 |

---

## 3. Gráficos de Pré-Processamento (`S1`, Trial `0`, Alvo `8,6 Hz`) e Como Interpretá-los

### 3.1. Grade `3×3` no Domínio do Tempo nos 9 Canais Occipitais (`2a`)
![Antes x Depois no Tempo](figs/S1_2a_antes_depois_tempo.png)
* **O que significa e como interpretar:** Compara nos 9 eletrodos occipitais o sinal bruto centrado (cinza) contra o sinal limpo pós-`SSP + car_clean + Chebyshev 8–64 Hz` (azul). Observe como as flutuações lentas de fundo (deriva de linha de base) e serrilhados musculares de alta frequência desaparecem, revelando uma oscilação periódica regular e estacionária em torno de `0 µV` pronta para extração de atributos.

### 3.2. Grade `3×3` no Domínio da Frequência — PSD de Welch (`2b`)
![Antes x Depois no Espectro](figs/S1_2b_antes_depois_espectro.png)
* **O que significa e como interpretar:** Mostra a Densidade Espectral de Potência em escala logarítmica (`µV²/Hz`). As linhas pontilhadas laranjas indicam a fundamental $1f = 8,6\text{ Hz}$ e seus harmônicos ($17,2; 25,8; 34,4; 43,0\text{ Hz}$). Note três fatos cruciais: (1) abaixo de `8 Hz` (EOG ocular) e acima de `64 Hz` (EMG muscular), a curva azul cai abruptamente em mais de 4 ordens de grandeza (`-40 dB`); (2) o vale em `50 Hz` confirma o filtro Notch de hardware do artigo; e (3) em `O1, OZ, O2, POZ`, os picos estreitos cravados sobre as linhas pontilhadas laranjas ($1f$ e especialmente $2f = 17,2\text{ Hz}$) permanecem intactos!

### 3.3. Comprovação Física: Janelas sem Estímulo (Ruído Basal) vs. Janela Estimulada Limpa (`2c`)
![Ruído Basal vs Estímulo SSVEP](figs/S1_2c_janelas_ruido_vs_ssvep.png)
* **O que significa e como interpretar:** Contrasta o espectro médio nos `9` occipitais durante os intervalos sem piscar na tela (`pré` e `pós-estímulo`, tracejado) contra os `2,0 s` de estimulação luminosa (azul). Os picos agudos em $1f, 2f, 3f$ existem **exclusivamente** durante a estimulação visual, provando que os padrões ressaltados pela limpeza são resposta neural evocada legítima e não artefato do filtro.

### 3.4. Único Evento em 8 Canais Isolados Antes × Depois (`2d` — estilo `02_preprocessing.ipynb` + Thiago)
![Evento Único em 8 Canais](figs/S1_2d_evento_8canais_antes_depois.png)
* **O que significa e como interpretar:** Exibe `0,5 s` (`~4,3` ciclos de `8,6 Hz`) em `FZ, CZ, P3, PZ, P4, PO7, PO8, OZ`. Veja no painel `Canal: CZ [canal_ruim/ref]` como o traço bruto cinza era praticamente uma reta em `0 µV` (referência física da coleta) e foi corretamente sinalizado pelo `car_clean`, enquanto em `PO7, PO8, OZ` a curva vermelha elimina o ruído agudo preservando os ciclos senoidais limpos.
