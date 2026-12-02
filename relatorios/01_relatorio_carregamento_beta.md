# Relatório 01 — Carregamento, Metadados e Auditoria Estrutural (Dataset BETA)

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 1.**

## 1. Diagnóstico Estrutural da Amostra de Referência (`S1`)

```text
==================================================================
S1: ESTRUTURA DETALHADA DO TENSOR data.EEG E METADADOS
==================================================================
shape bruto ......... (64, 750, 4, 40)  = (canais, amostras, blocos, alvos)
canais .............. 64  (primeiros: ['FP1', 'FPZ', 'FP2', 'AF3'] ... últimos: ['OZ', 'O2', 'CB2'])
amostras/epoch ...... 750  -> 3.00 s a 250 Hz (0.5 s pré + 2.0 s estímulo + 0.5 s pós)
blocos x alvos ...... 4 blocos x 40 alvos = 160 trials
frequências-alvo .... 8.0 a 15.8 Hz (ordem nativa: 8.6 ... 8.4 Hz)
faixa amplitude ..... [-566.19, 454.83] µV | NaN=0 | Inf=0
9 canais occipitais . ['PZ', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'O1', 'OZ', 'O2'] (índices [47, 53, 54, 55, 56, 57, 60, 61, 62])
idade / gênero ...... 26.5 anos / female
suppl_info oficial .. Narrow SNR=4.67 dB | Wide SNR=-12.48 dB | BCI Quotient=108.4
```

## 2. Perfil Demográfico e Fisiológico dos Voluntários Locais (`n = 10`)

| Sujeito | Idade | Gênero | Estímulo (s) | Narrow SNR .mat (dB) | Wide SNR .mat (dB) | BCI Quotient |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 26.50 | female | 2.00 | 4.67 | -12.48 | 108.44 |
| S2 | 17.42 | male | 2.00 | 2.64 | -15.00 | 92.10 |
| S3 | 27.83 | female | 2.00 | 5.74 | -12.06 | 111.19 |
| S4 | 35.50 | male | 2.00 | 1.81 | -15.77 | 87.09 |
| S5 | 26.42 | male | 2.00 | 0.84 | -16.77 | 80.58 |
| S6 | 23.00 | female | 2.00 | 2.60 | -15.74 | 87.26 |
| S7 | 22.50 | male | 2.00 | 1.73 | -16.40 | 83.00 |
| S8 | 28.00 | male | 2.00 | 3.71 | -14.33 | 96.45 |
| S9 | 21.33 | female | 2.00 | 4.67 | -13.33 | 102.94 |
| S10 | 20.08 | female | 2.00 | 4.08 | -14.03 | 98.37 |

## 3. Figura de Auditoria Inicial (`S1`)

![Visão Geral dos Voluntários e Traçado Bruto em OZ](figs/S1_1a_visao_geral_sujeitos.png)

## 4. Notas Técnicas da Etapa 1
* Os sinais do BETA já vêm amostrados a **250 Hz**, com filtro de hardware `0,15–200 Hz`, *notch* em `50 Hz` e FIR `3–100 Hz` de fase zero (referência física em `Cz`).
* Cada arquivo `S1..S15` armazena o tensor 4D `(64 canais, 750 amostras, 4 blocos, 40 alvos)` em microvolts (`µV`), convertido para `mne.EpochsArray` em Volts (`1e-6 V`) com `tmin = -0.5 s` (`0.0 s` = início exato da cintilação).
* Todos os **10 arquivos** passaram na checagem de integridade com **0 valores `NaN` e 0 valores `Inf`**.
