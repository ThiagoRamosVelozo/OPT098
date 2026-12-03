# Relatório 01 — Etapa 1: Carregamento de Dados, Metadados e Auditoria contra o Artigo Original do BETA

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 1 (organizada conforme roteiro do Prof. Rodrigo Hübner e auditada linha a linha contra Liu et al., *Frontiers in Neuroscience*, 2020).**

## 1. Como os Dados Estão Sendo Carregados e Por Que Fazemos Assim (Zero Pressuposições)

Antes de qualquer filtragem ou extração de atributos, auditamos a descrição oficial do dataset **BETA** (*Liu et al., 2020*, Seções `2.3` a `3.2`) para não cair em pressuposições incorretas comuns em pipelines genéricos de EEG:

1. **Estrutura nativa 4D e conversão fiel para `mne.EpochsArray` (`V` vs. `µV`):**
   * No arquivo `S{n}.mat`, `data.EEG` vem organizado como `(64 canais, N_amostras, 4 blocos, 40 alvos)` em microvolts (`µV`). Reorganizamos explicitamente os eixos para `(160 trials, 64 canais, N_amostras)` e multiplicamos por `1e-6` ao instanciar o `mne.EpochsArray` (pois o MNE opera internamente no Sistema Internacional em Volts), definindo `tmin = -0.5 s` sem aplicar *baseline subtraction* temporal cega que distorceria a fase estacionária.
2. **Condições reais de aquisição documentadas no artigo (`Seção 2.5` e `2.6`) que guiam nosso pipeline:**
   * **Fora de gaiola de Faraday:** Os 70 voluntários foram gravados **fora de sala com blindagem eletromagnética** (*outside the electromagnetic shielding room*), resultando em uma `Wide-band SNR` populacional severa de `-13,78 ± 2,31 dB` — motivo direto do excesso de ruído observado pelo professor na apresentação.
   * **Filtro Notch de `50 Hz` e Passa-faixa `3–100 Hz` já aplicados na origem:** O amplificador Neuroscan SynAmps2 aplicou filtro de hardware `0,15–200 Hz` e **Notch físico em `50 Hz`** (rede elétrica de Pequim, visível como vale em `50 Hz`), seguido nos dados distribuídos por `eegfilt` de fase zero (`3–100 Hz`) no EEGLAB e *downsampling* de `1.000 Hz` para **`250 Hz`**. Por isso, **não aplicamos Notch equivocado de `60 Hz`** (padrão brasileiro) sobre os dados.
   * **Eletrodo `Cz` como referência física (`Seção 2.5`):** O artigo explicita que *"The vertex electrode Cz was used as a reference"*. Logo, `CZ` possui amplitude próxima de `0 µV` nos arquivos `.mat` por construção física da coleta — não é um erro aleatório de leitura, mas precisa ser identificado na Etapa 2 para não distorcer estatísticas de variância.
   * **Duração distinta entre grupos (`Seção 2.4` e `3.1`):** Cada tentativa inclui **`0,5 s` pré-estímulo** (dica visual vermelha), **`2,0 s` de estímulo em `S1–S15`** (`750` amostras = `3,0 s` totais) ou **`3,0 s` de estímulo em `S16–S70`** (`1.000` amostras = `4,0 s` totais), e **`0,5 s` pós-estímulo**. Por isso, padronizamos `FEATURE_WINDOW_S = 2,0 s`, garantindo compatibilidade exata caso o pipeline rode em `S1–S10` ou nos `70` sujeitos.
   * **Ordem não-monotônica das 40 frequências (`Seção 2.3`, Teclado QWERTY):** No teclado virtual QWERTY (`JFPM`, `8,0` a `15,8 Hz` com passo $\Delta f = 0,2\text{ Hz}$), o índice $k=1..40$ segue a ordem dos caracteres (`.`, `,`, `<`, `a..z`, `0..9`, `SPACE`) e **não** a ordem crescente de frequência (`target_freqs[0] = 8,6 Hz`, ..., `target_freqs[39] = 8,4 Hz`). Lemos `suppl_info.freqs` diretamente de cada `.mat` e criamos o mapeamento `sorted_order` (`8,0` $\rightarrow$ `15,8 Hz`) para evitar rótulos trocados entre alvos.
   * **Preservação inicial dos 64 canais:** Embora a análise SSVEP online do artigo use os **9 canais parieto-occipitais** (`PZ, PO5, PO3, POZ, PO4, PO6, O1, OZ, O2`), carregamos os **64 canais completos** na Etapa 1 porque a Etapa 2 precisa dos eletrodos frontais (`FP1, FPZ, FP2, AF3, AF4`) para estimar artefatos oculares (`SSP`) e da touca limpa (`car_clean`) para calcular o `CAR` antes de fatiar `9`, `5` ou `3` canais.

---

## 2. Diagnóstico Estrutural da Amostra de Referência (`S1`)

```text
====================================================================
S1: ESTRUTURA DETALHADA DO TENSOR data.EEG E METADADOS
====================================================================
shape bruto ......... (64, 750, 4, 40)  = (canais, amostras, blocos, alvos)
canais .............. 64  (frontais EOG: ['FP1', 'FPZ', 'FP2', 'AF3', 'AF4'])
amostras/epoch ...... 750  -> 3.00 s a 250 Hz (0.5 s pré + 2.0 s estímulo + 0.5 s pós)
blocos x alvos ...... 4 blocos x 40 alvos = 160 trials
frequências-alvo .... 8.0 a 15.8 Hz (ordem nativa: 8.6 ... 8.4 Hz)
faixa amplitude ..... [-566.19, 454.83] µV | NaN=0 | Inf=0
9 canais occipitais . ['PZ', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'O1', 'OZ', 'O2'] (índices [47, 53, 54, 55, 56, 57, 60, 61, 62])
5 / 3 occipitais .... 5ch=['POZ', 'PO3', 'PO4', 'OZ', 'O1'] | 3ch=['O1', 'OZ', 'O2']
idade / gênero ...... 26.5 anos / female
suppl_info oficial .. Narrow SNR=4.67 dB | Wide SNR=-12.48 dB | BCI Quotient=108.4
```

---

## 3. Perfil Demográfico e Fisiológico dos Voluntários Locais (`n = 10`)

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

---

## 4. Figura de Auditoria Inicial (`S1` — `BCI Quotient` e `OZ` vs. `FPZ`) e Como Interpretá-la

![Visão Geral dos Voluntários e Traçado Bruto em OZ vs FPZ](figs/S1_1a_visao_geral_sujeitos.png)

* **Por que usamos este gráfico:** Para diagnosticar já na entrada a qualidade individual de cada sujeito e evidenciar visualmente a contaminação ocular/frontal presente no dado bruto.
* **Como interpretá-lo:**
  * **Painel esquerdo (`BCI Quotient` oficial do `.mat`, Eq. 7 do artigo):** Reescalona a `Wide-band SNR` para $\mathcal{N}(100, 15)$. Sujeitos acima da linha tracejada (`100`, como `S1`, `S3`, `S9`) têm forte sincronização cortical; sujeitos na faixa `80–88` (`S4, S5, S6, S7`) sofrem forte interferência de fundo e são os que mais precisam de limpeza espacial e sub-bandas.
  * **Painel direito (`OZ` occipital vs. `FPZ` frontal ao longo dos `3,0 s`):** A faixa verde marca os `2,0 s` de estímulo luminoso (`0,0` a `2,0 s`), enquanto `[-0,5, 0,0] s` e `[2,0, 2,5] s` são janelas sem estímulo. Note como `FPZ` (laranja, testa) exibe deflexões lentas de grande amplitude (piscadas/movimento ocular para focar a tecla) que vazam por condução de volume até `OZ` (azul, córtex visual), justificando o pré-processamento espacial da Etapa 2.
