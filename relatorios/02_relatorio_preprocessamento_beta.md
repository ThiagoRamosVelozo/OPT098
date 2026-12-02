# Relatório 02 — Pré-processamento, CAR e Banco de Filtros Chebyshev Anti-Ruído

> **Gerado centralizadamente por [`a.py`](../a.py) — Etapa 2.**

## 1. Por que evoluímos os filtros simples para o Banco Chebyshev Tipo I?
Conforme diagnosticado na apresentação e documentado nos artigos do **BETA** (*Liu et al., 2020*) e do **DB-AFDNet** (*Yang et al., 2026*):
1. **CAR (*Common Average Reference*) nos 64 canais:** Remove potenciais elétricos comuns de modo comum captados simultaneamente em todo o escalpo.
2. **Teto estrito em `64 Hz`:** Acima de `60–64 Hz`, a condução volumétrica craniana atenua o SSVEP e resta predominantemente **ruído muscular (EMG)** de pescoço e mandíbula.
3. **Banco de 3 Sub-bandas Chebyshev Tipo I (`40 dB` de rejeição):**
   * **Sub-banda 1 (`8–64 Hz`):** Fundamental + harmônicos;
   * **Sub-banda 2 (`16–64 Hz`):** Suprime completamente o **ritmo Alfa espontâneo (`8–13 Hz`)** e artefatos oculares lentos;
   * **Sub-banda 3 (`24–64 Hz`):** Isola harmônicos superiores ($2f, 3f, 4f$) livres de ruído de baixa frequência.
4. **Filtragem antes do recorte + Latência de `32` amostras (`128 ms`):** O filtro fase-zero atua no epoch completo (`3,0 s`) antes do recorte da janela útil, jogando os transientes de borda para fora do trecho analisado.

## 2. Auditoria de Artefatos Pico-a-Pico (`> 200 µV` nos 9 Canais Occipitais)

| Sujeito | Total Trials | Trials > 200 µV (Occipitais) | % com Artefato Forte |
| --- | --- | --- | --- |
| S1 | 160 | 0 | 0.00 |
| S2 | 160 | 0 | 0.00 |
| S3 | 160 | 0 | 0.00 |
| S4 | 160 | 0 | 0.00 |
| S5 | 160 | 0 | 0.00 |
| S6 | 160 | 0 | 0.00 |
| S7 | 160 | 0 | 0.00 |
| S8 | 160 | 0 | 0.00 |
| S9 | 160 | 0 | 0.00 |
| S10 | 160 | 2 | 1.25 |

## 3. Comparação ANTES × DEPOIS nos 9 Canais Occipitais (`S1`, Trial `0`)

### 3.1. Domínio do Tempo
![Antes x Depois no Tempo](figs/S1_2a_antes_depois_tempo.png)

### 3.2. Domínio da Frequência (PSD de Welch — Supressão de EOG `<8 Hz` e EMG `>64 Hz`)
![Antes x Depois no Espectro](figs/S1_2b_antes_depois_espectro.png)

### 3.3. Comprovação Espectral: Janelas sem Estímulo (Ruído) vs. Janela Estimulada (SSVEP)
![Ruído Basal vs Estímulo SSVEP](figs/S1_2c_janelas_ruido_vs_ssvep.png)
