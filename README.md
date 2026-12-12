# OPT098 - SSVEP-BCI Decodificação Inter-Sujeito

Este repositório contém o código, experimentos e pipelines do projeto para a disciplina **OPT098 - Tópicos Especiais em Sistemas de Computação**.

**Título do Trabalho:** *Estudo Comparativo de Metodologias e Recursos em SSVEP-BCI: Da Modelagem Espectral à Aprendizagem em Variedades*  
**Autores:**
- Thiago Ramos Velozo (RA: 2135760 | GitHub: [@ThiagoRamosVelozo](https://github.com/ThiagoRamosVelozo))
- Victor Angelo Souza Santos (RA: 2021064 | GitHub: [@Victor476](https://github.com/Victor476))

---

## 1. Estrutura do Repositório

```text
OPT098/
├── pipeline_beta.py                     # Pipeline executável: limpeza, FBCCA e DB-AFDNet cross-subject
├── articles/                # Artigos científicos e revisão bibliográfica em PDF
├── docs/                    # Documentação geral do projeto
│   ├── expecificações.md
│   ├── guia_dimensoes_dados.md
│   └── relatorio_bases_dados.md
├── relatorios/              # 6 relatórios detalhados numerados (01 a 06) + figuras em relatorios/figs/
├── data/
│   ├── raw/                 # Dados brutos do dataset BETA (S*.mat, Description.pdf, etc.)
│   └── processed/           # Tensores pré-processados e objetos MNE (.npy, .fif)
├── src/
│   ├── bneurd_beta.py       # Fachada de compatibilidade delegando ao motor centralizado pipeline_beta.py
│   ├── data/
│   │   └── denoising.py     # Regressão ocular de Gratton & Coles, CAR seguro, Chebyshev e features de ruído
│   ├── models/
│   │   └── db_afdnet.py     # Rede Dual-Branch DB-AFDNet / FB-DB-AFDNet (FFT Real+Imag, atenção DIAN e treino LOSO)
│   └── utils/               # Métricas (ITR, acurácia), gráficos e configurações
├── models/                  # Checkpoints e pesos treinados (.pt, .pth)
├── experiments/
│   ├── logs/                # Logs de treinamento e validação LOSO
│   └── results/             # Tabelas consolidadas (beta_out/summary_subjects.csv, trials_all.csv, etc.)
├── scripts/
│   ├── verify_env.py                   # Validação do ambiente Python e dependências
│   ├── download_beta.py     # Script de download automatizado do dataset BETA
│   ├── verify_beta_data.py  # Script de validação e integridade dos arquivos .mat
│   └── build_and_run_tutoriais_beta.py # Compatibilidade com o antigo comando de tutoriais
├── requirements.txt         # Dependências do projeto (PyTorch, MNE, SciPy, etc.)
└── .gitignore               # Arquivos ignorados (dados pesados, .venv, modelos)
```

---

## 2. Configuração do Ambiente Virtual

### Criar e Ativar o Ambiente Virtual
No Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Instalar Dependências
```powershell
pip install -r requirements.txt
```

### Testar a Instalação (Critério de Aceitação)
```powershell
python -c "import torch, scipy, mne; print('OK')"
```
Ou execute o script detalhado de verificação:
```powershell
python scripts/verify_env.py
```

---

## 3. Download e Validação do Dataset BETA

O dataset **BETA** (*Benchmark database toward SSVEP-BCI Application*) é composto por gravações de EEG de 64 canais, 40 alvos e 4 blocos amostrados a 250 Hz (Liu et al., 2020).

### Baixar Amostras (Sujeitos S1 a S10)
```powershell
python scripts/download_beta.py --num-subjects 10
```

### Validar Integridade e Estrutura dos Tensores
```powershell
python scripts/verify_beta_data.py
```
O script checa:
- Presença e carregamento dos arquivos `.mat` via `scipy.io`.
- Presença da variável `data` e dimensão do tensor de EEG `(64 canais, 750 amostras, 4 blocos, 40 alvos)`.
- Ausência de valores corrompidos (`NaN` ou `Inf`).

---

## 4. Pipeline de Análise

O [`pipeline_beta.py`](./pipeline_beta.py) é o ponto de entrada único; notebooks não são necessários. O fluxo principal é:

1. **Carga e limpeza:** lê cada `.mat`, aplica regressão ocular nos 64 canais, atenua surtos e usa CAR apenas na montagem completa. Só então seleciona os 9 canais occipitais. A auditoria fica em `data/processed/s<n>_denoising.json`.
2. **Pré-processamento opcional:** salva epochs filtrados em 8–64 Hz para visualização e análises exploratórias.
3. **FBCCA:** filtra epochs limpos com o banco Chebyshev compartilhado e avalia 9, 5 e 3 canais em janelas de 0,3, 0,5, 0,8 e 1,0 s. Salva `data/processed/s<n>_fbcca.csv`.
4. **DB-AFDNet:** usa os mesmos epochs limpos, sub-bandas e combinações de canais/janelas, com validação cross-subject LOSO. Salva `data/processed/neural_loso.csv`.

As etapas 3–6 da CLI continuam disponíveis para visualização, extração exploratória de características e SVM intra-sujeito. Os artigos e a revisão bibliográfica estão em [`articles/`](./articles/).

Os documentos de referência do projeto estão em [`docs/`](./docs/): [especificações](./docs/expecificações.md), [dimensões dos dados](./docs/guia_dimensoes_dados.md) e [relatório das bases](./docs/relatorio_bases_dados.md). Os relatórios existentes ficam em [`relatorios/`](./relatorios/), mas não são regenerados por este pipeline.

Os nomes `<n>` nos arquivos por sujeito correspondem ao número do participante. O LOSO requer pelo menos três sujeitos e usa sujeitos separados para ajuste, validação e teste.

Para preparar os dados e executar o baseline FBCCA em um sujeito:

```powershell
python pipeline_beta.py --subjects 1 --stages 1 2 7
```

Para rodar o FBCCA e a rede DB-AFDNet com validação LOSO, informe pelo menos três sujeitos:

```powershell
python pipeline_beta.py --subjects 1 2 3 --stages 1 7 8
```
