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
├── a.py                     # Motor centralizado: MNE, car_clean, Chebyshev, 18 Features, ML/DL, 6 Relatórios (.md) e 6 Notebooks (.ipynb)
├── relatorios/              # 6 relatórios detalhados numerados (01 a 06) + 15 figuras em relatorios/figs/
├── data/
│   ├── raw/                 # Dados brutos do dataset BETA (S*.mat, Description.pdf, etc.)
│   └── processed/           # Tensores pré-processados e objetos MNE (.npy, .fif)
├── src/
│   ├── bneurd_beta.py       # Fachada de compatibilidade delegando ao motor centralizado a.py
│   ├── data/
│   │   └── denoising.py     # Módulo compartilhado: MNE Frontal EOG SSP, CAR seguro, Chebyshev 3 sub-bandas e features de ruído
│   ├── models/
│   │   └── db_afdnet.py     # Rede Dual-Branch DB-AFDNet / FB-DB-AFDNet (FFT Real+Imag, atenção DIAN e treino LOSO)
│   └── utils/               # Métricas (ITR, acurácia), gráficos e configurações
├── models/                  # Checkpoints e pesos treinados (.pt, .pth)
├── experiments/
│   ├── logs/                # Logs de treinamento e validação LOSO
│   └── results/             # Tabelas consolidadas (beta_out/summary_subjects.csv, trials_all.csv, etc.)
├── notebooks/
│   └── tutoriais_beta/      # 6 notebooks executados (01 a 06) conectados diretamente ao a.py
├── scripts/
│   ├── verify_env.py                   # Validação do ambiente Python e dependências
│   ├── download_beta.py                # Script de download automatizado do dataset BETA
│   ├── verify_beta_data.py             # Script de validação e integridade dos arquivos .mat
│   └── build_and_run_tutoriais_beta.py # CLI auxiliar que invoca run_complete_pipeline_and_reports() do a.py
├── requirements.txt         # Dependências do projeto (PyTorch, MNE, SciPy, etc.)
└── .gitignore               # Arquivos ignorados (dados pesados, .venv, modelos)
```

---

## 2. Configuração do Ambiente Virtual (Issue 01)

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

## 3. Download e Validação do Dataset BETA (Issue 02)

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

## 4. Pipeline Centralizado, Denoising e Geração dos 6 Relatórios e 6 Notebooks (`a.py`)

Todo o pipeline de pré-processamento MNE (`car_clean` anatômico + `MAD` em `log-SD` + Projeção Ocular Frontal `SSP` + **Banco de Filtros Chebyshev Tipo I em 3 sub-bandas `8–64`, `16–64`, `24–64 Hz` + latência visual de `128 ms`**), extração das **18 características** (5 de tempo + 4 de frequência de Phinyomark + 6 de ruído explícito/MEC + 3 SNRs por sub-banda), `ECDF` + ranking `ROC AUC`, `CCA`/`FBCCA`/`ITR`, seletores univariados/`RFE` + `SVM` (sem e com `StandardScaler`) e rede neural `FB-DB-AFDNet + DIAN` (`LOSO`) está centralizado em [`a.py`](./a.py).

Para executar o pipeline completo 100% offline e regenerar os **6 relatórios detalhados em Markdown** ([`relatorios/`](./relatorios/README.md)) e os **6 notebooks Jupyter executados** ([`notebooks/tutoriais_beta/`](./notebooks/tutoriais_beta/README.md)):

```powershell
.\.venv\Scripts\python.exe -u a.py
```
