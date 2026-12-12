# OPT098 — Decodificação SSVEP-BCI

Este repositório contém os experimentos e o pipeline computacional do trabalho **“Estudo Comparativo de Metodologias e Recursos em SSVEP-BCI: Da Modelagem Espectral à Aprendizagem em Variedades”**, desenvolvido para a disciplina **OPT098 – Tópicos Especiais em Sistemas de Computação**.

## Autores

- **Thiago Ramos Velozo** — RA 2135760 — [GitHub](https://github.com/ThiagoRamosVelozo)
- **Victor Angelo Souza Santos** — RA 2021064 — [GitHub](https://github.com/Victor476)

## Objetivo

Avaliar métodos clássicos e neurais de reconhecimento de alvos em interfaces cérebro-computador baseadas em SSVEP (*Steady-State Visually Evoked Potentials*), usando o dataset BETA.

A implementação inclui:

- limpeza de EEG com regressão ocular e referência média comum (CAR);
- extração de características espectrais e temporais;
- classificação SVM com validação leave-one-block-out;
- FBCCA como baseline clássico;
- DB-AFDNet em validação cross-subject por **Leave-One-Subject-Out (LOSO)**;
- comparação entre 9, 5 e 3 canais occipitais e janelas de 0,3, 0,5, 0,8 e 1,0 s.

## Dataset BETA

O [BETA](https://figshare.com/articles/dataset/12264401) contém registros de 70 sujeitos, 64 canais, 40 alvos visuais cintilantes entre 8,0 e 15,8 Hz, quatro blocos por sujeito e taxa de amostragem de 250 Hz.

Cada sujeito é armazenado em um arquivo MATLAB `S<n>.mat` em `data/raw/`. O tensor bruto típico possui as dimensões:

```text
64 canais × 750 amostras × 4 blocos × 40 alvos
```

Informações adicionais estão em [docs/guia_dimensoes_dados.md](docs/guia_dimensoes_dados.md) e [docs/relatorio_bases_dados.md](docs/relatorio_bases_dados.md).

## Estrutura do repositório

```text
.
├── pipeline.py                         # Pipeline completo e CLI principal
├── requirements.txt                    # Dependências Python
├── info.csv                            # Metadados básicos do projeto
├── data/
│   ├── raw/                            # Arquivos S*.mat e Description.pdf
│   └── processed/                      # Epochs, características e tabelas geradas
├── docs/                               # Especificações, relatórios e artigos
├── figs/                               # Gráficos gerados pelo pipeline
└── scripts/
    ├── download_beta.py                # Download do BETA
    ├── verify_beta_data.py             # Validação dos arquivos .mat
    ├── verify_env.py                   # Verificação do ambiente Python
    ├── generate_dataset_report.py      # Geração do relatório de bases de dados
    └── generate_dimensions_report.py   # Geração do guia de dimensões
```

Os PDFs científicos e a revisão bibliográfica estão em [docs/](docs/).

## Requisitos

- Python 3.10 ou superior recomendado;
- pip;
- ambiente virtual (`venv`, Conda ou equivalente).

Dependências principais:

- PyTorch;
- NumPy, SciPy e pandas;
- MNE;
- scikit-learn;
- Matplotlib e seaborn;
- PyYAML e tqdm.

## Instalação

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/verify_env.py
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\verify_env.py
```

Para verificar rapidamente a instalação:

```bash
python -c "import torch, scipy, mne, sklearn; print('OK')"
```

## Preparação dos dados

Baixe dez sujeitos do BETA:

```bash
python scripts/download_beta.py --num-subjects 10
```

Para escolher um intervalo diferente:

```bash
python scripts/download_beta.py --start-subject 1 --num-subjects 15
```

Os arquivos serão gravados em `data/raw/`. Em seguida, valide a integridade dos registros disponíveis:

```bash
python scripts/verify_beta_data.py
```

O diretório alternativo pode ser informado ao pipeline com `--raw-dir` ou pela variável `BETA_DIR`.

## Execução do pipeline

O ponto de entrada principal é [pipeline.py](pipeline.py):

```text
python pipeline.py [--subjects ...] [--stages ...] [--raw-dir CAMINHO] [--show]
                 [--no-eog] [--no-car]
```

### Etapas disponíveis

| Etapa | Função | Principais resultados |
|---|---|---|
| 1 | Carrega arquivos BETA e cria epochs MNE com 64 canais | `sNN-epo.fif` |
| 2 | Aplica limpeza ocular, CAR, supressão de surtos e filtros | `sNN_clean-epo.fif`, `sNN_filtered-epo.fif` |
| 3 | Gera visualizações médias no domínio do tempo e frequência | Arquivos em `figs/` |
| 4 | Extrai características espectrais e temporais | `sNN_features.npz` |
| 5 | Executa análise ECDF/AUC e seleção de características | `sNN_selection.csv` |
| 6 | Avalia classificadores SVM por leave-one-block-out | `sNN_classification.csv` |
| 7 | Executa FBCCA sem treino | `sNN_fbcca.csv` |
| 8 | Executa DB-AFDNet com validação LOSO cross-subject | `neural_loso.csv` |

## Exemplos de uso

Processar o sujeito 1 com o conjunto padrão:

```bash
python pipeline.py --subjects 1
```

Executar carga, limpeza e análise exploratória:

```bash
python pipeline.py --subjects 1 2 3 --stages 1 2 3 4 5 6
```

Executar FBCCA para um conjunto de sujeitos:

```bash
python pipeline.py --subjects 1 2 3 --stages 1 2 7
```

Executar FBCCA e DB-AFDNet em pelo menos três sujeitos:

```bash
python pipeline.py --subjects 1 2 3 --stages 1 2 7 8
```

Executar apenas a etapa neural em dados já preparados:

```bash
python pipeline.py --subjects 1 2 3 4 5 --stages 8
```

Desativar componentes da limpeza para comparações experimentais:

```bash
python pipeline.py --subjects 1 --stages 1 2 --no-eog --no-car
```

Usar outro diretório de entrada e manter os gráficos abertos:

```bash
python pipeline.py --subjects 1 --raw-dir /caminho/para/BETA --show
```

Os arquivos gerados com `--no-eog` ou `--no-car` recebem um sufixo identificador e não substituem os resultados da configuração padrão.

## Configurações experimentais

No `pipeline.py`, os parâmetros principais incluem:

- 250 Hz de amostragem;
- latência visual inicial de 128 ms;
- 9 canais padrão: `Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2`;
- combinações neuronais de 9, 5 e 3 canais;
- janelas de análise de 0,3, 0,5, 0,8 e 1,0 s;
- banco de filtros Chebyshev de 8–64, 16–64 e 24–64 Hz;
- cinco harmônicos nas referências do CCA;
- validação LOSO para a rede neural.

A etapa neural é computacionalmente mais pesada que o pipeline clássico. O uso de GPU com CUDA pode acelerar o PyTorch, mas não é obrigatório para os resultados básicos.

## Resultados

Os artefatos processados são escritos em `data/processed/` e os gráficos em `figs/`.

Os principais arquivos são:

- `s<NN>_clean-epo.fif` — epochs limpos;
- `s<NN>_filtered-epo.fif` — epochs filtrados;
- `s<NN>_features.npz` — características extraídas;
- `s<NN>_selection.csv` — resultados de seleção de características;
- `s<NN>_classification.csv` — resultados SVM;
- `s<NN>_fbcca.csv` — resultados FBCCA por sujeito;
- `neural_loso.csv` — acurácia e ITR da DB-AFDNet;
- `classification_all_subjects.csv` — consolidação SVM quando vários sujeitos são processados.

Os nomes de sujeito usam dois dígitos, por exemplo `s01`, `s02` e `s10`.

## Documentação

- [Especificações do projeto](docs/expecificações.md)
- [Guia de dimensões dos dados](docs/guia_dimensoes_dados.md)
- [Relatório das bases de dados](docs/relatorio_bases_dados.md)

Os scripts `generate_dataset_report.py` e `generate_dimensions_report.py` podem regenerar os relatórios correspondentes:

```bash
python scripts/generate_dataset_report.py
python scripts/generate_dimensions_report.py
```

## Licença e uso acadêmico

Os dados são fornecidos pelo dataset público BETA e devem ser utilizados conforme os termos da publicação original. Os artigos de referência e a revisão bibliográfica utilizados no projeto estão incluídos em [docs/](docs/). O código deste repositório é destinado a fins acadêmicos e reprodutibilidade experimental.
