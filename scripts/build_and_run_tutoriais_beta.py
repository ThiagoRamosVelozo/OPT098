"""Ponto de entrada auxiliar para regenerar os 5 relatórios (.md) e os 5 notebooks (.ipynb) via `a.py`.

Toda a lógica de pré-processamento, remoção/extração de ruído, gráficos detalhados,
relatórios em Markdown (`relatorios/01_*.md` a `05_*.md`) e notebooks executados
(`notebooks/tutoriais_beta/01_*.ipynb` a `05_*.ipynb`) está centralizada em `a.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from a import run_complete_pipeline_and_reports


def main() -> None:
    run_complete_pipeline_and_reports()


if __name__ == "__main__":
    main()
