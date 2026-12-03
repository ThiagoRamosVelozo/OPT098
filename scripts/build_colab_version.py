# -*- coding: utf-8 -*-
"""Gera a versão Google Colab (arquivo único) do pipeline BETA.

Junta `a.py` + `src/data/denoising.py` + `src/models/db_afdnet.py` num único script
`colab/a_colab.py` (que baixa os dados do Figshare sozinho) e cria o notebook
`colab/BETA_colab.ipynb` pronto para abrir no Colab e dar "Executar tudo".

Sempre que `a.py` ou os módulos de `src/` mudarem, rode de novo:
    .\\.venv\\Scripts\\python.exe scripts/build_colab_version.py
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "colab"

HEADER = r'''# -*- coding: utf-8 -*-
"""
OPT098 — Pipeline BETA SSVEP-BCI — VERSÃO GOOGLE COLAB (arquivo único)
=======================================================================
GERADO AUTOMATICAMENTE por `scripts/build_colab_version.py` a partir de
`a.py` + `src/data/denoising.py` + `src/models/db_afdnet.py`. Não edite à mão:
altere os arquivos originais e rode o gerador de novo.

O que este script faz sozinho no Colab:
  1. Instala o que falta (`mne`);
  2. Baixa S1..SN.mat do Figshare oficial do BETA (DOI 10.6084/m9.figshare.12264401);
  3. Roda as Etapas 01 a 06 (carregamento, pré-processamento, visualizações,
     extração de características, seleção e classificação SVM + FB-DB-AFDNet LOSO);
  4. Gera os 6 relatórios .md, as figuras e os 6 notebooks executados;
  5. Compacta tudo em `OPT098_resultados_colab.zip` e oferece o download.

Configuração por variáveis de ambiente (defina ANTES de rodar):
  BETA_N_SUBJECTS   quantos sujeitos baixar/usar (padrão 10; máx. 70)
  BETA_USE_DRIVE    "1" = salva dados e cache no Google Drive (sobrevive à sessão)
  BETA_SKIP_LOSO    "1" = pula a rede neural LOSO (bem mais rápido)
  BETA_RETRAIN_LOSO "1" = força retreinar a rede mesmo com cache salvo

Dica: em "Ambiente de execução > Alterar o tipo de ambiente de execução",
escolha GPU (T4) para acelerar o treino LOSO da FB-DB-AFDNet.
"""

from __future__ import annotations

# ============================================================================
# [COLAB 0] AMBIENTE, PASTAS, DEPENDÊNCIAS E DOWNLOAD DOS DADOS
# ============================================================================
import json as _json
import os as _os
import subprocess as _sp
import sys as _sys
import time as _time
import urllib.request as _ur
from pathlib import Path as _Path

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

N_SUBJECTS = max(1, min(70, int(_os.environ.get("BETA_N_SUBJECTS", "10"))))
USE_DRIVE = _os.environ.get("BETA_USE_DRIVE", "0") == "1"


def _colab_root() -> _Path:
    if _os.environ.get("BETA_ROOT"):
        return _Path(_os.environ["BETA_ROOT"])
    if USE_DRIVE and IN_COLAB:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            return _Path("/content/drive/MyDrive/OPT098_BETA")
        except Exception as exc:  # p.ex. rodando via `!python`, sem janela de autorização
            print(f"[AVISO] Não foi possível montar o Google Drive ({exc}). Usando /content.")
    if _Path("/content").exists():
        return _Path("/content/OPT098")
    return _Path.cwd() / "OPT098_colab"


_ROOT = _colab_root()
_ROOT.mkdir(parents=True, exist_ok=True)
_os.environ["BETA_ROOT"] = str(_ROOT)

# No Colab usamos todos os núcleos (a versão local fixa 1 thread por causa do Windows)
_NCPU = str(max(1, _os.cpu_count() or 1))
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_k, _NCPU)
_os.environ.setdefault("BETA_TORCH_THREADS", _NCPU)


def _pip_install_if_missing(mod: str, pkg: str) -> None:
    try:
        __import__(mod)
    except ImportError:
        print(f"[SETUP] Instalando {pkg} ...", flush=True)
        _sp.check_call([_sys.executable, "-m", "pip", "install", "-q", pkg])


for _mod, _pkg in (("mne", "mne"), ("h5py", "h5py"), ("sklearn", "scikit-learn"), ("torch", "torch")):
    _pip_install_if_missing(_mod, _pkg)

_FIGSHARE_API = "https://api.figshare.com/v2/articles/12264401"
_KNOWN_FILES = {
    "S1.mat": "https://ndownloader.figshare.com/files/22620932",
    "S2.mat": "https://ndownloader.figshare.com/files/22620938",
    "S3.mat": "https://ndownloader.figshare.com/files/22620944",
    "S4.mat": "https://ndownloader.figshare.com/files/22620947",
    "S5.mat": "https://ndownloader.figshare.com/files/22620950",
    "S6.mat": "https://ndownloader.figshare.com/files/22620956",
    "S7.mat": "https://ndownloader.figshare.com/files/22621247",
    "S8.mat": "https://ndownloader.figshare.com/files/22618196",
    "S9.mat": "https://ndownloader.figshare.com/files/22620971",
    "S10.mat": "https://ndownloader.figshare.com/files/22620983",
    "S11.mat": "https://ndownloader.figshare.com/files/22620986",
    "S12.mat": "https://ndownloader.figshare.com/files/22620989",
    "S13.mat": "https://ndownloader.figshare.com/files/22620992",
    "S14.mat": "https://ndownloader.figshare.com/files/22620995",
    "S15.mat": "https://ndownloader.figshare.com/files/22620998",
}
_UA = {"User-Agent": "OPT098-BETA-Colab/1.0"}


def _figshare_file_map() -> dict:
    try:
        with _ur.urlopen(_ur.Request(_FIGSHARE_API, headers=_UA), timeout=30) as r:
            data = _json.loads(r.read().decode("utf-8"))
        files = {f["name"]: (f["download_url"], int(f.get("size", 0))) for f in data.get("files", [])}
        if files:
            return files
    except Exception as exc:
        print(f"[AVISO] API do Figshare indisponível ({exc}); usando links conhecidos (até S15).")
    return {k: (v, 0) for k, v in _KNOWN_FILES.items()}


def _download(url: str, dest: _Path, size: int = 0, tries: int = 3) -> bool:
    if dest.exists() and ((size and dest.stat().st_size == size) or (not size and dest.stat().st_size > 30 * 2**20)):
        print(f"  [OK] {dest.name} já existe ({dest.stat().st_size / 2**20:.1f} MB)")
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, tries + 1):
        try:
            t0 = _time.time()
            with _ur.urlopen(_ur.Request(url, headers=_UA), timeout=120) as r, open(tmp, "wb") as fo:
                total = int(r.headers.get("Content-Length", size or 0))
                done, last = 0, -1
                while True:
                    chunk = r.read(4 * 2**20)
                    if not chunk:
                        break
                    fo.write(chunk)
                    done += len(chunk)
                    pct = int(100 * done / total) if total else -1
                    if pct >= 0 and pct // 25 != last:
                        last = pct // 25
                        print(f"  -> {dest.name}: {pct:3d}% ({done / 2**20:.0f}/{total / 2**20:.0f} MB)", flush=True)
            tmp.replace(dest)
            print(f"  [BAIXADO] {dest.name} em {_time.time() - t0:.0f}s", flush=True)
            return True
        except Exception as exc:
            print(f"  [ERRO] {dest.name} (tentativa {attempt}/{tries}): {exc}", flush=True)
            if tmp.exists():
                tmp.unlink()
            _time.sleep(3 * attempt)
    return False


def download_beta_subjects(n_subjects: int = N_SUBJECTS) -> None:
    raw_dir = _ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] Baixando S1..S{n_subjects}.mat do Figshare para {raw_dir}", flush=True)
    fmap = _figshare_file_map()
    ok = 0
    for i in range(1, n_subjects + 1):
        name = f"S{i}.mat"
        if name not in fmap:
            print(f"  [AVISO] Sem link para {name}")
            continue
        url, size = fmap[name]
        ok += _download(url, raw_dir / name, size)
    print(f"[DOWNLOAD] {ok}/{n_subjects} arquivos prontos.\n", flush=True)
    if ok < 3:
        print("[AVISO] Menos de 3 sujeitos: a validação LOSO da rede neural será pulada.")


if _os.environ.get("BETA_SKIP_DOWNLOAD", "0") != "1":
    download_beta_subjects(N_SUBJECTS)

# ============================================================================
# A PARTIR DAQUI: CÓDIGO ORIGINAL DE a.py (com src/ embutido no lugar dos imports)
# ============================================================================
'''

FOOTER = r'''

# ============================================================================
# [COLAB FINAL] EXECUÇÃO + PACOTE DE RESULTADOS PARA DOWNLOAD
# ============================================================================
# Os notebooks gerados fazem `import a as beta_pipe`: apontamos para este módulo.
sys.modules.setdefault("a", sys.modules[__name__])


def package_colab_outputs() -> Path:
    import shutil
    import tempfile
    zip_base = PROJECT_ROOT / "OPT098_resultados_colab"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "OPT098_resultados"
        for rel in ("relatorios", "notebooks/tutoriais_beta", "experiments/results/beta_out"):
            src_dir = PROJECT_ROOT / rel
            if src_dir.exists():
                shutil.copytree(src_dir, stage / rel, ignore=shutil.ignore_patterns(".cache"))
        zip_path = Path(shutil.make_archive(str(zip_base), "zip", stage))
    print(f"\n[RESULTADOS] Pacote salvo em: {zip_path} ({zip_path.stat().st_size / 2**20:.1f} MB)", flush=True)
    if IN_COLAB:
        try:
            from google.colab import files
            files.download(str(zip_path))
        except Exception:
            print("  (Baixe manualmente pelo painel 'Arquivos' à esquerda do Colab.)")
    return zip_path


if __name__ == "__main__":
    print(f"[COLAB] Pasta do projeto: {PROJECT_ROOT} | Sujeitos: {N_SUBJECTS} | "
          f"GPU: {'sim' if __import__('torch').cuda.is_available() else 'não'} | "
          f"LOSO: {'pulado' if os.environ.get('BETA_SKIP_LOSO', '0') == '1' else 'ativo'}", flush=True)
    _colab_results = run_complete_pipeline_and_reports()
    package_colab_outputs()
'''


def _strip_future(src: str) -> str:
    return re.sub(r"^from __future__ import annotations[ \t]*\r?\n", "", src, flags=re.M)


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"[ERRO] Esperava 1 ocorrência de {label!r} em a.py, achei {n}.")
    return src.replace(old, new)


def build() -> str:
    a_src = (ROOT / "a.py").read_text(encoding="utf-8")
    den_src = (ROOT / "src" / "data" / "denoising.py").read_text(encoding="utf-8")
    db_src = (ROOT / "src" / "models" / "db_afdnet.py").read_text(encoding="utf-8")

    # Conflitos de nomes de nível superior entre os 3 arquivos (abortaria a fusão silenciosamente)
    def top_names(s: str) -> set:
        out = set()
        for n in ast.parse(s).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                out.add(n.name)
            elif isinstance(n, ast.Assign):
                out |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        return out

    clash = (top_names(a_src) & top_names(den_src)) | (top_names(a_src) & top_names(db_src)) | (top_names(den_src) & top_names(db_src))
    if clash:
        raise SystemExit(f"[ERRO] Nomes duplicados entre a.py e src/: {sorted(clash)}")

    db_src = _strip_future(db_src).replace(
        "torch.set_num_threads(1)",
        'torch.set_num_threads(int(os.environ.get("BETA_TORCH_THREADS", "1")))',
    )
    inline = (
        "\n# ----- [EMBUTIDO] src/data/denoising.py -----\n" + _strip_future(den_src)
        + "\n# ----- [EMBUTIDO] src/models/db_afdnet.py -----\n" + db_src
        + "\n# ----- [FIM DOS MÓDULOS EMBUTIDOS] -----\n"
    )

    body = _strip_future(a_src)
    pat_den = re.compile(r"^from src\.data\.denoising import \([^)]*\)\r?\n", re.M)
    pat_db = re.compile(r"^from src\.models\.db_afdnet import \([^)]*\)\r?\n", re.M)
    if len(pat_den.findall(body)) != 1 or len(pat_db.findall(body)) != 1:
        raise SystemExit("[ERRO] Não achei os blocos de import de src/ em a.py.")
    body = pat_den.sub(lambda _m: inline, body, count=1)
    body = pat_db.sub("", body, count=1)

    body = _replace_once(
        body,
        "PROJECT_ROOT = Path(__file__).resolve().parent",
        'PROJECT_ROOT = Path(os.environ["BETA_ROOT"])  # [COLAB] definido no cabeçalho',
        "PROJECT_ROOT",
    )
    body = _replace_once(
        body,
        "    if len(available) >= 3:\n",
        '    if len(available) >= 3 and os.environ.get("BETA_SKIP_LOSO", "0") != "1":\n',
        "condição LOSO",
    )
    main_pat = re.compile(r'\nif __name__ == "__main__":\s*\n\s*run_complete_pipeline_and_reports\(\)\s*$')
    if not main_pat.search(body):
        raise SystemExit("[ERRO] Bloco __main__ de a.py não reconhecido.")
    body = main_pat.sub("\n", body)

    code = HEADER + body + FOOTER
    ast.parse(code)  # garante que o arquivo final é Python válido
    return code


def build_notebook(code: str) -> dict:
    def md(t: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}

    def cc(t: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": t.strip("\n").splitlines(keepends=True)}

    return {
        "cells": [
            md(
                "# OPT098 — Pipeline BETA SSVEP-BCI no Google Colab (Etapas 01 a 06)\n\n"
                "1. **(Recomendado)** `Ambiente de execução > Alterar o tipo de ambiente de execução > GPU T4` "
                "(acelera o treino LOSO da FB-DB-AFDNet).\n"
                "2. Ajuste a célula de configuração abaixo.\n"
                "3. `Ambiente de execução > Executar tudo`.\n\n"
                "O script baixa sozinho os `.mat` do Figshare oficial do BETA, roda carregamento, pré-processamento "
                "(`car_clean` + `SSP` frontal + Chebyshev), visualizações, extração das 18 características, seleção "
                "e classificação (SVM + FB-DB-AFDNet LOSO), gera os 6 relatórios/notebooks e baixa um `.zip` com tudo.\n\n"
                "> Tempo aproximado com 10 sujeitos: ~15–25 min sem LOSO; com LOSO, ~30–60 min em GPU (horas em CPU)."
            ),
            cc(
                "import os\n"
                "os.environ[\"BETA_N_SUBJECTS\"] = \"10\"   # quantos sujeitos baixar/usar (1 a 70)\n"
                "os.environ[\"BETA_USE_DRIVE\"] = \"0\"     # \"1\" = guarda dados e cache no Google Drive\n"
                "os.environ[\"BETA_SKIP_LOSO\"] = \"0\"     # \"1\" = pula a rede neural LOSO (bem mais rápido)\n"
                "os.environ[\"BETA_RETRAIN_LOSO\"] = \"0\"  # \"1\" = força retreinar mesmo com cache salvo"
            ),
            md("## Pipeline completo (código gerado de `a.py` + `src/`)"),
            cc(code),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    code = build()
    py_path = OUT_DIR / "a_colab.py"
    py_path.write_text(code, encoding="utf-8")
    nb_path = OUT_DIR / "BETA_colab.ipynb"
    nb_path.write_text(json.dumps(build_notebook(code), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[OK] {py_path} ({py_path.stat().st_size / 1024:.0f} KB)")
    print(f"[OK] {nb_path} ({nb_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
