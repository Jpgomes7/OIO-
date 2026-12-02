#!/usr/bin/env python
"""Gera `oio-preproc.zip` (código + notebooks + dados) para enviar ao Google Drive e abrir no Colab.

    python scripts/empacotar_colab.py                 # inclui data/raw
    python scripts/empacotar_colab.py --sem-dados
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
INCLUIR = ["src", "notebooks", "scripts", "tests", "docs", "data", "modelos", "README.md", "pyproject.toml",
           "requirements.txt", ".gitignore", ".gitattributes"]
IGNORAR = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", "processed", ".venv"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sem-dados", action="store_true")
    ap.add_argument("--saida", type=Path, default=RAIZ.parent / "oio-preproc.zip")
    a = ap.parse_args()

    n = 0
    with zipfile.ZipFile(a.saida, "w", zipfile.ZIP_STORED) as z:  # JPEG já é comprimido
        for item in INCLUIR:
            p = RAIZ / item
            arquivos = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()) if p.exists() else []
            for f in arquivos:
                rel = f.relative_to(RAIZ)
                if set(rel.parts) & IGNORAR or (a.sem_dados and rel.parts[:2] == ("data", "raw")) or f.suffix == ".egg-info":
                    continue
                if any(part.endswith(".egg-info") for part in rel.parts):
                    continue
                z.write(f, Path("oio-preproc") / rel)
                n += 1
    print(f"{n} arquivos -> {a.saida} ({a.saida.stat().st_size / 2**20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
