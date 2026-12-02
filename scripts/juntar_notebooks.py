#!/usr/bin/env python
"""Junta os notebooks numerados (00–05) em `notebooks/OIO_Completo.ipynb`.

A célula de preparação do ambiente aparece uma única vez, no topo; os títulos de cada
notebook viram seções. As saídas são removidas.

    python scripts/juntar_notebooks.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PASTA = Path(__file__).resolve().parent.parent / "notebooks"
SAIDA = PASTA / "OIO_Completo.ipynb"
MARCA_PREPARO = "ZIP_DRIVE ="


def _texto(c) -> str:
    return "".join(c["source"])


def _rebaixar_titulos(src: str) -> str:
    return re.sub(r"^(#{1,5}) ", lambda m: "#" + m.group(1) + " ", src, flags=re.M)


def main() -> int:
    partes = sorted(p for p in PASTA.glob("[0-9][0-9]_*.ipynb"))
    if not partes:
        print("nenhum notebook numerado encontrado")
        return 1
    indice = "\n".join(f"{i + 1}. {p.stem.replace('_', ' ', 1).replace('_', ' ')}" for i, p in enumerate(partes))
    cells = [{"cell_type": "markdown", "metadata": {}, "id": "capa",
              "source": ["# OIO · Pré-processamento de retinografias (notebook completo)\n",
                         "Partes 00–05 em sequência. Rode tudo com *Ambiente de execução → Executar tudo* (GPU T4).\n\n",
                         indice]}]
    preparo_incluido = False
    for p in partes:
        nb = json.loads(p.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            c = dict(c, metadata={}, id=f"{p.stem[:2]}-{len(cells):03d}")
            if c["cell_type"] == "code":
                if MARCA_PREPARO in _texto(c):
                    if preparo_incluido:
                        continue
                    preparo_incluido = True
                c.update(outputs=[], execution_count=None)
            else:
                c["source"] = _rebaixar_titulos(_texto(c)).splitlines(keepends=True)
            cells.append(c)
    doc = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
           "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}}
    SAIDA.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(partes)} notebooks · {len(cells)} células -> {SAIDA.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
