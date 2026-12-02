#!/usr/bin/env python
"""Executa notebooks headless e grava as saídas nos próprios .ipynb.

    python scripts/executar_notebooks.py              # todos
    python scripts/executar_notebooks.py 00 01        # por prefixo
    python scripts/executar_notebooks.py --limpar     # remove saídas
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

PASTA = Path(__file__).resolve().parent.parent / "notebooks"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixos", nargs="*")
    ap.add_argument("--limpar", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()

    alvos = sorted(p for p in PASTA.glob("*.ipynb") if not a.prefixos or p.name.startswith(tuple(a.prefixos)))
    falhas = 0
    for p in alvos:
        nb = nbformat.read(p, as_version=4)
        if a.limpar:
            for c in nb.cells:
                if c.cell_type == "code":
                    c.outputs, c.execution_count = [], None
            nbformat.write(nb, p)
            print("limpo ", p.name)
            continue
        t0 = time.time()
        try:
            NotebookClient(nb, timeout=a.timeout, kernel_name="python3",
                           resources={"metadata": {"path": str(PASTA)}}).execute()
            print(f"ok     {p.name} ({time.time() - t0:.0f}s)")
        except CellExecutionError as e:
            falhas += 1
            print(f"ERRO   {p.name}\n{str(e)[-1500:]}")
        finally:
            nbformat.write(nb, p)
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
