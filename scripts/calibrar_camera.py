#!/usr/bin/env python
"""Calibra um aparelho OIO e grava `modelos/camera_oio.npz`.

    python scripts/calibrar_camera.py --tabuleiro fotos/xadrez/ --branco fotos/branco.png --escuro fotos/escuro.png

--tabuleiro  10-20 fotos de um tabuleiro 9×6 (cantos internos) através da óptica completa
--branco     foto de alvo branco difuso, mesma exposição e LED das capturas
--escuro     foto com LED apagado e tampa (opcional)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from oio_preproc.camera import CameraOIO, calibrar_tabuleiro  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def ler(p) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tabuleiro", type=Path)
    ap.add_argument("--padrao", type=int, nargs=2, default=(9, 6))
    ap.add_argument("--branco", type=Path)
    ap.add_argument("--escuro", type=Path)
    ap.add_argument("--fov-graus", type=float, default=30.0)
    ap.add_argument("--sem-inversao", action="store_true")
    ap.add_argument("--saida", type=Path, default=RAIZ / "modelos" / "camera_oio.npz")
    a = ap.parse_args()

    cam = CameraOIO(inverter=not a.sem_inversao, fov_graus=a.fov_graus)
    if a.tabuleiro:
        fotos = [ler(p) for p in sorted(a.tabuleiro.iterdir()) if p.suffix.lower() in EXT]
        cam.K, cam.dist, rms = calibrar_tabuleiro(fotos, tuple(a.padrao))
        print(f"distorção: {len(fotos)} fotos, erro de reprojeção {rms:.3f} px, coeficientes {cam.dist.ravel().round(4)}")
    if a.branco:
        cam.branco = ler(a.branco)
        cam.escuro = ler(a.escuro) if a.escuro else None
        print("campo plano: ok")
    a.saida.parent.mkdir(parents=True, exist_ok=True)
    cam.salvar(a.saida)
    print("salvo em", a.saida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
