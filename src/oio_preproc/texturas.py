"""Descritores de textura e cor em NumPy (GLCM, LBP uniforme), sem scikit-image."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .dmri import NOMES_ANEIS

DESLOCAMENTOS = ((0, 1), (1, 1), (1, 0), (1, -1))
NOMES_GLCM = ("contraste", "homogeneidade", "energia", "correlacao", "entropia")
NOMES_COR = ("L_media", "L_desvio", "b_media", "razao_G_R", "L_p95_menos_mediana")
NOMES_DESCRITORES_DMRI = [f"{a}_{n}" for a in NOMES_ANEIS for n in
                          [f"glcm_{g}" for g in NOMES_GLCM] + [f"lbp_{i}" for i in range(10)] + list(NOMES_COR)]


def glcm(cinza: np.ndarray, mascara: np.ndarray, niveis: int = 16, deslocamentos=DESLOCAMENTOS) -> np.ndarray:
    """Média sobre os ângulos de contraste, homogeneidade, energia, correlação e entropia."""
    q = (cinza.astype(np.int32) * niveis) // 256
    h, w = q.shape
    I, J = np.meshgrid(np.arange(niveis), np.arange(niveis), indexing="ij")
    feats = []
    for dy, dx in deslocamentos:
        y0, y1, x0, x1 = max(0, -dy), h - max(0, dy), max(0, -dx), w - max(0, dx)
        a, b = q[y0:y1, x0:x1], q[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        mk = (mascara[y0:y1, x0:x1] > 0) & (mascara[y0 + dy:y1 + dy, x0 + dx:x1 + dx] > 0)
        if mk.sum() < 10:
            feats.append([0.0] * 5)
            continue
        P = np.bincount(a[mk] * niveis + b[mk], minlength=niveis * niveis).reshape(niveis, niveis).astype(np.float64)
        P = P + P.T
        P /= P.sum()
        mi, mj = (I * P).sum(), (J * P).sum()
        si, sj = math.sqrt(((I - mi) ** 2 * P).sum()) + 1e-12, math.sqrt(((J - mj) ** 2 * P).sum()) + 1e-12
        nz = P[P > 0]
        feats.append([((I - J) ** 2 * P).sum(), (P / (1 + np.abs(I - J))).sum(), math.sqrt((P ** 2).sum()),
                      ((I - mi) * (J - mj) * P).sum() / (si * sj), -(nz * np.log2(nz)).sum()])
    return np.asarray(feats, np.float32).mean(axis=0)


def _tabela_uniforme() -> np.ndarray:
    t = np.full(256, 9, np.int32)
    for c in range(256):
        bits = [(c >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            t[c] = sum(bits)
    return t


_UNIFORME = _tabela_uniforme()


def lbp_uniforme(cinza: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Histograma normalizado do LBP uniforme (P=8, R=1): 10 bins."""
    g = cinza.astype(np.int16)
    c = g[1:-1, 1:-1]
    viz = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    codigo = np.zeros(c.shape, np.int32)
    for i, n in enumerate(viz):
        codigo |= (n >= c).astype(np.int32) << i
    mk = mascara[1:-1, 1:-1] > 0
    if not mk.any():
        return np.zeros(10, np.float32)
    hist = np.bincount(_UNIFORME[codigo][mk], minlength=10).astype(np.float32)
    return hist / hist.sum()


def estatisticas_cor(rgb: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    mk = mascara > 0
    if mk.sum() < 10:
        return np.zeros(5, np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, B = lab[..., 0][mk], lab[..., 2][mk]
    gr = (rgb[..., 1][mk].astype(np.float32) + 1) / (rgb[..., 0][mk].astype(np.float32) + 1)
    return np.array([L.mean(), L.std(), B.mean(), gr.mean(), np.percentile(L, 95) - np.median(L)], np.float32)


def descritores_dmri(roi: np.ndarray, aneis) -> np.ndarray:
    """60 descritores: 3 anéis × (5 GLCM + 10 LBP + 5 cor)."""
    L = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)[..., 0]
    return np.concatenate([np.concatenate([glcm(L, a), lbp_uniforme(L, a), estatisticas_cor(roi, a)])
                           for a in aneis]).astype(np.float32)
