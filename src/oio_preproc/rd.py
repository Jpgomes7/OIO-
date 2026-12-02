"""Ramo de retinopatia diabética: retina inteira com realce de contraste."""
from __future__ import annotations

import cv2
import numpy as np

from .padronizacao import estender_borda, padronizar

METODOS = ("nenhum", "clahe_lab", "ben_graham", "clahe_verde", "clahe_lab_graham")


def clahe_lab(rgb: np.ndarray, clip: float = 2.0, grade: int = 8, alpha: float = 0.7) -> np.ndarray:
    """CLAHE só no L do CIELAB, misturado ao original por `alpha`; a*b* intactos."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    Le = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grade, grade)).apply(L)
    lab[..., 0] = cv2.addWeighted(Le, alpha, L, 1 - alpha, 0) if alpha < 1 else Le
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def ben_graham(rgb: np.ndarray, sigma: float | None = None, ganho: float = 4.0) -> np.ndarray:
    """ganho·(I − G_σ) + 128, com σ = lado/60."""
    sigma = rgb.shape[0] / 60 if sigma is None else sigma
    return cv2.addWeighted(rgb, ganho, cv2.GaussianBlur(rgb, (0, 0), sigma), -ganho, 128)


def clahe_verde(rgb: np.ndarray, clip: float = 2.0, grade: int = 8) -> np.ndarray:
    g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grade, grade)).apply(rgb[..., 1])
    return np.dstack([g, g, g])


def mapa_vascular(rgb: np.ndarray, kernel: int | None = None) -> np.ndarray:
    """Black top-hat no canal verde: alternativa leve ao Frangi."""
    k = kernel or max(7, (rgb.shape[0] // 40) | 1)
    return cv2.morphologyEx(rgb[..., 1], cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def realcar(rgb: np.ndarray, metodo: str) -> np.ndarray:
    if metodo == "nenhum":
        return rgb
    if metodo == "clahe_lab":
        return clahe_lab(rgb)
    if metodo == "ben_graham":
        return ben_graham(rgb)
    if metodo == "clahe_verde":
        return clahe_verde(rgb)
    if metodo == "clahe_lab_graham":
        return ben_graham(clahe_lab(rgb), ganho=2.0)
    raise ValueError(f"método desconhecido: {metodo}")


def preprocessar_rd(rgb: np.ndarray, tamanho: int = 224, metodo: str = "clahe_lab", trabalho: int = 512,
                    fov: np.ndarray | None = None) -> np.ndarray:
    """FOV → quadrado → extensão de borda → realce → remáscara → `tamanho`."""
    if metodo not in METODOS:
        raise ValueError(f"método desconhecido: {metodo}")
    sq, m = padronizar(rgb, trabalho, fov)
    out = realcar(estender_borda(sq, m), metodo) * m[..., None]
    return cv2.resize(out, (tamanho, tamanho), interpolation=cv2.INTER_AREA)
