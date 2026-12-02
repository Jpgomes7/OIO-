"""Campo de visão (FOV), recorte, padding quadrado, extensão de borda e unidades anatômicas."""
from __future__ import annotations

import math

import cv2
import numpy as np

try:
    from scipy import ndimage as _ndi
except ImportError:  # pragma: no cover
    _ndi = None

DD_MM = 1.8          # diâmetro médio do disco óptico (mm)
MM_POR_GRAU = 0.29   # mm de retina por grau de campo


def reduzir(img: np.ndarray, max_lado: int) -> np.ndarray:
    h, w = img.shape[:2]
    f = max_lado / max(h, w)
    return img if f >= 1 else cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)


def maior_componente(binaria: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binaria.astype(np.uint8), 8)
    if n <= 1:
        return binaria.astype(np.uint8)
    return (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def preencher_buracos(mascara: np.ndarray) -> np.ndarray:
    contornos, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mascara.shape, np.uint8)
    cv2.drawContours(out, contornos, -1, 1, thickness=cv2.FILLED)
    return out


def mascara_fov(rgb: np.ndarray, limiar: float | None = None) -> np.ndarray:
    """Máscara uint8 (0/1) do campo de visão, a partir do máximo entre canais."""
    h, w = rgb.shape[:2]
    f = 512 / max(h, w)
    peq = cv2.resize(rgb, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else rgb
    v = cv2.GaussianBlur(peq.max(axis=2), (5, 5), 0)
    if limiar is None:
        limiar = float(np.clip(0.2 * np.percentile(v, 90), 8, 40))
    m = (v > limiar).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    if m.sum() == 0:
        return np.zeros((h, w), np.uint8)
    m = preencher_buracos(maior_componente(m))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) if peq is not rgb else m


def recortar_para_mascara(rgb: np.ndarray, mascara: np.ndarray, margem: int = 2):
    ys, xs = np.where(mascara > 0)
    if len(ys) == 0:
        return rgb, mascara
    y0, y1 = max(0, ys.min() - margem), min(rgb.shape[0], ys.max() + 1 + margem)
    x0, x1 = max(0, xs.min() - margem), min(rgb.shape[1], xs.max() + 1 + margem)
    return rgb[y0:y1, x0:x1], mascara[y0:y1, x0:x1]


def padding_quadrado(rgb: np.ndarray, mascara: np.ndarray):
    h, w = rgb.shape[:2]
    s = max(h, w)
    t, e = (s - h) // 2, (s - w) // 2
    borda = dict(top=t, bottom=s - h - t, left=e, right=s - w - e, borderType=cv2.BORDER_CONSTANT, value=0)
    return cv2.copyMakeBorder(rgb, **borda), cv2.copyMakeBorder(mascara, **borda)


def estender_borda(rgb: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Preenche fora do FOV com o pixel interno mais próximo (transformada de distância).
    Evita o halo que CLAHE/Ben Graham criam na transição retina → fundo preto."""
    dentro = mascara > 0
    if dentro.all() or not dentro.any():
        return rgb
    if _ndi is not None:
        idx = _ndi.distance_transform_edt(~dentro, return_distances=False, return_indices=True)
        return rgb[idx[0], idx[1]]
    out, m = rgb.astype(np.float32), dentro.astype(np.float32)
    preenchido, conhecido = out.copy(), m.copy()
    lado = max(mascara.shape)
    for sigma in (lado / 128, lado / 32, lado / 8, lado / 2):
        num = cv2.GaussianBlur(out * m[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(m, (0, 0), sigma)[..., None]
        alvo = (conhecido < 0.5) & (den[..., 0] > 1e-3)
        preenchido[alvo] = (num / np.maximum(den, 1e-6))[alvo]
        conhecido[alvo] = 1
    return np.clip(preenchido, 0, 255).astype(np.uint8)


def padronizar(rgb: np.ndarray, tamanho: int = 512, mascara: np.ndarray | None = None, erosao: int = 3):
    """FOV → recorte → padding quadrado → redimensionamento. Retorna (rgb, mascara)."""
    if mascara is None:
        mascara = mascara_fov(rgb)
    c, m = padding_quadrado(*recortar_para_mascara(rgb, mascara))
    c = cv2.resize(c, (tamanho, tamanho), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (tamanho, tamanho), interpolation=cv2.INTER_NEAREST)
    if erosao > 0:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosao + 1,) * 2))
    return c * m[..., None], m


def transformar_ponto(x: float, y: float, mascara: np.ndarray, tamanho: int, margem: int = 2):
    """Leva uma coordenada da imagem original para o espaço de `padronizar`."""
    ys, xs = np.where(mascara > 0)
    H, W = mascara.shape
    y0, x0 = max(0, ys.min() - margem), max(0, xs.min() - margem)
    h, w = min(H, ys.max() + 1 + margem) - y0, min(W, xs.max() + 1 + margem) - x0
    s = max(h, w)
    return (x - x0 + (s - w) // 2) * tamanho / s, (y - y0 + (s - h) // 2) * tamanho / s


def geometria_fov(mascara: np.ndarray):
    """(cx, cy, raio) do FOV."""
    ys, xs = np.where(mascara > 0)
    if len(ys) == 0:
        h, w = mascara.shape
        return w / 2, h / 2, min(h, w) / 2
    return float(xs.mean()), float(ys.mean()), float(math.sqrt(len(ys) / math.pi))


def diametro_disco_px(mascara: np.ndarray, fov_graus: float = 45.0) -> float:
    """Diâmetro de disco esperado (px) para uma câmera de `fov_graus` de campo."""
    _, _, r = geometria_fov(mascara)
    return 2 * r * DD_MM / (fov_graus * MM_POR_GRAU)


def recorte_quadrado(img: np.ndarray, cx: float, cy: float, lado: float, saida: int) -> np.ndarray:
    """Recorte quadrado centrado em (cx, cy), preenchendo com zero fora da imagem."""
    s = saida / lado
    M = np.float32([[s, 0, -(cx - lado / 2) * s], [0, s, -(cy - lado / 2) * s]])
    interp = cv2.INTER_AREA if lado > saida else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, (saida, saida), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
