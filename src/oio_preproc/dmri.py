"""Ramo de DMRI: localização da fóvea, recorte macular, normalização de cor e grade ETDRS."""
from __future__ import annotations

import cv2
import numpy as np

from .glaucoma import Disco, localizar_disco
from .padronizacao import diametro_disco_px, estender_borda, geometria_fov, padronizar, recorte_quadrado

RAIOS_ETDRS_DD = (0.28, 0.83, 1.67)   # Ø 1, 3 e 6 mm com DD = 1,8 mm
NOMES_ANEIS = ("central", "interno", "externo")


def localizar_fovea(rgb: np.ndarray, fov: np.ndarray, disco: Disco | None = None, fov_graus: float = 45.0,
                    confianca_min: float = 2.5, desvio_max_dd: float | None = 0.8):
    """Fóvea a ~2,5 DD temporal e ~0,3 DD inferior ao disco, refinada pelo mínimo de L.

    Com âncora no disco, o refinamento só é aceito se cair a até `desvio_max_dd` do palpite anatômico; senão fica
    o palpite (âncora "disco_anatomica"). No ADAM, o mínimo de L caía em hemorragias, cicatrizes e vasos e levava
    16% das fóveas a mais de 1 DD do lugar; o palpite sozinho erra > 1 DD em ~2%. O limite de 0,8 DD foi escolhido no
    treino do ADAM (melhor faixa: 0,7–0,9) e conferido no teste + validação. Com >= 1 DD (o raio da janela) a regra não
    atua; `None` também a desliga.
    Retorna (x, y, dd_px, ancora)."""
    h, w = fov.shape
    dd = disco.dd if disco is not None else diametro_disco_px(fov, fov_graus)
    cxf, cyf, rf = geometria_fov(fov)
    L = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32), (0, 0), max(2.0, dd / 3))
    interno = cv2.erode(fov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(dd * 0.5) | 1,) * 2)) > 0
    if disco is not None and disco.confianca >= confianca_min:
        lado = 1.0 if cxf >= disco.cx else -1.0
        ex, ey, raio, ancora = disco.cx + lado * 2.5 * dd, disco.cy + 0.3 * dd, dd, "disco"
    else:
        ex, ey, raio, ancora = cxf, cyf, 0.5 * rf, "centro"
    yy, xx = np.mgrid[0:h, 0:w]
    janela = ((xx - ex) ** 2 + (yy - ey) ** 2 <= raio ** 2) & interno
    if janela.sum() < 10:
        return float(np.clip(ex, 0, w - 1)), float(np.clip(ey, 0, h - 1)), float(dd), ancora + "_estimada"
    fy, fx = np.unravel_index(int(np.argmin(np.where(janela, L, np.inf))), L.shape)
    if ancora == "disco" and desvio_max_dd is not None and np.hypot(fx - ex, fy - ey) > desvio_max_dd * dd:
        return float(np.clip(ex, 0, w - 1)), float(np.clip(ey, 0, h - 1)), float(dd), "disco_anatomica"
    return float(fx), float(fy), float(dd), ancora


def normalizar_cor_lab(rgb: np.ndarray, mascara: np.ndarray, media=(110.0, 150.0, 160.0),
                       desvio=(35.0, 8.0, 12.0)) -> np.ndarray:
    """Iguala média e desvio de L, a*, b* dentro da máscara a uma referência (preserva o amarelo das drusas)."""
    dentro = mascara > 0
    if dentro.sum() < 50:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    for c in range(3):
        v = lab[..., c][dentro]
        lab[..., c] = (lab[..., c] - v.mean()) / (v.std() + 1e-6) * desvio[c] + media[c]
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out * mascara[..., None]


def aneis_etdrs(tamanho: int, dd_px: float, centro=None, raios_dd=RAIOS_ETDRS_DD) -> list[np.ndarray]:
    cx, cy = centro if centro is not None else (tamanho / 2, tamanho / 2)
    yy, xx = np.mgrid[0:tamanho, 0:tamanho]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / dd_px
    aneis, anterior = [], 0.0
    for r in raios_dd:
        aneis.append(((d >= anterior) & (d < r)).astype(np.uint8))
        anterior = r
    return aneis


def preprocessar_dmri(rgb: np.ndarray, fov_graus: float = 45.0, trabalho: int = 768, dd_recorte: float = 3.5,
                      tamanho: int = 224, fov: np.ndarray | None = None) -> dict:
    sq, m = padronizar(rgb, trabalho, fov)
    disco = localizar_disco(sq, m, fov_graus)
    fx, fy, dd, ancora = localizar_fovea(sq, m, disco, fov_graus)
    norm = normalizar_cor_lab(estender_borda(sq, m), np.ones_like(m)) * m[..., None]
    lado = dd_recorte * dd
    roi = recorte_quadrado(norm, fx, fy, lado, tamanho)
    roi_fov = recorte_quadrado(m * 255, fx, fy, lado, tamanho) > 127
    aneis = [a & roi_fov.astype(np.uint8) for a in aneis_etdrs(tamanho, dd * tamanho / lado)]
    return {"roi": roi, "aneis": aneis, "fovea": (fx, fy), "dd_px": dd, "ancora": ancora, "disco": disco,
            "inteira": cv2.resize(norm, (tamanho, tamanho), interpolation=cv2.INTER_AREA)}
