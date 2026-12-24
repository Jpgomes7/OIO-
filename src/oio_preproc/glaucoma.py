"""Ramo de glaucoma: localização do disco óptico, ROIs em diâmetros de disco e VCDR."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import mascara_reflexo
from .padronizacao import (diametro_disco_px, estender_borda, maior_componente, padronizar, preencher_buracos,
                           recorte_quadrado)
from .rd import clahe_lab, mapa_vascular

# Abaixo desta confiança o disco é dado como não encontrado e a captura deve ser refeita.
# PAPILA (n=488, fov_graus=30): sem trava 87,9% das localizações a < 1 DD; com ≥ 2,5 aceita 88,7% das
# fotos e 94,0% delas a < 1 DD. A nota depende de `fov_graus`. Calibrado só em bases públicas
# (o projeto não usa fotos de pessoas tiradas com o OIO: sem aprovação do comitê de ética).
CONFIANCA_MIN_DISCO = 2.5

# Lado da ROI de segmentação, em diâmetros de disco.
DD_SEGMENTACAO = 2.5

# Diâmetro do disco segmentado ÷ diâmetro esperado. Fora desta faixa o recorte não está sobre o disco.
# PAPILA, 98 fotos de teste: pega 8 dos 14 recortes com erro ≥ 0,5 DD e não recusa nenhum dos 84 certos.
# A faixa foi escolhida nessas mesmas fotos. Nas outras 390 (331 delas vistas no treino da U-Net): 35 de 62, 0 de 328.
RAZAO_DISCO_ACEITA = (0.6, 1.5)


@dataclass
class Disco:
    cx: float
    cy: float
    raio: float
    confianca: float

    @property
    def dd(self) -> float:
        return 2 * self.raio


def localizar_disco(rgb: np.ndarray, fov: np.ndarray, fov_graus: float = 45.0) -> Disco:
    """Região mais clara (L) ponderada pela densidade vascular, ignorando reflexos."""
    h, w = fov.shape
    dd = diametro_disco_px(fov, fov_graus)
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    interno = cv2.erode(fov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(dd * 0.3) | 1,) * 2)) > 0
    if not interno.any():
        interno = fov > 0

    def z(a):
        v = a[interno]
        return (a - v.mean()) / (v.std() + 1e-6)

    brilho = cv2.GaussianBlur(L, (0, 0), max(2.0, dd / 4))
    vasos = cv2.GaussianBlur(mapa_vascular(rgb).astype(np.float32), (0, 0), max(2.0, dd / 2))
    nota = z(brilho) + 0.5 * z(vasos)
    nota[~interno] = -1e9
    reflexo = mascara_reflexo(rgb, fov, dilatacao=max(3, int(dd / 3)))
    if 0 < reflexo.sum() < 0.5 * fov.sum():
        nota[reflexo > 0] = -1e9
    cy, cx = np.unravel_index(int(np.argmax(nota)), nota.shape)

    raio = dd / 2
    j = int(round(2 * dd))
    y0, y1, x0, x1 = max(0, cy - j), min(h, cy + j), max(0, cx - j), min(w, cx + j)
    R = cv2.GaussianBlur(rgb[y0:y1, x0:x1, 0], (0, 0), max(1.0, dd / 10))
    if R.size > 100:
        _, b = cv2.threshold(R, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, lab = cv2.connectedComponents(b.astype(np.uint8))
        k = lab[cy - y0, cx - x0]
        if k > 0:
            r = math.sqrt((lab == k).sum() / math.pi)
            if 0.3 * dd <= r <= 0.75 * dd:
                raio = r
    return Disco(float(cx), float(cy), float(raio), float(nota[cy, cx]))


def preprocessar_glaucoma(rgb: np.ndarray, fov_graus: float = 45.0, trabalho: int = 768, dd_segmentacao: float = DD_SEGMENTACAO,
                          dd_classificacao: float = 4.0, tamanho_segmentacao: int = 256, tamanho: int = 224,
                          clip: float = 1.5, fov: np.ndarray | None = None,
                          confianca_min: float | None = CONFIANCA_MIN_DISCO) -> dict:
    """`disco_confiavel` é False quando a confiança do localizador fica abaixo de `confianca_min` (`None` desliga
    a trava). As ROIs são devolvidas mesmo assim, para análise; no aparelho, quem chama deve pedir recaptura."""
    sq, m = padronizar(rgb, trabalho, fov)
    disco = localizar_disco(sq, m, fov_graus)
    realce = clahe_lab(estender_borda(sq, m), clip=clip)
    return {
        "disco": disco,
        "disco_confiavel": confianca_min is None or disco.confianca >= confianca_min,
        "roi_segmentacao": recorte_quadrado(realce, disco.cx, disco.cy, dd_segmentacao * disco.dd, tamanho_segmentacao),
        "roi_classificacao": recorte_quadrado(realce, disco.cx, disco.cy, dd_classificacao * disco.dd, tamanho),
        "inteira": cv2.resize(realce * m[..., None], (tamanho, tamanho), interpolation=cv2.INTER_AREA),
        "padronizada": sq,
        "fov": m,
    }


def razao_diametro_disco(mascara_disco: np.ndarray, dd_roi: float = DD_SEGMENTACAO) -> float:
    """Diâmetro do disco segmentado ÷ esperado. `mascara_disco`: ROI quadrada de `dd_roi` diâmetros de disco."""
    m = np.asarray(mascara_disco) > 0
    return float(2 * math.sqrt(m.sum() / math.pi) / (m.shape[0] / dd_roi))


def recorte_confere(mascara_disco: np.ndarray, dd_roi: float = DD_SEGMENTACAO,
                    faixa: tuple[float, float] = RAZAO_DISCO_ACEITA) -> bool:
    """False quando a segmentação não achou um disco de tamanho plausível (ou não achou nenhum) no recorte."""
    return faixa[0] <= razao_diametro_disco(mascara_disco, dd_roi) <= faixa[1]


def altura_vertical(mascara: np.ndarray) -> int:
    linhas = np.where(np.asarray(mascara).any(axis=1))[0]
    return int(linhas.max() - linhas.min() + 1) if len(linhas) else 0


def vcdr_de_mascaras(disco: np.ndarray, escavacao: np.ndarray) -> float:
    d = altura_vertical(disco > 0)
    return float(altura_vertical(escavacao > 0) / d) if d else float("nan")


def centro_de_mascara(mascara: np.ndarray):
    ys, xs = np.where(mascara > 0)
    if len(ys) == 0:
        return float("nan"), float("nan"), float("nan")
    return float(xs.mean()), float(ys.mean()), float(math.sqrt(len(ys) / math.pi))


def vcdr_analitico(roi: np.ndarray) -> dict:
    """Linha de base: disco por Otsu no L, escavação por Otsu no G dentro do disco."""
    G = cv2.GaussianBlur(roi[..., 1], (0, 0), 2)
    L = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)[..., 0], (0, 0), 2)
    _, disco = cv2.threshold(L, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if not 0.04 <= disco.mean() <= 0.30:
        disco = (L >= np.percentile(L, 88)).astype(np.uint8)
    disco = cv2.morphologyEx(disco.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    disco = preencher_buracos(maior_componente(disco))
    if disco.sum() < 20:
        return {"vcdr": float("nan"), "disco": disco, "escavacao": np.zeros_like(disco)}
    t, _ = cv2.threshold(G[disco > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    esc = ((G > t) & (disco > 0)).astype(np.uint8)
    esc = preencher_buracos(maior_componente(cv2.morphologyEx(esc, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))))
    return {"vcdr": vcdr_de_mascaras(disco, esc), "disco": disco, "escavacao": esc}
