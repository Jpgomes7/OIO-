"""Portão de qualidade: métricas, limiares e calibração com capturas rotuladas."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import mascara_reflexo, nitidez
from .padronizacao import mascara_fov, reduzir

# Pontos de partida; calibrar nas bases públicas (calibrar_limiares). Não usar fotos de pessoas tiradas com o OIO
# (sem aprovação do comitê de ética).
LIMIARES_PADRAO: dict[str, tuple[str, float]] = {
    "fracao_fov": (">=", 0.25),
    "nitidez": (">=", 0.5),
    "ruido": ("<=", 1.5),
    "subexposicao": ("<=", 0.25),
    "superexposicao": ("<=", 0.05),
    "iluminacao_desigual": ("<=", 0.45),
    "fracao_reflexo": ("<=", 0.04),
    "brilho_medio": (">=", 35.0),
    "queda_borda": ("<=", 0.40),
    "blocagem": ("<=", 1.0),
}

# Limites fixados pelo teste de estresse (16/12, scripts/teste_estresse.py e notebook 01), e não pela calibração nas
# bases públicas: nesses níveis o diagnóstico já piora, mesmo que imagens públicas ruins passem do limite.
#   ruido 1,5        ~ ruído σ = 6 a 768 px (nível 2): sensibilidade de RD 0,90 → 0,80; Dice do disco 0,83 → 0,77
#   queda_borda 0,40 ~ iluminação desigual de 45% (nível 3): sensibilidade de RD → 0,81
#   blocagem 1,0     ~ JPEG com qualidade ≤ 75 (níveis 2–4): especificidade de RD e DMRI despenca
LIMITES_POR_DANO: dict[str, tuple[str, float]] = {
    "ruido": ("<=", 1.5),
    "queda_borda": ("<=", 0.40),
    "blocagem": ("<=", 1.0),
}

MENSAGENS = {
    "fracao_fov": "retina pequena ou fora do quadro: centralize o olho",
    "nitidez": "imagem fora de foco: ajuste o foco",
    "ruido": "imagem granulada: aumente a iluminação",
    "subexposicao": "imagem escura: aumente a iluminação",
    "superexposicao": "imagem estourada: reduza a iluminação",
    "iluminacao_desigual": "iluminação desigual: realinhe o aparelho",
    "fracao_reflexo": "reflexo sobre a retina: incline levemente o aparelho",
    "brilho_medio": "imagem escura: verifique a dilatação e o LED",
    "queda_borda": "bordas escuras: centralize o aparelho na pupila",
    "blocagem": "imagem comprimida demais: capture sem compressão (PNG/RAW) ou com JPEG de qualidade ≥ 90",
}


@dataclass
class ResultadoQualidade:
    adequada: bool
    metricas: dict[str, float]
    reprovadas: list[str]

    @property
    def motivos(self) -> list[str]:
        return [MENSAGENS[k] for k in self.reprovadas]


def ruido_immerkaer(cinza: np.ndarray) -> float:
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = cinza.shape
    conv = cv2.filter2D(cinza.astype(np.float32), -1, k)
    return float(np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))


def blocagem_jpeg(cinza: np.ndarray, mascara: np.ndarray | None = None, lado_max: int = 1024) -> float:
    """Artefato de blocos do JPEG: quanto o salto de brilho nas fronteiras da grade 8×8 supera o salto no resto da
    imagem (0 = sem blocos). Precisa da imagem na resolução em que foi comprimida: medir ANTES de qualquer recorte
    ou redimensionamento, que desalinha a grade. Usa um recorte central (alinhado à grade) de até `lado_max` px."""
    h, w = cinza.shape
    lh, lw = min(h, lado_max), min(w, lado_max)
    y0, x0 = (h - lh) // 2 // 8 * 8, (w - lw) // 2 // 8 * 8
    g = cinza[y0:y0 + lh, x0:x0 + lw].astype(np.float32)
    m = np.ones_like(g, bool) if mascara is None else cv2.erode(mascara[y0:y0 + lh, x0:x0 + lw].astype(np.uint8),
                                                                  np.ones((15, 15), np.uint8)) > 0
    razoes = []
    for d, mm, eixo in ((np.abs(np.diff(g, axis=1)), m[:, 1:] & m[:, :-1], 1), (np.abs(np.diff(g, axis=0)), m[1:] & m[:-1], 0)):
        borda = (np.arange(d.shape[eixo]) % 8 == 7)
        borda = borda[None] if eixo == 1 else borda[:, None]
        nb, no = mm & borda, mm & ~borda
        if nb.sum() < 50 or no.sum() < 50:
            return 0.0
        razoes.append(d[nb].mean() / (d[no].mean() + 1e-6))
    return float(np.mean(razoes) - 1)


def queda_de_borda(L: np.ndarray, dentro: np.ndarray) -> float:
    """Queda de brilho do centro para a borda do campo: 1 − mediana(L no anel 0,70–0,92 R) / mediana(L em r < 0,35 R)."""
    ys, xs = np.where(dentro)
    cy, cx, R = ys.mean(), xs.mean(), np.sqrt(dentro.sum() / np.pi)
    yy, xx = np.mgrid[:L.shape[0], :L.shape[1]]
    r = np.hypot(yy - cy, xx - cx) / R
    centro, anel = L[dentro & (r < 0.35)], L[dentro & (r > 0.70) & (r < 0.92)]
    if len(centro) < 20 or len(anel) < 20:
        return 0.0
    return float(1 - np.median(anel) / (np.median(centro) + 1e-6))


def metricas_qualidade(rgb: np.ndarray, fov: np.ndarray | None = None, reflexo: np.ndarray | None = None) -> dict:
    peq = reduzir(rgb, 512)
    tam = peq.shape[1::-1]
    m = mascara_fov(peq) if fov is None else cv2.resize(fov.astype(np.uint8), tam, interpolation=cv2.INTER_NEAREST)
    dentro = m > 0
    if dentro.sum() < 100:
        return {"fracao_fov": float(dentro.mean()), "nitidez": 0.0, "ruido": 99.0, "subexposicao": 1.0,
                "superexposicao": 0.0, "iluminacao_desigual": 1.0, "fracao_reflexo": 0.0, "brilho_medio": 0.0,
                "queda_borda": 1.0, "blocagem": 0.0}
    L = cv2.cvtColor(peq, cv2.COLOR_RGB2LAB)[..., 0]
    m_cheia = None if fov is None else fov.astype(np.uint8)
    if m_cheia is None or m_cheia.shape != rgb.shape[:2]:
        m_cheia = cv2.resize(m.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    fundo = cv2.GaussianBlur(L.astype(np.float32), (0, 0), peq.shape[0] / 16)
    r = mascara_reflexo(peq, m) if reflexo is None else cv2.resize(reflexo.astype(np.uint8), tam, interpolation=cv2.INTER_NEAREST)
    return {
        "fracao_fov": float(dentro.mean()),
        "nitidez": nitidez(peq, m),
        "ruido": ruido_immerkaer(cv2.cvtColor(peq, cv2.COLOR_RGB2GRAY)),
        "subexposicao": float((L[dentro] < 20).mean()),
        "superexposicao": float((L[dentro] > 245).mean()),
        "iluminacao_desigual": float(fundo[dentro].std() / (fundo[dentro].mean() + 1e-6)),
        "fracao_reflexo": float(r[dentro].mean()),
        "brilho_medio": float(L[dentro].mean()),
        "queda_borda": queda_de_borda(L.astype(np.float32), dentro),
        "blocagem": blocagem_jpeg(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), m_cheia),
    }


def avaliar_qualidade(rgb: np.ndarray, limiares: dict = LIMIARES_PADRAO, fov: np.ndarray | None = None,
                      reflexo: np.ndarray | None = None) -> ResultadoQualidade:
    return aplicar_limiares(metricas_qualidade(rgb, fov, reflexo), limiares)


def aplicar_limiares(metricas: dict, limiares: dict = LIMIARES_PADRAO) -> ResultadoQualidade:
    reprovadas = []
    for k, (op, t) in limiares.items():
        v = metricas.get(k)
        if v is not None and not (v >= t if op == ">=" else v <= t):
            reprovadas.append(k)
    return ResultadoQualidade(not reprovadas, metricas, reprovadas)


def calibrar_limiares(metricas: list[dict], boas: np.ndarray, cobertura: float = 0.95,
                      fixos: dict | None = LIMITES_POR_DANO) -> dict:
    """Limiar de cada métrica que mantém `cobertura` das capturas boas aprovadas. Para as métricas de `fixos`
    (limites do teste de estresse) vale o mais rigoroso entre o calibrado e o fixo."""
    boas = np.asarray(boas, bool)
    q = (1 - cobertura) * 100
    out = {}
    for k, (op, _) in LIMIARES_PADRAO.items():
        v = np.array([m[k] for m in metricas], float)[boas]
        out[k] = (op, float(np.percentile(v, q if op == ">=" else 100 - q)))
        if fixos and k in fixos:
            t = fixos[k][1]
            out[k] = (op, max(out[k][1], t) if op == ">=" else min(out[k][1], t))
    return out
