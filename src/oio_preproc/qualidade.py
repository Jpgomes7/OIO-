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
    "ruido": ("<=", 6.0),
    "subexposicao": ("<=", 0.25),
    "superexposicao": ("<=", 0.05),
    "iluminacao_desigual": ("<=", 0.45),
    "fracao_reflexo": ("<=", 0.04),
    "brilho_medio": (">=", 35.0),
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


def metricas_qualidade(rgb: np.ndarray, fov: np.ndarray | None = None, reflexo: np.ndarray | None = None) -> dict:
    peq = reduzir(rgb, 512)
    tam = peq.shape[1::-1]
    m = mascara_fov(peq) if fov is None else cv2.resize(fov.astype(np.uint8), tam, interpolation=cv2.INTER_NEAREST)
    dentro = m > 0
    if dentro.sum() < 100:
        return {"fracao_fov": float(dentro.mean()), "nitidez": 0.0, "ruido": 99.0, "subexposicao": 1.0,
                "superexposicao": 0.0, "iluminacao_desigual": 1.0, "fracao_reflexo": 0.0, "brilho_medio": 0.0}
    L = cv2.cvtColor(peq, cv2.COLOR_RGB2LAB)[..., 0]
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


def calibrar_limiares(metricas: list[dict], boas: np.ndarray, cobertura: float = 0.95) -> dict:
    """Limiar de cada métrica que mantém `cobertura` das capturas boas aprovadas."""
    boas = np.asarray(boas, bool)
    q = (1 - cobertura) * 100
    out = {}
    for k, (op, _) in LIMIARES_PADRAO.items():
        v = np.array([m[k] for m in metricas], float)[boas]
        out[k] = (op, float(np.percentile(v, q if op == ">=" else 100 - q)))
    return out
