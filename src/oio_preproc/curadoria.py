"""Deduplicação perceptual e grupos para divisão treino/validação/teste sem vazamento."""
from __future__ import annotations

import cv2
import numpy as np


def phash(rgb: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].ravel()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class UniaoBusca:
    def __init__(self):
        self.pai = {}

    def achar(self, x):
        self.pai.setdefault(x, x)
        while self.pai[x] != x:
            self.pai[x] = self.pai[self.pai[x]]
            x = self.pai[x]
        return x

    def unir(self, a, b):
        ra, rb = self.achar(a), self.achar(b)
        if ra != rb:
            self.pai[rb] = ra


def assinatura(rgb: np.ndarray, lado: int = 64) -> tuple[int, np.ndarray]:
    """pHash e miniatura passa-alta da retina padronizada (recorte do FOV + CLAHE no L).
    A miniatura guarda o padrão vascular, que distingue retinas; o brilho global não distingue."""
    from .padronizacao import padronizar
    sq, _ = padronizar(rgb, 256)
    L = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(sq, cv2.COLOR_RGB2LAB)[..., 0])
    detalhe = L.astype(np.float32) - cv2.GaussianBlur(L.astype(np.float32), (0, 0), 6)  # padrão vascular
    mini = cv2.resize(detalhe, (lado, lado), interpolation=cv2.INTER_AREA).ravel()
    mini = (mini - mini.mean()) / (mini.std() + 1e-6)
    return phash(np.dstack([L] * 3)), mini.astype(np.float16)


def agrupar_quase_duplicatas(hashes, distancia: int = 4, bandas: int = 5, miniaturas=None,
                             correlacao_min: float = 0.95) -> list[int]:
    """Índice do grupo de cada hash (Hamming ≤ `distancia`), via LSH por bandas + união-busca.
    Com 5 bandas e distância ≤ 4, pares próximos coincidem em ao menos uma banda. Com `miniaturas`,
    cada par candidato só é unido se a correlação das miniaturas for ≥ `correlacao_min`
    (evita o encadeamento de falsos positivos)."""
    ub = UniaoBusca()
    if miniaturas is not None:
        miniaturas = np.asarray(miniaturas, np.float32)
    largura = -(-64 // bandas)
    for b in range(bandas):
        baldes: dict[int, list[int]] = {}
        for i, h in enumerate(hashes):
            baldes.setdefault((h >> (b * largura)) & ((1 << largura) - 1), []).append(i)
        for idx in baldes.values():
            if 1 < len(idx) <= 2000:
                for a in range(len(idx)):
                    for c in range(a + 1, len(idx)):
                        i, j = idx[a], idx[c]
                        if hamming(hashes[i], hashes[j]) > distancia:
                            continue
                        if miniaturas is None or float(miniaturas[i] @ miniaturas[j]) / len(miniaturas[i]) >= correlacao_min:
                            ub.unir(i, j)
    return [ub.achar(i) for i in range(len(hashes))]


def grupos_de_divisao(pacientes, grupos_duplicata) -> list[str]:
    """Une paciente e grupo de duplicata: imagens ligadas por qualquer um ficam juntas."""
    ub = UniaoBusca()
    for p, g in zip(pacientes, grupos_duplicata):
        ub.unir(f"p:{p}", f"d:{g}")
    return [ub.achar(f"p:{p}") for p in pacientes]
