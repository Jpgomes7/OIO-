"""Métricas de avaliação e de latência."""
from __future__ import annotations

import time

import numpy as np


def auc_ic(y, s, n_boot: int = 1000, seed: int = 0):
    """AUROC com IC95% por bootstrap. Retorna (auc, inferior, superior)."""
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return float(roc_auc_score(y, s)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def limiar_para_sensibilidade(y, s, sensibilidade: float = 0.90):
    """Maior limiar com sensibilidade ≥ alvo. Retorna (limiar, sensibilidade, especificidade)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, s)
    i = int(np.argmax(tpr >= sensibilidade))
    return float(thr[i]), float(tpr[i]), float(1 - fpr[i])


def limiar_multifonte(conjuntos: dict, sensibilidade: float = 0.90):
    """Ponto de corte que garante a sensibilidade-alvo em CADA fonte de calibração.

    `conjuntos` = {nome: (y, s)}. O limiar de uma fonte só sobe a sensibilidade das outras se for menor,
    então o escolhido é o menor dos limiares por fonte. Retorna (limiar, [{fonte, n, sensibilidade, especificidade}])."""
    limiar = min(limiar_para_sensibilidade(y, s, sensibilidade)[0] for y, s in conjuntos.values())
    tabela = []
    for nome, (y, s) in conjuntos.items():
        y, s = np.asarray(y), np.asarray(s)
        tabela.append({"fonte": nome, "n": len(y), "sensibilidade": float((s[y == 1] >= limiar).mean()),
                       "especificidade": float((s[y == 0] < limiar).mean())})
    return limiar, tabela


def medir_latencia(fn, *args, n: int = 20, aquecimento: int = 3, **kw) -> dict:
    for _ in range(aquecimento):
        fn(*args, **kw)
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(*args, **kw)
        t.append((time.perf_counter() - t0) * 1e3)
    t = np.asarray(t)
    return {"p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "media_ms": float(t.mean())}
