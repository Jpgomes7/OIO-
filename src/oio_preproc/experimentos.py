"""Ablação de pré-processamento: backbone congelado + regressão logística, avaliação entre bases."""
from __future__ import annotations

import hashlib
import zlib
from typing import Callable

import numpy as np
import pandas as pd

from . import dados
from .aumento import simular_captura

# Muda quando a simulação OIO muda, para não reaproveitar embeddings em cache da simulação antiga.
VERSAO_SIMULACAO = "cru2"   # cru2 (16/12): faixas ajustadas ao portão de qualidade
from .avaliacao import auc_ic, limiar_para_sensibilidade

Variante = Callable[[np.ndarray], "np.ndarray | tuple"]


def _seguro(fn, rel, simular, seed):
    try:
        rgb = dados.carregar_rgb(rel)
        if simular:  # a câmera degrada antes; o pré-processamento roda sobre a captura degradada
            rgb = simular_captura(rgb, np.random.default_rng(zlib.crc32(rel.encode()) + seed))
        out = fn(rgb)
        img, extra = out if isinstance(out, tuple) else (out, None)
        return img, extra
    except Exception:  # noqa: BLE001
        return None


def representar(arquivos: list[str], variante: Variante, nome: str, extrator=None, simular: bool = False,
                seed: int = 0, n_jobs: int = -1, lote: int = 256):
    """Pré-processa em paralelo (CPU) e extrai embeddings (GPU), com cache em data/processed/embeddings.
    Retorna (X, ok). Se a variante devolver (imagem, descritores), concatena; (None, descritores) usa só descritores."""
    from joblib import Parallel, delayed
    chave = hashlib.md5("|".join(arquivos).encode()).hexdigest()[:12]
    tag = f"{nome}_{getattr(extrator, 'arquitetura', 'sem')}_{getattr(extrator, 'tamanho', 0)}_sim{VERSAO_SIMULACAO if simular else 0}_{chave}"
    cache = dados.PROCESSADOS / "embeddings" / f"{tag}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["ok"]
    blocos, oks = [], []
    for i in range(0, len(arquivos), lote):
        res = Parallel(n_jobs=n_jobs)(delayed(_seguro)(variante, a, simular, seed) for a in arquivos[i:i + lote])
        ok = np.array([r is not None for r in res])
        validos = [r for r in res if r is not None]
        partes = []
        if validos and validos[0][0] is not None:
            partes.append(extrator(np.stack([r[0] for r in validos])))
        if validos and validos[0][1] is not None:
            partes.append(np.stack([r[1] for r in validos]))
        dim = sum(p.shape[1] for p in partes) if partes else 1
        X = np.zeros((len(res), dim), np.float32)
        if partes:
            X[ok] = np.hstack(partes)
        blocos.append(X)
        oks.append(ok)
    X, ok = np.vstack(blocos), np.concatenate(oks)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, ok=ok)
    return X, ok


def classificador():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))


def dividir(df: pd.DataFrame, coluna_grupo: str = "grupo", teste: float = 0.2, seed: int = 42):
    from sklearn.model_selection import GroupShuffleSplit
    return next(GroupShuffleSplit(1, test_size=teste, random_state=seed).split(df, df.y, df[coluna_grupo]))


def ablacao(df: pd.DataFrame, variantes: dict[str, Variante], fontes_treino, fontes_externas, extrator=None,
            simular_externo: bool = True, coluna_grupo: str = "grupo", seed: int = 42) -> pd.DataFrame:
    """Para cada variante: treina em `fontes_treino` (divisão por grupo) e avalia no teste interno,
    em cada fonte externa e, opcionalmente, nas externas com simulação OIO."""
    tr = df[df.fonte.isin(fontes_treino)].reset_index(drop=True)
    itr, ite = dividir(tr, coluna_grupo, seed=seed)
    linhas = []
    for nome, fn in variantes.items():
        X, ok = representar(list(tr.arquivo), fn, f"{nome}_treino", extrator)
        a, b = itr[ok[itr]], ite[ok[ite]]
        clf = classificador().fit(X[a], tr.y.values[a])
        avaliacoes = [("interno", tr.iloc[b], X[b])]
        for fonte in fontes_externas:
            ext = df[df.fonte == fonte].reset_index(drop=True)
            if ext.y.nunique() < 2:
                continue
            for sim in ((False, True) if simular_externo else (False,)):
                Xe, oke = representar(list(ext.arquivo), fn, f"{nome}_{fonte}", extrator, simular=sim)
                avaliacoes.append((fonte + (" + OIO" if sim else ""), ext[oke], Xe[oke]))
        for teste, sub, Xs in avaliacoes:
            s = clf.predict_proba(Xs)[:, 1]
            auc, lo, hi = auc_ic(sub.y.values, s)
            _, se, es = limiar_para_sensibilidade(sub.y.values, s, 0.90)
            linhas.append(dict(variante=nome, teste=teste, n=len(sub), auroc=round(auc, 3),
                               ic95=f"[{lo:.3f}, {hi:.3f}]", especificidade_sens90=round(es, 3)))
    return pd.DataFrame(linhas)
