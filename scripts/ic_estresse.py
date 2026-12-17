"""Intervalos de confiança (bootstrap pareado) para o teste de estresse de classificadores.

Usa as pontuações já salvas em outputs/estresse/<nome>_pontuacoes.npz: não roda nenhum modelo.
A cada reamostragem (imagens com reposição) o limiar é refixado na imagem limpa para sensibilidade 0,90,
como no teste original, e sensibilidade, especificidade e AUROC são recalculados em todas as condições.
Com dois modelos testados nas mesmas imagens, a mesma reamostragem vale para os dois e sai também a diferença.

Uso:
    python scripts/ic_estresse.py rd_novo rd          # modelo A, modelo B (opcional) → A − B
    python scripts/ic_estresse.py rd --reps 2000
Saída: outputs/estresse/ic_<A>[_vs_<B>].csv
"""
from __future__ import annotations

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from oio_preproc import dados

PASTA = dados.SAIDAS / "estresse"


def carregar(nome: str):
    z = np.load(PASTA / f"{nome}_pontuacoes.npz", allow_pickle=True)
    return z["y"].astype(int), z["S"].astype(float), [str(c) for c in z["condicoes"]], z["fontes"]


def _auroc(y, s):
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _limiar(y, s, alvo=0.90):
    """Maior limiar que ainda dá sensibilidade ≥ alvo nas imagens limpas."""
    pos = np.sort(s[(y == 1) & ~np.isnan(s)])[::-1]
    k = int(np.ceil(alvo * len(pos))) - 1
    return pos[max(k, 0)]


def metricas(y, S):
    lim = _limiar(y, S[:, 0])
    pred = S >= lim
    p, n = y == 1, y == 0
    sens = (pred & p[:, None]).sum(0) / p.sum()
    espec = (~pred & n[:, None]).sum(0) / n.sum()
    auc = np.array([_auroc(y, S[:, j]) for j in range(S.shape[1])])
    return np.stack([sens, espec, auc])           # 3 × condições


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()

    ya, Sa, conds, fontes = carregar(args.a)
    if args.b:
        yb, Sb, cb, _ = carregar(args.b)
        assert (ya == yb).all() and cb == conds, "os dois modelos precisam ter as mesmas imagens e condições"
    rng = np.random.default_rng(args.semente)
    # reamostragem estratificada por base, para manter a proporção IDRiD / Messidor-2
    grupos = [np.flatnonzero(fontes == f) for f in np.unique(fontes)]
    pa = metricas(ya, Sa)
    pb = metricas(ya, Sb) if args.b else None
    boot_a, boot_d = [], []
    for _ in range(args.reps):
        idx = np.concatenate([rng.choice(g, len(g)) for g in grupos])
        ma = metricas(ya[idx], Sa[idx])
        boot_a.append(ma)
        if args.b:
            boot_d.append(ma - metricas(ya[idx], Sb[idx]))
    boot_a = np.array(boot_a)
    nomes = ["sensibilidade", "especificidade", "auroc"]
    linhas = []
    for j, c in enumerate(conds):
        tipo, nivel = c.split(":")
        l = dict(tipo=tipo, nivel=int(nivel))
        for i, m in enumerate(nomes):
            lo, hi = np.nanpercentile(boot_a[:, i, j], [2.5, 97.5])
            l[f"{m}_{args.a}"] = round(pa[i, j], 3)
            l[f"{m}_{args.a}_ic"] = f"[{lo:.3f}, {hi:.3f}]"
            if args.b:
                d = np.array(boot_d)[:, i, j]
                dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
                l[f"{m}_{args.b}"] = round(pb[i, j], 3)
                l[f"{m}_dif"] = round(pa[i, j] - pb[i, j], 3)
                l[f"{m}_dif_ic"] = f"[{dlo:+.3f}, {dhi:+.3f}]"
                l[f"{m}_signif"] = bool(dlo > 0 or dhi < 0)
        linhas.append(l)
    tab = pd.DataFrame(linhas)
    saida = PASTA / (f"ic_{args.a}" + (f"_vs_{args.b}" if args.b else "") + ".csv")
    tab.to_csv(saida, index=False)
    pd.set_option("display.width", 250)
    cols = ["tipo", "nivel"] + [c for c in tab.columns if c.endswith(("_dif", "_dif_ic", "_signif"))] if args.b else tab.columns
    print(tab[cols].to_string())
    print(f"\n{args.reps} reamostragens → {saida}")


if __name__ == "__main__":
    main()
