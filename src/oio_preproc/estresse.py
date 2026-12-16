"""Teste de estresse: quanto cada modelo perde quando a captura piora, defeito por defeito e nível por nível.

Cada imagem de teste passa por todas as condições de `condicoes()` (sem defeito + 8 defeitos × 4 níveis de
`aumento.SEVERIDADES`). A câmera degrada a imagem crua padronizada; o pré-processamento roda depois, como no
aparelho. O ponto de corte é fixado nas imagens limpas e mantido em todas as condições, como no aparelho."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .aumento import NIVEIS, SEVERIDADES, TIPOS_DEGRADACAO
from .avaliacao import limiar_para_sensibilidade

LIMPA = ("nenhum", 0)
GEOMETRICOS = ("campo", "distorcao")   # mudam a posição das estruturas: máscaras de gabarito também são degradadas


def condicoes() -> list[tuple[str, int]]:
    return [LIMPA] + [(t, n) for t in TIPOS_DEGRADACAO for n in NIVEIS[1:]]


def fov_efetivo(fov_graus: float, tipo: str, nivel: int) -> float:
    """Campo de visão da captura: com campo reduzido, a mesma retina ocupa a imagem toda (o aparelho conhece a
    própria óptica, então o ângulo é informado ao pré-processamento)."""
    return fov_graus * SEVERIDADES["campo"][nivel - 1] if tipo == "campo" and nivel else fov_graus


def resumir_classificacao(y, pontuacoes: dict, sensibilidade: float = 0.90) -> pd.DataFrame:
    """`pontuacoes` = {(tipo, nível): escores (NaN = imagem que o pré-processamento não conseguiu tratar)}.
    O limiar sai das imagens limpas, para a sensibilidade-alvo, e vale para todas as condições."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    s0 = np.asarray(pontuacoes[LIMPA], float)
    ok0 = ~np.isnan(s0)
    limiar, _, _ = limiar_para_sensibilidade(y[ok0], s0[ok0], sensibilidade)
    linhas = []
    for (tipo, nivel), s in pontuacoes.items():
        s = np.asarray(s, float)
        ok = ~np.isnan(s)
        yy, pred = y[ok], s[ok] >= limiar
        vp, fn = int((pred & (yy == 1)).sum()), int((~pred & (yy == 1)).sum())
        fp, vn = int((pred & (yy == 0)).sum()), int((~pred & (yy == 0)).sum())
        linhas.append(dict(tipo=tipo, nivel=nivel, n=int(ok.sum()), falhas=int((~ok).sum()),
                           auroc=round(roc_auc_score(yy, s[ok]), 3) if len(set(yy)) == 2 else np.nan,
                           sensibilidade=round(vp / max(1, vp + fn), 3), especificidade=round(vn / max(1, vn + fp), 3),
                           f1=round(2 * vp / max(1, 2 * vp + fp + fn), 3), limiar=round(float(limiar), 4)))
    return pd.DataFrame(linhas)


def por_nivel(tab: pd.DataFrame, metrica: str) -> pd.DataFrame:
    """Tabela tipo × nível (0–4) de uma métrica; o nível 0 repete o valor da imagem limpa em todas as linhas."""
    base = tab[(tab.tipo == LIMPA[0])][metrica].iloc[0]
    p = tab[tab.tipo != LIMPA[0]].pivot_table(index="tipo", columns="nivel", values=metrica)
    p.insert(0, 0, base)
    return p.loc[[t for t in TIPOS_DEGRADACAO if t in p.index]]


def ponto_de_quebra(tab: pd.DataFrame, metrica: str = "sensibilidade", minimo: float = 0.90,
                    maior_melhor: bool = True) -> pd.Series:
    """Primeiro nível de cada defeito em que a métrica sai do aceitável (`None` = aguenta os 4 níveis)."""
    p = por_nivel(tab, metrica)
    ruim = p < minimo if maior_melhor else p > minimo
    return pd.Series({t: next((int(n) for n in p.columns if n > 0 and ruim.loc[t, n]), None) for t in p.index},
                     name=f"nivel_quebra_{metrica}", dtype=object)
