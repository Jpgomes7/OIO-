"""Manifesto, leitura de imagens e tabelas por tarefa."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
MANIFESTO = DATA / "manifest.csv"
GRUPOS = DATA / "grupos.csv"
PROCESSADOS = DATA / "processed"
SAIDAS = RAIZ / "outputs"

FONTES_RD = ("APTOS", "IDRiD", "Messidor-2")
FONTES_GLAUCOMA = ("ORIGA", "PAPILA", "RFMiD", "ODIR")
FONTES_DMRI = ("ODIR", "RFMiD")


def carregar_manifesto() -> pd.DataFrame:
    if not MANIFESTO.exists():
        raise FileNotFoundError(f"{MANIFESTO} não existe. Rode `python scripts/download_data.py`.")
    df = pd.read_csv(MANIFESTO, keep_default_na=False, dtype={"grau_rd": str})
    df["grau_rd"] = pd.to_numeric(df["grau_rd"], errors="coerce")
    if GRUPOS.exists():
        g = pd.read_csv(GRUPOS, keep_default_na=False, dtype=str)[["id", "phash", "grupo"]]
        df = df.merge(g, on="id", how="left")
        df["grupo"] = df["grupo"].replace("", np.nan).fillna(df["paciente"])
    else:
        df["grupo"] = df["paciente"]
    return df


def calcular_grupos(df: pd.DataFrame | None = None, distancia: int = 6, n_jobs: int = -1) -> pd.DataFrame:
    """pHash de cada imagem + grupos que unem paciente e quase-duplicatas. Grava data/grupos.csv."""
    from joblib import Parallel, delayed

    from .curadoria import agrupar_quase_duplicatas, assinatura, grupos_de_divisao

    df = carregar_manifesto() if df is None else df
    sig = Parallel(n_jobs=n_jobs)(delayed(lambda a: assinatura(carregar_rgb(a)))(a) for a in df.arquivo)
    hashes = [h for h, _ in sig]
    dup = agrupar_quase_duplicatas(hashes, distancia, miniaturas=np.stack([m for _, m in sig]))
    out = pd.DataFrame({"id": df.id, "phash": [f"{h:016x}" for h in hashes],
                        "grupo": grupos_de_divisao(list(df.paciente), dup)})
    out.to_csv(GRUPOS, index=False)
    return out


def caminho(rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else RAIZ / p


def carregar_rgb(rel: str | Path) -> np.ndarray:
    """uint8 H×W×3 em RGB. Usa imdecode para aceitar caminhos com acentos no Windows."""
    bgr = cv2.imdecode(np.fromfile(str(caminho(rel)), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"não foi possível ler {rel}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def carregar_mascara(rel: str | Path) -> np.ndarray:
    m = cv2.imdecode(np.fromfile(str(caminho(rel)), np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"não foi possível ler {rel}")
    return (m > 127).astype(np.uint8)


def tabela_tarefa(tarefa: str, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Linhas do manifesto com a coluna binária `y` para a tarefa.

    rd_referivel  grau ICDR ≥ 2 (APTOS, IDRiD, Messidor-2)
    glaucoma      glaucoma × normal (suspeitos do PAPILA excluídos)
    dmri          DMRI × normal
    """
    df = carregar_manifesto() if df is None else df
    if tarefa == "rd_referivel":
        t = df[df.fonte.isin(FONTES_RD) & df.grau_rd.notna()].copy()
        t["y"] = (t.grau_rd >= 2).astype(int)
    elif tarefa == "glaucoma":
        t = df[df.fonte.isin(FONTES_GLAUCOMA) & df.condicao.isin(["glaucoma", "normal"])].copy()
        t["y"] = (t.condicao == "glaucoma").astype(int)
    elif tarefa == "dmri":
        t = df[df.fonte.isin(FONTES_DMRI) & df.condicao.isin(["dmri", "normal"])].copy()
        t["y"] = (t.condicao == "dmri").astype(int)
    else:
        raise ValueError(tarefa)
    return t.reset_index(drop=True)


def resumo(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = carregar_manifesto() if df is None else df
    return df.groupby(["fonte", "condicao"]).size().unstack(fill_value=0)
