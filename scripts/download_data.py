#!/usr/bin/env python
"""Baixa as retinografias públicas usadas no projeto e gera `data/manifest.csv`.

As imagens vêm de espelhos Parquet no Hugging Face Hub. Só são lidas as colunas e os
*row groups* necessários (HTTP Range). Cada imagem é reduzida para `--max-lado` pixels no
maior lado e gravada em JPEG; máscaras são gravadas em PNG binário com o mesmo tamanho.

    aptos      APTOS 2019 — RD, graus 0-4                      EslamHasan/APTOS2019DiabeticRetinopathy
    idrid      IDRiD Disease Grading — RD, graus 0-4           amin-nejad/idrid-disease-grading
    messidor2  Messidor-2 — RD, graus 0-4                      sngsfydy/Messidor2
    origa      ORIGA — glaucoma x normal                       ai4ophth/ORIGA_dataset
    papila     PAPILA — glaucoma, máscaras disco/escavação     ai4ophth/PAPILA-dataset
    odir       ODIR-5K — normal, glaucoma, DMRI (512 px)       bumbledeep/odir
    rfmid      RFMiD — normal, DMRI, escavação do disco        bumbledeep/rfmid

Uso:
    python scripts/download_data.py
    python scripts/download_data.py --only idrid papila --max-lado 768
    python scripts/download_data.py --limite 5          # amostra rápida por fonte
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"
MANIFESTO = RAIZ / "data" / "manifest.csv"

COLUNAS = ["id", "fonte", "condicao", "grau_rd", "rotulo_original", "arquivo", "largura", "altura",
           "olho", "paciente", "mascara_disco", "mascara_escavacao", "licenca", "referencia", "observacao"]


@dataclass
class Fonte:
    nome: str
    repo: str
    rotulos: list[str]
    imagem: str
    selecionar: Callable[[dict, str, int], dict | None]
    licenca: str
    referencia: str
    mascaras: dict[str, str] | None = None
    max_normais: int | None = None


def _olho(meta: str) -> str:
    meta = str(meta).upper()
    return "OD" if "OD" in meta else "OE" if "OS" in meta else ""


def _sel_aptos(r, split, i):
    grau = {"No DR": 0, "Mild": 1, "Moderate": 2, "Severe": 3, "Proliferative DR": 4}
    nomes = ["Mild", "Moderate", "No DR", "Proliferative DR", "Severe"]
    g = grau[nomes[r["label"]]]
    return dict(id=f"aptos_{i:05d}", condicao="rd" if g else "normal", grau_rd=g, rotulo_original=nomes[r["label"]])


def _sel_idrid(r, split, i):
    nomes = ["a_noDR", "b_mildDR", "c_moderateDR", "d_severeDR", "e_proDR"]
    g = int(r["label"])
    return dict(id=f"idrid_{split}_{i:03d}", condicao="rd" if g else "normal", grau_rd=g, rotulo_original=nomes[g])


def _sel_messidor(r, split, i):
    g = int(r["label"])
    return dict(id=f"messidor2_{i:04d}", condicao="rd" if g else "normal", grau_rd=g, rotulo_original=str(g))


def _sel_origa(r, split, i):
    rot = str(r["sparse_text"]).strip()
    return dict(id=f"origa_{Path(str(r['subject'])).stem}", condicao="glaucoma" if "glaucoma" in rot.lower() else "normal",
                rotulo_original=rot, olho=_olho(r["metadata"]))


def _sel_papila(r, split, i):
    rot = str(r["sparse text"]).strip().lower()
    cond = "glaucoma" if "present" in rot else "glaucoma_suspeito" if "suspect" in rot else "normal"
    return dict(id=f"papila_{i:03d}", condicao=cond, rotulo_original=rot, olho=_olho(r["metadata"]),
                observacao="máscaras do especialista 1")


def _sel_odir(r, split, i):
    mapa = {"normal": "normal", "glaucoma": "glaucoma", "age_related_macular_degeneration": "dmri"}
    cond = mapa.get(r["label"])
    if cond is None:
        return None
    return dict(id=f"odir_{i:05d}", condicao=cond, rotulo_original=r["label"], paciente=f"odir_p{r['patient_id']}",
                observacao="512x512 no espelho")


def _sel_rfmid(r, split, i):
    v = json.loads(r["label"])
    if sum(v) == 0:
        cond, rot = "normal", "normal"
    elif sum(v) == 1 and v[1]:
        cond, rot = "dmri", "ARMD"
    elif sum(v) == 1 and v[11]:
        cond, rot = "glaucoma", "ODC"
    else:
        return None
    obs = "ODC = escavação do disco: sugestivo de glaucoma, não diagnóstico" if rot == "ODC" else ""
    return dict(id=f"rfmid_{split}_{i:04d}", condicao=cond, rotulo_original=rot, observacao=obs)


FONTES = {f.nome: f for f in [
    Fonte("APTOS", "EslamHasan/APTOS2019DiabeticRetinopathy", ["label"], "image", _sel_aptos,
          "pesquisa (regras da competição Kaggle)", "APTOS 2019 Blindness Detection (Kaggle)"),
    Fonte("IDRiD", "amin-nejad/idrid-disease-grading", ["label"], "image", _sel_idrid,
          "CC BY 4.0", "Porwal et al., Data 3(3):25, 2018"),
    Fonte("Messidor-2", "sngsfydy/Messidor2", ["label"], "image", _sel_messidor,
          "pesquisa (termos ADCIS)", "Decencière et al., Image Anal. Stereol. 33(3):231, 2014"),
    Fonte("ORIGA", "ai4ophth/ORIGA_dataset", ["subject", "sparse_text", "metadata"], "fundus_images", _sel_origa,
          "pesquisa", "Zhang et al., ORIGA-light, IEEE EMBC 2010"),
    Fonte("PAPILA", "ai4ophth/PAPILA-dataset", ["sparse text", "metadata"], "retina", _sel_papila,
          "CC BY 4.0", "Kovalyk et al., Sci. Data 9:291, 2022",
          mascaras={"mascara_disco": "disc_exp1", "mascara_escavacao": "cup_exp1"}),
    Fonte("ODIR", "bumbledeep/odir", ["label", "patient_id"], "image", _sel_odir,
          "pesquisa", "ODIR-2019, Peking University", max_normais=400),
    Fonte("RFMiD", "bumbledeep/rfmid", ["label"], "image", _sel_rfmid,
          "CC BY 4.0", "Pachade et al., Data 6(2):14, 2021", max_normais=300),
]}
CHAVES = {"aptos": "APTOS", "idrid": "IDRiD", "messidor2": "Messidor-2", "origa": "ORIGA",
          "papila": "PAPILA", "odir": "ODIR", "rfmid": "RFMiD"}


def _hub():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    return pq, HfFileSystem()


def _tentar(fn, tentativas=5):
    for k in range(tentativas):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if k == tentativas - 1:
                raise
            print(f"   ! {type(e).__name__}: {e} — nova tentativa")
            time.sleep(3 * (k + 1))


def _split(arquivo: str) -> str:
    nome = Path(arquivo).name
    return "test" if nome.startswith("test") else "validation" if nome.startswith("validation") else "train"


def _reduzir(img, max_lado, interp=cv2.INTER_AREA):
    h, w = img.shape[:2]
    f = max_lado / max(h, w)
    return img if f >= 1 else cv2.resize(img, (round(w * f), round(h * f)), interpolation=interp)


def _gravar_imagem(dados: bytes, destino: Path, max_lado: int) -> tuple[int, int]:
    img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("imagem inválida")
    img = _reduzir(img, max_lado)
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(destino))
    return img.shape[1], img.shape[0]


def _area_do_grafico(m: np.ndarray) -> np.ndarray:
    """No espelho do PAPILA as máscaras são figuras do matplotlib (eixos + margem branca).
    A área da imagem são as linhas e colunas quase todas escuras. A caixa do maior componente escuro não serve:
    ela inclui os traços dos eixos e deixa uma faixa branca na borda, que era confundida com a escavação quando
    esta era pequena (92 das 488 imagens)."""
    escuro = m < 40
    linhas, colunas = escuro.sum(1), escuro.sum(0)
    ys, xs = np.where(linhas > 0.5 * linhas.max())[0], np.where(colunas > 0.5 * colunas.max())[0]
    if len(ys) * len(xs) < 0.3 * m.size:
        return m
    return m[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def _gravar_mascara(dados: bytes, destino: Path, tamanho: tuple[int, int]) -> None:
    m = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_GRAYSCALE)
    if (m[:5] > 200).mean() > 0.9:  # margem branca de figura
        m = _area_do_grafico(m)
    m = (cv2.resize(m.astype(np.float32) / 255, tamanho, interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 2:
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", m.astype(np.uint8) * 255)[1].tofile(str(destino))


def _rel(p: Path) -> str:
    return p.relative_to(RAIZ).as_posix()


def baixar(fonte: Fonte, max_lado: int, limite: int | None, workers: int) -> list[dict]:
    pq, fs = _hub()
    arquivos = sorted(fs.glob(f"datasets/{fonte.repo}/**/*.parquet"))
    pasta = RAW / fonte.nome.lower().replace("-", "")

    # 1) rótulos de todas as linhas (colunas pequenas) e seleção
    plano, cont, normais = [], {}, 0
    for arq in arquivos:
        split = _split(arq)
        with fs.open(arq, "rb") as f:
            pf = pq.ParquetFile(f)
            tab = _tentar(lambda: pf.read(columns=fonte.rotulos)).to_pylist()
            tam_rg = [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)]
        inicio_rg = np.cumsum([0] + tam_rg)
        for j, r in enumerate(tab):
            i = cont.get(split, 0)
            cont[split] = i + 1
            reg = fonte.selecionar(r, split, i)
            if reg is None:
                continue
            if reg["condicao"] == "normal" and fonte.max_normais is not None:
                if normais >= fonte.max_normais:
                    continue
                normais += 1
            g = int(np.searchsorted(inicio_rg, j, side="right") - 1)
            plano.append((arq, g, j - inicio_rg[g], reg))
    if limite:
        plano = plano[:limite]
    print(f"   {len(plano)} imagens selecionadas de {sum(cont.values())}")

    # 2) leitura dos row groups necessários
    grupos: dict[tuple[str, int], list] = {}
    for arq, g, k, reg in plano:
        grupos.setdefault((arq, g), []).append((k, reg))
    colunas = [fonte.imagem] + list((fonte.mascaras or {}).values())

    def processar(chave):
        arq, g = chave
        destinos = [(k, reg, pasta / reg["condicao"] / f"{reg['id']}.jpg") for k, reg in grupos[chave]]
        if all(d.exists() for _, _, d in destinos) and not fonte.mascaras:
            linhas = None
        else:
            def ler():
                _, fs2 = _hub()
                with fs2.open(arq, "rb") as f:
                    return pq.ParquetFile(f).read_row_group(g, columns=colunas).to_pylist()
            linhas = _tentar(ler)
        out = []
        for k, reg, destino in destinos:
            if linhas is None:
                img = cv2.imdecode(np.fromfile(str(destino), np.uint8), cv2.IMREAD_COLOR)
                w, h = img.shape[1], img.shape[0]
            else:
                w, h = _gravar_imagem(linhas[k][fonte.imagem]["bytes"], destino, max_lado)
            r = {c: "" for c in COLUNAS}
            r.update(fonte=fonte.nome, licenca=fonte.licenca, referencia=f"{fonte.referencia}; espelho hf.co/datasets/{fonte.repo}",
                     paciente=reg.get("paciente") or reg["id"], arquivo=_rel(destino), largura=w, altura=h)
            r.update({c: v for c, v in reg.items() if c != "paciente"})
            for campo, col in (fonte.mascaras or {}).items():
                alvo = pasta / campo.replace("mascara_", "") / f"{reg['id']}.png"
                if linhas is not None and linhas[k].get(col):
                    _gravar_mascara(linhas[k][col]["bytes"], alvo, (w, h))
                if alvo.exists():
                    r[campo] = _rel(alvo)
            out.append(r)
        return out

    regs, feitos = [], 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for res in ex.map(processar, list(grupos)):
            regs += res
            feitos += 1
            if feitos % 5 == 0 or feitos == len(grupos):
                print(f"   row groups {feitos}/{len(grupos)} · imagens {len(regs)}")
    return regs


def atualizar_manifesto(novos: list[dict], fontes: set[str]) -> pd.DataFrame:
    antigo = pd.read_csv(MANIFESTO, keep_default_na=False) if MANIFESTO.exists() else pd.DataFrame(columns=COLUNAS)
    antigo = antigo[~antigo["fonte"].isin(fontes)]
    df = pd.concat([antigo, pd.DataFrame(novos, columns=COLUNAS)], ignore_index=True)
    df = df.fillna("").sort_values(["fonte", "id"]).reset_index(drop=True)
    MANIFESTO.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFESTO, index=False, encoding="utf-8")
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(CHAVES))
    ap.add_argument("--max-lado", type=int, default=1024)
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    df = None
    for chave in a.only or list(CHAVES):
        fonte = FONTES[CHAVES[chave]]
        print(f"\n=== {fonte.nome} ({fonte.repo}) ===")
        pasta = RAW / fonte.nome.lower().replace("-", "")
        if a.force and pasta.exists():
            shutil.rmtree(pasta)
        t0 = time.time()
        regs = baixar(fonte, a.max_lado, a.limite, a.workers)
        df = atualizar_manifesto(regs, {fonte.nome})
        print(f"   {len(regs)} imagens em {time.time() - t0:.0f}s")

    if df is not None:
        print("\nManifesto:", _rel(MANIFESTO))
        print(df.groupby(["fonte", "condicao"]).size().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
