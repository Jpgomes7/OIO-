"""Teste de estresse dos modelos (experimento 4): desempenho por defeito de captura e nível de severidade.

Uso:
    python scripts/teste_estresse.py                       # todos os modelos, todas as imagens de teste
    python scripts/teste_estresse.py --amostra 8 --epocas-unet 2 --modelos rd disco   # teste rápido

Modelos:
    rd        modelo de RD referível do Colab (02/12), em modelos/colab_2026-12-02; teste IDRiD + Messidor-2
    glaucoma  modelo de base (EfficientNet-B0 congelada + regressão logística, ROI 4 DD) treinado em ORIGA + PAPILA;
              teste ODIR + RFMiD
    dmri      modelo de base (mesma receita, recorte da mácula 3,5 DD) treinado na ODIR; teste RFMiD
    disco     localizador do disco + U-Net (disco/escavação) treinada no PAPILA; teste no PAPILA (20% por grupo)

Saídas em outputs/estresse/: <modelo>_condicoes.csv (uma linha por defeito e nível) e <modelo>_pontuacoes.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from functools import partial

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from oio_preproc import aumento as A, dados, dmri as D, estresse as E, glaucoma as G, rd as RD
from oio_preproc.padronizacao import mascara_fov, padronizar, recorte_quadrado

CONDS = E.condicoes()
SAIDA = dados.SAIDAS / "estresse"
MODELOS = dados.RAIZ / "modelos"
LADO = 768          # a câmera entrega a imagem padronizada a 768 px; a degradação é aplicada nesse tamanho
FOV_GRAUS = 45.0


def amostrar(t: pd.DataFrame, n: int | None, seed: int = 0) -> pd.DataFrame:
    if not n:
        return t.reset_index(drop=True)
    return t.groupby("fonte", group_keys=False).sample(frac=1, random_state=seed).groupby("fonte").head(n).reset_index(drop=True)


def _rng(i: int) -> np.random.Generator:
    """Mesma semente para todos os níveis de uma imagem: o reflexo cai no mesmo lugar, só muda a força."""
    return np.random.default_rng(1000 + i)


# ------------------------------------------------------------------------------------------- classificadores
def _condicoes_de_uma_imagem(arquivo: str, i: int, preparar):
    sq = padronizar(dados.carregar_rgb(arquivo), LADO)[0]
    saida = []
    for tipo, nivel in CONDS:
        try:
            x = A.degradar(sq, tipo, nivel, _rng(i))
            saida.append(preparar(x, E.fov_efetivo(FOV_GRAUS, tipo, nivel)))
        except Exception:  # noqa: BLE001 — imagem que o pré-processamento não consegue tratar
            saida.append(None)
    return saida


def pontuar_condicoes(arquivos, preparar, pontuar, nome: str, bloco: int = 48):
    """Matriz (imagens × condições) de escores e de pedidos de recaptura."""
    S = np.full((len(arquivos), len(CONDS)), np.nan)
    R = np.zeros((len(arquivos), len(CONDS)), bool)
    t0 = time.time()
    for b in range(0, len(arquivos), bloco):
        res = Parallel(n_jobs=-1)(delayed(_condicoes_de_uma_imagem)(a, b + k, preparar)
                                  for k, a in enumerate(arquivos[b:b + bloco]))
        idx = [(k, c) for k, r in enumerate(res) for c, x in enumerate(r) if x is not None]
        if idx:
            s = pontuar(np.stack([res[k][c][0] for k, c in idx]))
            for (k, c), v in zip(idx, s):
                S[b + k, c], R[b + k, c] = v, res[k][c][1]
        feitas = min(b + bloco, len(arquivos))
        dt = time.time() - t0
        print(f"[{nome}] {feitas}/{len(arquivos)} imagens · {dt / 60:.1f} min · faltam ~{dt / feitas * (len(arquivos) - feitas) / 60:.0f} min")
    return S, R


def resumir_e_salvar(nome: str, y, S, R, fontes):
    tab = E.resumir_classificacao(y, {c: S[:, j] for j, c in enumerate(CONDS)})
    tab["recaptura"] = [round(float(R[:, j].mean()), 3) for j in range(len(CONDS))]
    tab.insert(0, "modelo", nome)
    SAIDA.mkdir(parents=True, exist_ok=True)
    tab.to_csv(SAIDA / f"{nome}_condicoes.csv", index=False)
    np.savez_compressed(SAIDA / f"{nome}_pontuacoes.npz", y=np.asarray(y), S=S, R=R, fontes=np.asarray(fontes),
                        condicoes=np.array([f"{t}:{n}" for t, n in CONDS]))
    limpa = tab.iloc[0]
    print(f"\n=== {nome}: imagens limpas n={limpa.n} · AUROC {limpa.auroc} · sens {limpa.sensibilidade} · "
          f"espec {limpa.especificidade} (limiar {limpa.limiar}, fixado para sensibilidade 0,90)")
    for m in ("sensibilidade", "especificidade", "auroc"):
        print(f"\n{m} por nível\n{E.por_nivel(tab, m).round(3).to_string()}")
    print("\nprimeiro nível com sensibilidade < 0,85:\n" + E.ponto_de_quebra(tab, "sensibilidade", 0.85).to_string())
    return tab


def _prep_rd(x, fov_graus, metodo, inpaint=False):
    if inpaint:  # como o aparelho (camera.processar_rajada): núcleo do reflexo apagado antes do pré-processamento
        from oio_preproc.camera import mascara_reflexo, remover_reflexo
        x = remover_reflexo(x, mascara_reflexo(x, mascara_fov(x)))
    return RD.preprocessar_rd(x, 224, metodo, trabalho=384), False


def _prep_glaucoma(x, fov_graus):
    g = G.preprocessar_glaucoma(x, fov_graus=fov_graus)
    return g["roi_classificacao"], not g["disco_confiavel"]


def _prep_dmri(x, fov_graus):
    return D.preprocessar_dmri(x, fov_graus=fov_graus)["roi"], False


def _variante_glaucoma(rgb):            # igual à variante "roi_4dd" do notebook 03 (mesmo cache de embeddings)
    return G.preprocessar_glaucoma(rgb)["roi_classificacao"]


def _variante_dmri(rgb):                # igual à variante "macula" do notebook 04
    return D.preprocessar_dmri(rgb)["roi"]


def modelo_de_base(tarefa: str, fontes_treino, variante, nome_cache: str, extrator):
    from oio_preproc.experimentos import classificador, representar
    t = dados.tabela_tarefa(tarefa, dados.carregar_manifesto())
    tr = t[t.fonte.isin(fontes_treino)].reset_index(drop=True)
    X, ok = representar(list(tr.arquivo), variante, nome_cache, extrator)
    print(f"[{tarefa}] classificador treinado em {', '.join(fontes_treino)}: {int(ok.sum())} imagens")
    return classificador().fit(X[ok], tr.y.values[ok])


def rodar_rd(args):
    from tensorflow import keras
    pasta = MODELOS / args.pasta_rd
    metodo = json.loads((pasta / "config.json").read_text(encoding="utf-8"))["metodo_rd"]
    modelo = keras.models.load_model(pasta / "rd_referivel_efficientnet_b0.keras", compile=False)
    t = dados.tabela_tarefa("rd_referivel", dados.carregar_manifesto())
    teste = amostrar(t[t.fonte.isin(["IDRiD", "Messidor-2"])], args.amostra)
    print(f"[rd] modelo de modelos/{args.pasta_rd}, realce {metodo}, inpainting {args.inpaint}; teste {len(teste)} imagens ({teste.y.sum()} referíveis)")
    S, R = pontuar_condicoes(list(teste.arquivo), partial(_prep_rd, metodo=metodo, inpaint=args.inpaint),
                             lambda X: modelo.predict(X.astype(np.float32), batch_size=64, verbose=0).ravel(), "rd")
    return resumir_e_salvar("rd" + args.sufixo, teste.y.values, S, R, teste.fonte.values)


def rodar_classificador(nome, tarefa, fontes_treino, fontes_teste, variante, nome_cache, preparar, args):
    from oio_preproc.embeddings import ExtratorCNN
    extrator = ExtratorCNN("efficientnet_b0", 224)
    clf = modelo_de_base(tarefa, fontes_treino, variante, nome_cache, extrator)
    t = dados.tabela_tarefa(tarefa, dados.carregar_manifesto())
    teste = amostrar(t[t.fonte.isin(fontes_teste)], args.amostra)
    print(f"[{nome}] teste {len(teste)} imagens ({teste.y.sum()} positivas)")
    S, R = pontuar_condicoes(list(teste.arquivo), preparar, lambda X: clf.predict_proba(extrator(X))[:, 1], nome)
    return resumir_e_salvar(nome, teste.y.values, S, R, teste.fonte.values)


# ------------------------------------------------------------------------------------- disco + U-Net (PAPILA)
def _par_treino(linha, lado=224):       # igual à célula de treino da U-Net no notebook 03
    rgb = dados.carregar_rgb(linha.arquivo)
    fov = mascara_fov(rgb)
    g = G.preprocessar_glaucoma(rgb, fov=fov, tamanho_segmentacao=lado)
    d = g["disco"]
    alvo = np.dstack([dados.carregar_mascara(linha.mascara_disco), dados.carregar_mascara(linha.mascara_escavacao),
                      np.zeros(rgb.shape[:2], np.uint8)]) * 255
    alvo = recorte_quadrado(padronizar(alvo, 768, fov)[0], d.cx, d.cy, 2.5 * d.dd, lado)
    return g["roi_segmentacao"], (alvo[..., :2] > 127).astype(np.float32)


def _disco_de_uma_imagem(linha, i: int):
    rgb = dados.carregar_rgb(linha.arquivo)
    fov = mascara_fov(rgb)
    sq, m = padronizar(rgb, LADO, fov)
    alvo = np.dstack([dados.carregar_mascara(linha.mascara_disco), dados.carregar_mascara(linha.mascara_escavacao),
                      np.zeros(rgb.shape[:2], np.uint8)]) * 255
    a0 = padronizar(alvo, LADO, fov)[0]
    m3 = np.dstack([m * 255] * 3).astype(np.uint8)
    saida = []
    for tipo, nivel in CONDS:
        try:
            x = A.degradar(sq, tipo, nivel, _rng(i))
            if tipo in E.GEOMETRICOS:   # o gabarito e o campo de visão sofrem a mesma deformação da imagem
                ad = A.degradar(a0, tipo, nivel, _rng(i))
                md = (A.degradar(m3, tipo, nivel, _rng(i))[..., 0] > 127).astype(np.uint8)
            else:
                ad, md = a0, m
            g = G.preprocessar_glaucoma(x, fov_graus=E.fov_efetivo(FOV_GRAUS, tipo, nivel), tamanho_segmentacao=224, fov=md)
            gab = padronizar(ad, LADO, md)[0]
            d = g["disco"]
            gx, gy, gr = G.centro_de_mascara(gab[..., 0] > 127)
            recorte = recorte_quadrado(gab, d.cx, d.cy, 2.5 * d.dd, 224)[..., :2] > 127
            saida.append(dict(roi=g["roi_segmentacao"], alvo=recorte, erro_dd=math.hypot(d.cx - gx, d.cy - gy) / (2 * gr),
                              recaptura=not g["disco_confiavel"]))
        except Exception:  # noqa: BLE001
            saida.append(None)
    return saida


def rodar_disco(args):
    import tensorflow as tf
    from oio_preproc import segmentacao as SG
    from oio_preproc.experimentos import dividir
    df = dados.carregar_manifesto()
    pap = df[(df.fonte == "PAPILA") & (df.mascara_disco != "")].reset_index(drop=True)
    pap["grupo_u"] = pap.grupo
    itr, ite = dividir(pap.assign(y=0), "grupo_u", teste=0.2)
    arq = MODELOS / "unet_disco_escavacao_224.keras"
    if arq.exists() and not args.amostra:
        modelo = tf.keras.models.load_model(arq, compile=False)
        print(f"[disco] U-Net carregada de {arq.name}")
    else:
        pares = Parallel(n_jobs=-1)(delayed(_par_treino)(l) for l in pap.itertuples())
        X, Y = np.stack([p[0] for p in pares]), np.stack([p[1] for p in pares])
        a, b = dividir(pap.iloc[itr].reset_index(drop=True).assign(y=0), "grupo_u", teste=0.15)
        tf.keras.utils.set_random_seed(1)
        t0 = time.time()
        modelo, hist = SG.treinar(X, Y, itr[a], itr[b], epocas=args.epocas_unet, verbose=0)
        print(f"[disco] U-Net treinada em {(time.time() - t0) / 60:.0f} min, {len(hist.history['loss'])} épocas")
        if not args.amostra:
            modelo.save(arq)
    teste = pap.iloc[ite].reset_index(drop=True)
    if args.amostra:
        teste = teste.head(args.amostra)
    print(f"[disco] teste {len(teste)} imagens do PAPILA")
    t0 = time.time()
    res = Parallel(n_jobs=-1)(delayed(_disco_de_uma_imagem)(l, i) for i, l in enumerate(teste.itertuples()))
    print(f"[disco] pré-processamento {(time.time() - t0) / 60:.1f} min")
    linhas = []
    for j, (tipo, nivel) in enumerate(CONDS):
        val = [r[j] for r in res if r[j] is not None]
        P = SG.prever(modelo, np.stack([v["roi"] for v in val]))
        dd = [SG.dice(p[..., 0], v["alvo"][..., 0]) for p, v in zip(P, val)]
        de = [SG.dice(p[..., 1], v["alvo"][..., 1]) for p, v in zip(P, val)]
        vr = np.array([G.vcdr_de_mascaras(v["alvo"][..., 0], v["alvo"][..., 1]) for v in val])
        vp = np.array([G.vcdr_de_mascaras(p[..., 0], p[..., 1]) for p in P])
        erro = np.array([v["erro_dd"] for v in val])
        linhas.append(dict(modelo="disco", tipo=tipo, nivel=nivel, n=len(val), falhas=len(res) - len(val),
                           erro_mediano_dd=round(float(np.median(erro)), 3), acerto_05dd=round(float((erro < 0.5).mean()), 3),
                           dice_disco=round(float(np.mean(dd)), 3), dice_escavacao=round(float(np.mean(de)), 3),
                           vcdr_mae=round(float(np.nanmean(np.abs(vr - vp))), 3),
                           recaptura=round(float(np.mean([v["recaptura"] for v in val])), 3)))
    tab = pd.DataFrame(linhas)
    SAIDA.mkdir(parents=True, exist_ok=True)
    tab.to_csv(SAIDA / "disco_condicoes.csv", index=False)
    limpa = tab.iloc[0]
    print(f"\n=== disco: limpas n={limpa.n} · acerto <0,5 DD {limpa.acerto_05dd} · Dice disco {limpa.dice_disco} · "
          f"escavação {limpa.dice_escavacao} · VCDR MAE {limpa.vcdr_mae}")
    for m in ("acerto_05dd", "dice_disco", "dice_escavacao", "vcdr_mae", "recaptura"):
        print(f"\n{m} por nível\n{E.por_nivel(tab, m).round(3).to_string()}")
    return tab


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelos", nargs="+", default=["disco", "dmri", "glaucoma", "rd"],
                   choices=["rd", "glaucoma", "dmri", "disco"])
    p.add_argument("--amostra", type=int, default=0, help="imagens por fonte (teste rápido); 0 = todas")
    p.add_argument("--epocas-unet", type=int, default=100)
    p.add_argument("--pasta-rd", default="colab_2026-12-02",
                   help="pasta em modelos/ com rd_referivel_efficientnet_b0.keras e config.json ('.' = modelos/)")
    p.add_argument("--inpaint", action="store_true",
                   help="RD: apaga o núcleo do reflexo (máscara + inpainting) antes do pré-processamento, como o aparelho")
    p.add_argument("--sufixo", default="", help="sufixo do nome dos arquivos de saída do RD (ex.: _novo)")
    args = p.parse_args()
    t0 = time.time()
    for nome in args.modelos:
        t1 = time.time()
        if nome == "rd":
            rodar_rd(args)
        elif nome == "glaucoma":
            rodar_classificador("glaucoma", "glaucoma", ["ORIGA", "PAPILA"], ["ODIR", "RFMiD"], _variante_glaucoma,
                                "roi_4dd_treino", _prep_glaucoma, args)
        elif nome == "dmri":
            rodar_classificador("dmri", "dmri", ["ODIR"], ["RFMiD"], _variante_dmri, "macula_treino", _prep_dmri, args)
        else:
            rodar_disco(args)
        print(f"\n[{nome}] concluído em {(time.time() - t1) / 60:.1f} min\n" + "=" * 100)
    print(f"FIM em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
