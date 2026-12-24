"""Treina a U-Net de disco/escavação no PAPILA com o ângulo certo (30°), recorte variado no treino e várias sementes.

Uso:
    python scripts/treinar_unet.py                  # 3 sementes; retoma: semente já treinada não é refeita
    python scripts/treinar_unet.py --nome unet_30graus_longo --epocas 250 --paciencia 40 --paciencia-taxa 12
    python scripts/treinar_unet.py --rapido         # poucas imagens e 1 época, só para conferir o código
    python scripts/treinar_unet.py --so-avaliar     # refaz só a comparação no teste

O que muda em relação ao notebook 03:
    - fov_graus = 30 (câmera do PAPILA); com 45 o recorte saía com cerca de 2/3 do tamanho planejado;
    - no treino, o recorte sai de um contexto de 4,3 DD em volta do disco anotado, com deslocamento e tamanho
      sorteados, para a rede tolerar o erro do localizador.
Escavação sem anotação válida (`segmentacao.escavacao_valida`) fica fora da perda, da validação e das métricas da
escavação; o disco da imagem continua valendo. Com as máscaras extraídas de novo em 23/12/2026, as 488 são válidas.
A validação e o teste usam o recorte do localizador, como no aparelho. A divisão por grupo é a mesma do notebook 03
e do teste de estresse. A melhor semente é escolhida pela validação; o teste só serve para comparar com os modelos atuais.

ATENÇÃO: no manifesto do PAPILA, `paciente` é o número da foto, então os dois olhos de uma pessoa podem cair em partes
diferentes (74 das 98 fotos de teste têm o outro olho no treino ou na validação). Os resultados são provisórios até
juntar os pares: foto i (0 a 243) e foto i + 244.

O Dice da comparação é calculado na imagem padronizada inteira (768 px), e não dentro do recorte: assim modelos com
recortes de tamanhos diferentes são comparáveis, e disco que ficou fora do recorte conta como erro.

Saídas: modelos/<nome>/semente_<n>.keras e outputs/<nome>/ (históricos, resumo.csv, por_imagem.csv).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from oio_preproc import dados, glaucoma as G
from oio_preproc.experimentos import dividir
from oio_preproc.padronizacao import estender_borda, mascara_fov, padronizar, recorte_quadrado
from oio_preproc.rd import clahe_lab
from oio_preproc.segmentacao import escavacao_valida

PLANO, LADO, DD_ROI = 768, 224, 2.5
FOV_PAPILA, FOV_ANTIGO = 30.0, 45.0
LADO_CONTEXTO, DD_CONTEXTO = 448, 4.3
DESLOCAMENTO_DD, TAMANHO_DD = 0.6, (2.1, 3.0)     # centro ± 0,6 DD; lado do recorte entre 2,1 e 3,0 DD
ATUAIS = {"atual_notebook03": "unet_disco_escavacao.keras", "atual_estresse": "unet_disco_escavacao_224.keras"}


def _alvo_no_plano(linha, fov):
    """(máscaras em 0–255 na imagem de 768 px, escavação é anotação de verdade?)"""
    d, e = dados.carregar_mascara(linha.mascara_disco), dados.carregar_mascara(linha.mascara_escavacao)
    a = np.dstack([d, e, np.zeros(fov.shape, np.uint8)]) * 255
    return padronizar(a, PLANO, fov)[0], escavacao_valida(d, e)


def _com_validade(y, valida):
    """Máscara (H, W, 3): disco, escavação e um canal constante que diz se a escavação vale."""
    y = (y[..., :2] > 127).astype(np.uint8)
    return np.dstack([y, np.full(y.shape[:2], valida, np.uint8)])


def contexto_de_treino(linha):
    rgb = dados.carregar_rgb(linha.arquivo)
    fov = mascara_fov(rgb)
    sq, m = padronizar(rgb, PLANO, fov)
    realce = clahe_lab(estender_borda(sq, m), clip=1.5)
    alvo, valida = _alvo_no_plano(linha, fov)
    cx, cy, r = G.centro_de_mascara(alvo[..., 0] > 127)
    lado = DD_CONTEXTO * 2 * r
    return (recorte_quadrado(realce, cx, cy, lado, LADO_CONTEXTO),
            _com_validade(recorte_quadrado(alvo, cx, cy, lado, LADO_CONTEXTO), valida))


def recorte_do_localizador(linha, fov_graus):
    rgb = dados.carregar_rgb(linha.arquivo)
    fov = mascara_fov(rgb)
    g = G.preprocessar_glaucoma(rgb, fov_graus=fov_graus, fov=fov, tamanho_segmentacao=LADO)
    d = g["disco"]
    alvo, valida = _alvo_no_plano(linha, fov)
    cx, cy, r = G.centro_de_mascara(alvo[..., 0] > 127)
    y = _com_validade(recorte_quadrado(alvo, d.cx, d.cy, DD_ROI * d.dd, LADO), valida)
    return dict(x=g["roi_segmentacao"], y=y, valida=valida, plano=alvo[..., :2] > 127,
                geo=(d.cx, d.cy, DD_ROI * d.dd), erro_dd=float(np.hypot(d.cx - cx, d.cy - cy) / (2 * r)),
                confiavel=bool(g["disco_confiavel"]))


def devolver_ao_plano(mascara, geo):
    """Inverso de `recorte_quadrado`: leva a máscara do recorte de volta para a imagem de 768 px."""
    cx, cy, lado = geo
    s = LADO / lado
    M = np.float32([[s, 0, -(cx - lado / 2) * s], [0, s, -(cy - lado / 2) * s]])
    return cv2.warpAffine(mascara.astype(np.uint8), M, (PLANO, PLANO), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0


def conjunto_de_treino(X, Y, lote):
    """Lê do numpy por índice (sem copiar as imagens para dentro do TensorFlow, para poupar memória)."""
    import tensorflow as tf
    from oio_preproc.segmentacao import _aumentar

    def ler(i):
        x, y = tf.numpy_function(lambda k: (X[k], Y[k]), [i], (tf.uint8, tf.uint8))
        x.set_shape((LADO_CONTEXTO, LADO_CONTEXTO, 3))
        y.set_shape((LADO_CONTEXTO, LADO_CONTEXTO, 3))
        lado = tf.random.uniform((), *TAMANHO_DD) / DD_CONTEXTO
        centro = 0.5 + tf.random.uniform((2,), -DESLOCAMENTO_DD, DESLOCAMENTO_DD) / DD_CONTEXTO
        caixa = tf.concat([centro - lado / 2, centro + lado / 2], 0)[None]
        xy = tf.concat([tf.cast(x, tf.float32), tf.cast(y, tf.float32)], -1)[None]
        xy = tf.image.crop_and_resize(xy, caixa, [0], (LADO, LADO))[0]
        return _aumentar(xy[..., :3], tf.cast(xy[..., 3:] > 0.5, tf.float32))

    return (tf.data.Dataset.range(len(X)).shuffle(len(X)).map(ler, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(lote).prefetch(2))


def _dice_por_canal(y, p):
    import tensorflow as tf
    y = y[..., :2]
    return (2 * tf.reduce_sum(y * p, (1, 2)) + 1) / (tf.reduce_sum(y + p, (1, 2)) + 1)


def perda(y, p):
    """`segmentacao.perda` com peso zero para a escavação sem anotação; igual a ela quando todas valem."""
    import tensorflow as tf
    peso = tf.concat([tf.ones_like(y[:, 0, 0, :1]), y[:, 0, 0, 2:]], -1)
    q = tf.clip_by_value(p, 1e-7, 1 - 1e-7)
    bce = -tf.reduce_mean(y[..., :2] * tf.math.log(q) + (1 - y[..., :2]) * tf.math.log(1 - q), (1, 2))
    return 1 + tf.reduce_sum(peso * (bce - _dice_por_canal(y, p))) / tf.reduce_sum(peso)


def dice_disco(y, p):
    import tensorflow as tf
    return tf.reduce_mean(_dice_por_canal(y, p)[:, 0])


def dice_escavacao(y, p):
    import tensorflow as tf
    v = y[:, 0, 0, 2]
    return tf.reduce_sum(v * _dice_por_canal(y, p)[:, 1]) / tf.maximum(tf.reduce_sum(v), 1)


def treinar_semente(semente, X, Y, Xv, Yv, epocas, arq, saida, paciencia=15, paciencia_taxa=6):
    import tensorflow as tf
    from oio_preproc import segmentacao as SG
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(semente)
    modelo = SG.unet(LADO)
    modelo.compile(tf.keras.optimizers.Adam(3e-4), loss=perda, metrics=[dice_disco, dice_escavacao])
    t0 = time.time()

    def avisar(ep, logs):
        if ep == 0 or (ep + 1) % 10 == 0:
            print(f"[semente {semente}] época {ep + 1} · {(time.time() - t0) / 60:.1f} min · validação: disco "
                  f"{logs['val_dice_disco']:.3f}, escavação {logs['val_dice_escavacao']:.3f}")

    K = tf.keras.callbacks
    h = modelo.fit(conjunto_de_treino(X, Y, 16), validation_data=(Xv, Yv), validation_batch_size=len(Xv), epochs=epocas, verbose=0, callbacks=[
        K.EarlyStopping("val_dice_escavacao", mode="max", patience=paciencia, restore_best_weights=True, start_from_epoch=15),
        K.ReduceLROnPlateau("val_loss", factor=0.5, patience=paciencia_taxa, min_lr=1e-5), K.LambdaCallback(on_epoch_end=avisar)])
    hist = {k: [float(v) for v in vs] for k, vs in h.history.items()}
    (saida / f"historico_semente_{semente}.json").write_text(json.dumps(hist), encoding="utf-8")
    modelo.save(arq)
    print(f"[semente {semente}] pronta: {len(hist['loss'])} épocas em {(time.time() - t0) / 60:.0f} min")


def avaliar(modelo, R):
    from oio_preproc import segmentacao as SG
    P = SG.prever(modelo, np.stack([r["x"] for r in R]))
    linhas = []
    for p, r in zip(P, R):
        disco, esc = devolver_ao_plano(p[..., 0], r["geo"]), devolver_ao_plano(p[..., 1], r["geo"])
        a, b = r["plano"][..., 0], r["plano"][..., 1]
        v = r["valida"]
        linhas.append(dict(dice_disco=SG.dice(disco, a), dice_escavacao=SG.dice(esc, b) if v else np.nan,
                           erro_dd=r["erro_dd"], confiavel=r["confiavel"], escavacao_valida=v,
                           erro_vcdr=abs(G.vcdr_de_mascaras(disco, esc) - G.vcdr_de_mascaras(a, b)) if v else np.nan))
    return pd.DataFrame(linhas)


def ic_pareado(dif, n=2000):
    """IC 95% da diferença média, sorteando imagens (as duas redes veem as mesmas)."""
    rng = np.random.default_rng(0)
    m = dif[rng.integers(0, len(dif), (n, len(dif)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sementes", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--epocas", type=int, default=100)
    p.add_argument("--paciencia", type=int, default=15, help="épocas sem melhora na validação até parar")
    p.add_argument("--paciencia-taxa", type=int, default=6, help="épocas sem melhora até reduzir a taxa de aprendizado")
    p.add_argument("--nome", default="unet_30graus", help="pasta de saída em modelos/ e outputs/")
    p.add_argument("--processos", type=int, default=4)
    p.add_argument("--rapido", action="store_true")
    p.add_argument("--so-avaliar", action="store_true")
    a = p.parse_args()
    nome = a.nome + ("_rapido" if a.rapido else "")
    saida, pasta = dados.SAIDAS / nome, (dados.SAIDAS / nome if a.rapido else dados.RAIZ / "modelos" / nome)
    saida.mkdir(parents=True, exist_ok=True)
    pasta.mkdir(parents=True, exist_ok=True)

    df = dados.carregar_manifesto()
    pap = df[(df.fonte == "PAPILA") & (df.mascara_disco != "")].reset_index(drop=True)
    pap["grupo_u"] = pap.grupo
    itr, ite = dividir(pap.assign(y=0), "grupo_u", teste=0.2)
    ka, kb = dividir(pap.iloc[itr].reset_index(drop=True).assign(y=0), "grupo_u", teste=0.15)
    itr, iva = itr[ka], itr[kb]
    if a.rapido:
        itr, iva, ite, a.sementes, a.epocas, a.processos = itr[:8], iva[:4], ite[:4], a.sementes[:1], 1, 1
    print(f"treino {len(itr)} · validação {len(iva)} · teste {len(ite)} · sementes {a.sementes}")

    t0 = time.time()
    with Parallel(n_jobs=a.processos) as par:
        faltam = [s for s in a.sementes if not (pasta / f"semente_{s}.keras").exists()]
        if faltam and not a.so_avaliar:
            pares = par(delayed(contexto_de_treino)(l) for l in pap.iloc[itr].itertuples())
            X, Y = np.stack([q[0] for q in pares]), np.stack([q[1] for q in pares])
            del pares
        V = par(delayed(recorte_do_localizador)(l, FOV_PAPILA) for l in pap.iloc[iva].itertuples())
        T = {f: par(delayed(recorte_do_localizador)(l, f) for l in pap.iloc[ite].itertuples())
             for f in (FOV_PAPILA, FOV_ANTIGO)}
    print(f"pré-processamento {(time.time() - t0) / 60:.1f} min")

    if faltam and not a.so_avaliar:
        Xv = np.stack([v["x"] for v in V]).astype(np.float32)
        Yv = np.stack([v["y"] for v in V]).astype(np.float32)
        for s in faltam:
            treinar_semente(s, X, Y, Xv, Yv, a.epocas, pasta / f"semente_{s}.keras", saida,
                            a.paciencia, a.paciencia_taxa)

    import tensorflow as tf
    ler = lambda arq: tf.keras.models.load_model(arq, compile=False)  # noqa: E731
    por_imagem, val = {}, {}
    for s in a.sementes:
        m = ler(pasta / f"semente_{s}.keras")
        val[s] = avaliar(m, V).dice_escavacao.mean()
        por_imagem[f"nova_semente_{s}"] = avaliar(m, T[FOV_PAPILA])
    for n, arq in ATUAIS.items():
        por_imagem[n] = avaliar(ler(dados.RAIZ / "modelos" / arq), T[FOV_ANTIGO])

    linhas = []
    for n, t in por_imagem.items():
        ok = t.erro_dd < 0.5
        linhas.append(dict(modelo=n, n=len(t), n_escavacao=int(t.escavacao_valida.sum()), dice_disco=t.dice_disco.mean(), dice_escavacao=t.dice_escavacao.mean(),
                           vcdr_mae=t.erro_vcdr.mean(), sem_vcdr=int(t.erro_vcdr[t.escavacao_valida].isna().sum()), n_local_certo=int(ok.sum()),
                           disco_local_certo=t.dice_disco[ok].mean(), escavacao_local_certo=t.dice_escavacao[ok].mean(),
                           vcdr_mae_local_certo=t.erro_vcdr[ok].mean(), n_trava=int(t.confiavel.sum()),
                           disco_trava=t.dice_disco[t.confiavel].mean(), escavacao_trava=t.dice_escavacao[t.confiavel].mean()))
    tab = pd.DataFrame(linhas).round(3)
    tab.to_csv(saida / "resumo.csv", index=False)
    pd.concat([t.assign(modelo=n, imagem=pap.iloc[ite].arquivo.values) for n, t in por_imagem.items()]).to_csv(
        saida / "por_imagem.csv", index=False)
    melhor = max(val, key=val.get)
    print("\n" + tab.T.to_string(header=False))
    print(f"\nescavação na validação por semente: { {s: round(float(v), 3) for s, v in val.items()} } → escolhida: {melhor}")
    for n in ATUAIS:
        for c in ("dice_disco", "dice_escavacao"):
            d = por_imagem[f"nova_semente_{melhor}"][c].values - por_imagem[n][c].values
            d = d[~np.isnan(d)]
            lo, hi = ic_pareado(d)
            print(f"nova − {n} · {c}: {d.mean():+.3f} (IC 95% {lo:+.3f} a {hi:+.3f})")
    print("FIM")


if __name__ == "__main__":
    main()
