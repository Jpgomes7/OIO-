import math

import numpy as np
import pytest

from oio_preproc import dmri as D, glaucoma as G, rd as R, texturas as T
from oio_preproc.padronizacao import padronizar
from oio_preproc.sintetico import posicao_disco, retina_sintetica


@pytest.mark.parametrize("metodo", R.METODOS)
def test_rd_saida(retina, metodo):
    x = R.preprocessar_rd(retina, 128, metodo)
    assert x.shape == (128, 128, 3) and x.dtype == np.uint8


def test_rd_metodo_invalido(retina):
    with pytest.raises(ValueError):
        R.preprocessar_rd(retina, 64, "inexistente")


def test_clahe_lab_preserva_cromaticidade(retina):
    import cv2
    a = cv2.cvtColor(retina, cv2.COLOR_RGB2LAB)[..., 1:].astype(int)
    b = cv2.cvtColor(R.clahe_lab(retina), cv2.COLOR_RGB2LAB)[..., 1:].astype(int)
    assert np.abs(a - b).mean() < 3


def test_rd_sem_halo_na_borda(retina):
    x = R.preprocessar_rd(retina, 256, "ben_graham")
    assert x[0, 0].sum() == 0 and x[128, 128].sum() > 0


@pytest.mark.parametrize("olho", ["OD", "OE"])
@pytest.mark.parametrize("reflexo", [False, True])
def test_localizar_disco(olho, reflexo):
    img = retina_sintetica(768, seed=3, olho=olho, reflexo=reflexo)
    sq, m = padronizar(img, 768)
    d = G.localizar_disco(sq, m)
    gx, gy = posicao_disco(768, olho)
    assert math.hypot(d.cx - gx, d.cy - gy) < 0.5 * d.dd


def test_glaucoma_rois(retina):
    g = G.preprocessar_glaucoma(retina)
    assert g["roi_segmentacao"].shape == (256, 256, 3) and g["roi_classificacao"].shape == (224, 224, 3)


def test_glaucoma_trava_de_confianca(retina):
    assert G.preprocessar_glaucoma(retina)["disco_confiavel"]          # disco nítido passa no limite padrão
    assert not G.preprocessar_glaucoma(retina, confianca_min=1e9)["disco_confiavel"]
    assert G.preprocessar_glaucoma(retina, confianca_min=None)["disco_confiavel"]


def test_vcdr_de_mascaras():
    disco = np.zeros((100, 100), np.uint8)
    esc = np.zeros_like(disco)
    disco[20:80, 30:70] = 1
    esc[35:65, 40:60] = 1
    assert G.vcdr_de_mascaras(disco, esc) == pytest.approx(0.5)
    assert math.isnan(G.vcdr_de_mascaras(np.zeros_like(disco), esc))


def test_vcdr_analitico_ordena_glaucoma():
    v = [G.vcdr_analitico(G.preprocessar_glaucoma(retina_sintetica(768, s, c))["roi_segmentacao"])["vcdr"]
         for c in ("normal", "glaucoma") for s in (3, 7)]
    assert np.mean(v[2:]) > np.mean(v[:2])


@pytest.mark.parametrize("olho", ["OD", "OE"])
def test_fovea_do_lado_oposto_ao_disco(olho):
    d = D.preprocessar_dmri(retina_sintetica(768, seed=4, olho=olho))
    fx = d["fovea"][0]
    assert d["ancora"] in ("disco", "disco_anatomica")
    assert (fx < d["disco"].cx) if olho == "OD" else (fx > d["disco"].cx)


def test_fovea_ignora_mancha_escura_longe_do_palpite():
    """Uma mancha escura (hemorragia) dentro da janela, mas longe do palpite anatômico, não deve virar a fóvea."""
    import cv2
    from oio_preproc.padronizacao import mascara_fov
    rgb = retina_sintetica(768, seed=4, olho="OD")
    fov = mascara_fov(rgb)
    disco = G.localizar_disco(rgb, fov)
    lado = 1.0 if fov.shape[1] / 2 >= disco.cx else -1.0
    ex, ey = disco.cx + lado * 2.5 * disco.dd, disco.cy + 0.3 * disco.dd
    mx, my = int(ex), int(ey + 0.9 * disco.dd)                  # 0,9 DD abaixo do palpite: dentro da janela de 1 DD
    cv2.circle(rgb, (mx, my), int(0.15 * disco.dd), (5, 2, 2), -1)
    x0, y0, _, a0 = D.localizar_fovea(rgb, fov, disco, desvio_max_dd=None)
    x1, y1, _, a1 = D.localizar_fovea(rgb, fov, disco)
    assert math.hypot(x0 - mx, y0 - my) < 0.2 * disco.dd            # sem a regra: cai na mancha
    assert a1 == "disco_anatomica" and math.hypot(x1 - ex, y1 - ey) < 0.1 * disco.dd


def test_aneis_etdrs_disjuntos():
    a = D.aneis_etdrs(200, 60)
    assert (sum(x.astype(int) for x in a) <= 1).all() and all(x.any() for x in a)


def test_descritores_dmri():
    d = D.preprocessar_dmri(retina_sintetica(768, seed=5, condicao="dmri"))
    f = T.descritores_dmri(d["roi"], d["aneis"])
    assert f.shape == (len(T.NOMES_DESCRITORES_DMRI),) == (60,) and np.isfinite(f).all()


def test_glcm_textura_lisa_vs_ruidosa(rng):
    m = np.ones((64, 64), np.uint8)
    liso = np.full((64, 64), 128, np.uint8)
    ruido = rng.integers(0, 256, (64, 64)).astype(np.uint8)
    assert T.glcm(ruido, m)[0] > T.glcm(liso, m)[0]
    assert T.glcm(liso, m)[2] == pytest.approx(1.0)


def test_lbp_histograma_normalizado(rng):
    h = T.lbp_uniforme(rng.integers(0, 256, (50, 50)).astype(np.uint8), np.ones((50, 50), np.uint8))
    assert h.shape == (10,) and h.sum() == pytest.approx(1.0)


def test_segmentacao_pos_processamento_restringe_escavacao_ao_disco():
    from oio_preproc import segmentacao as SG

    class Falso:
        def predict(self, X, verbose=0):
            p = np.zeros((len(X), 64, 64, 2), np.float32)
            p[:, 20:44, 20:44, 0] = 0.9          # disco
            p[:, 2:6, 2:6, 0] = 0.9              # ruído fora do disco
            p[:, 28:36, 28:36, 1] = 0.9          # escavação
            p[:, 50:60, 50:60, 1] = 0.9          # "escavação" fora do disco
            return p

    m = SG.prever(Falso(), np.zeros((2, 64, 64, 3), np.uint8))
    assert m.shape == (2, 64, 64, 2)
    assert m[0, 3, 3, 0] == 0 and m[0, 30, 30, 0] and m[0, 30, 30, 1] and m[0, 55, 55, 1] == 0
    assert SG.dice(m[0, ..., 1], m[0, ..., 1]) == 1.0


def test_escavacao_valida_recusa_traco_fora_do_disco():
    from oio_preproc.segmentacao import escavacao_valida
    disco = np.zeros((200, 200), np.uint8)
    disco[60:140, 60:140] = 1
    boa, traco = np.zeros_like(disco), np.zeros_like(disco)
    boa[85:115, 85:115] = 1
    traco[194:200, 5:60] = 1
    assert escavacao_valida(disco, boa)
    assert not escavacao_valida(disco, traco)
    assert not escavacao_valida(disco, np.zeros_like(disco))


def _circulo(raio, lado=224, centro=None):
    y, x = np.mgrid[:lado, :lado]
    cx, cy = centro or (lado / 2, lado / 2)
    return (x - cx) ** 2 + (y - cy) ** 2 <= raio ** 2


@pytest.mark.parametrize("lado", [224, 256])
@pytest.mark.parametrize("razao,confere", [(1.0, True), (0.65, True), (1.45, True), (0.5, False), (1.6, False)])
def test_recorte_confere_pelo_tamanho_do_disco(lado, razao, confere):
    m = _circulo(razao * lado / 2.5 / 2, lado)
    assert G.razao_diametro_disco(m) == pytest.approx(razao, abs=0.02)
    assert G.recorte_confere(m) is confere


def test_recorte_sem_disco_nao_confere():
    assert not G.recorte_confere(np.zeros((224, 224), bool))
