import numpy as np
import pytest

from oio_preproc import aumento as A, curadoria as Cu, fluxo as F
from oio_preproc.camera import CameraOIO
from oio_preproc.padronizacao import padronizar
from oio_preproc.sintetico import retina_sintetica


def test_simular_oio_mantem_forma(retina, rng):
    sq, _ = padronizar(retina, 256)
    for _ in range(10):
        x = A.simular_oio(sq, rng, p=1.0)
        assert x.shape == sq.shape and x.dtype == np.uint8


def test_simular_captura_parte_da_imagem_crua(retina, rng):
    x = A.simular_captura(retina, rng, lado=384)
    assert x.shape == (384, 384, 3) and x.dtype == np.uint8


def test_reflexo_simulado_e_detectado_so_no_nucleo(retina):
    from oio_preproc.camera import mascara_reflexo
    sq, fov = padronizar(retina, 512)
    for semente in range(5):
        com = A.reflexo_especular(sq, np.random.default_rng(semente))
        nucleo = (com.min(axis=2) >= 250) & (fov > 0)
        m = mascara_reflexo(com, fov) > 0
        assert nucleo.sum() > 0 and (m & nucleo).sum() / nucleo.sum() > 0.7
        assert m.mean() < 0.05  # o halo difuso não vira máscara
    assert (mascara_reflexo(sq, fov) > 0).mean() < 0.005


def test_limiar_multifonte_garante_sensibilidade_em_cada_fonte():
    from oio_preproc.avaliacao import limiar_multifonte
    g = np.random.default_rng(0)
    y1, y2 = g.integers(0, 2, 400), g.integers(0, 2, 400)
    s1 = y1 + g.normal(0, 0.6, 400)
    s2 = y2 + g.normal(0, 0.6, 400) - 0.5  # fonte com escores deslocados
    lim, tab = limiar_multifonte({"a": (y1, s1), "b": (y2, s2)}, 0.9)
    assert all(t["sensibilidade"] >= 0.9 for t in tab)


def test_fda_transfere_media_de_cor(retina):
    sq, _ = padronizar(retina, 256)
    alvo = np.zeros_like(sq)
    alvo[...] = (60, 120, 200)
    out = A.fda(sq, alvo, beta=0.05)
    assert out[..., 2].mean() > sq[..., 2].mean() + 30


def test_phash_estavel_e_distinto():
    a = retina_sintetica(256, 1)
    b = np.clip(a.astype(int) + 3, 0, 255).astype(np.uint8)
    c = np.ascontiguousarray(np.rot90(a))
    assert Cu.hamming(Cu.phash(a), Cu.phash(b)) <= 4
    assert Cu.hamming(Cu.phash(a), Cu.phash(c)) > 4


def test_agrupar_quase_duplicatas():
    hs = [0b1010, 0b1011, (1 << 63) | 0xFFFF0000, 0b1010]
    g = Cu.agrupar_quase_duplicatas(hs, 1)
    assert g[0] == g[1] == g[3] != g[2]


def test_grupos_de_divisao_une_paciente_e_duplicata():
    g = Cu.grupos_de_divisao(["p1", "p1", "p2", "p3"], [0, 1, 1, 3])
    assert g[0] == g[1] == g[2] != g[3]


def test_fluxo_aprovado_gera_entradas(retina):
    r = F.processar_captura([retina, retina], CameraOIO(inverter=True, fov_graus=45))
    assert r.aprovada
    assert {"rd", "glaucoma", "glaucoma_segmentacao", "dmri"} <= set(r.entradas)
    assert r.extras["descritores_dmri"].shape == (60,) and r.tempos_ms["total"] > 0


def test_fluxo_disco_incerto_pede_recaptura_so_do_glaucoma(retina):
    r = F.processar_captura(retina, confianca_min_disco=1e9)
    assert r.aprovada and "glaucoma" in r.recapturar
    assert "glaucoma" not in r.entradas and "glaucoma_segmentacao" not in r.entradas
    assert {"rd", "dmri"} <= set(r.entradas) and "disco" in r.extras


def _segmentador(raio_disco, raio_escavacao):
    def seg(roi):
        assert roi.shape == (224, 224, 3)
        y, x = np.mgrid[:224, :224]
        r = np.hypot(x - 112, y - 112)
        return np.stack([r <= raio_disco, r <= raio_escavacao], -1)
    return seg


def test_fluxo_segmentador_confere_o_recorte(retina):
    r = F.processar_captura(retina, ramos=("glaucoma",), segmentador=_segmentador(45, 20), tamanho_segmentacao=224)
    assert not r.recapturar and "glaucoma" in r.entradas
    assert r.extras["vcdr"] == pytest.approx(20 / 45, abs=0.02) and r.extras["mascaras_disco"].shape == (224, 224, 2)


@pytest.mark.parametrize("raio", [-1, 15, 100])
def test_fluxo_disco_de_tamanho_errado_pede_recaptura(retina, raio):
    r = F.processar_captura(retina, segmentador=_segmentador(raio, -1), tamanho_segmentacao=224)
    assert r.aprovada and "tamanho" in r.recapturar["glaucoma"]
    assert "glaucoma" not in r.entradas and "vcdr" not in r.extras
    assert {"rd", "dmri"} <= set(r.entradas)


def test_fluxo_sem_escavacao_nao_informa_vcdr(retina):
    r = F.processar_captura(retina, ramos=("glaucoma",), segmentador=_segmentador(45, -1), tamanho_segmentacao=224)
    assert "glaucoma" in r.entradas and "vcdr" not in r.extras


def test_fluxo_reprovado_nao_gera_entradas(retina):
    r = F.processar_captura((retina * 0.1).astype(np.uint8))
    assert not r.aprovada and not r.entradas


@pytest.mark.parametrize("ramos", [("rd",), ("glaucoma",), ("dmri",)])
def test_fluxo_ramos_isolados(retina, ramos):
    r = F.processar_captura(retina, ramos=ramos)
    assert ramos[0] in r.entradas


def test_assinatura_separa_reencode_de_outra_retina():
    import cv2
    a = retina_sintetica(512, 1)
    b = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)
    c = retina_sintetica(512, 9)
    corr = lambda x, y: float(Cu.assinatura(x)[1].astype(np.float32) @ Cu.assinatura(y)[1].astype(np.float32)) / 4096
    assert corr(a, b) > 0.95 > corr(a, c)


@pytest.mark.parametrize("tipo", [t for t in A.TIPOS_DEGRADACAO if t != "campo"])
def test_degradar_niveis_crescentes(retina, tipo):
    sq, _ = padronizar(retina, 384)
    assert np.array_equal(A.degradar(sq, tipo, 0), sq)
    difs = []
    for nivel in A.NIVEIS[1:]:
        x = A.degradar(sq, tipo, nivel, np.random.default_rng(7))
        assert x.shape == sq.shape and x.dtype == np.uint8
        difs.append(np.abs(x.astype(float) - sq).mean())
    assert all(b > a for a, b in zip(difs, difs[1:])), (tipo, difs)


def test_degradar_mesmo_nivel_mesma_forca(retina):
    sq, _ = padronizar(retina, 384)
    a, b = (A.degradar(sq, "desfoque", 3, np.random.default_rng(s)) for s in (1, 2))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        A.degradar(sq, "desfoque", 5)
    with pytest.raises(ValueError):
        A.degradar(sq, "neblina", 1)


def test_degradar_captura_parte_da_imagem_crua(retina):
    x = A.degradar_captura(retina, "reflexo", 2, lado=384)
    assert x.shape == (384, 384, 3) and x.dtype == np.uint8


def test_degradar_campo_mostra_menos_retina_a_cada_nivel():
    s = 384   # rampa horizontal: a faixa de valores visível mede quanto da imagem cabe no campo
    rampa = np.repeat(np.tile(np.linspace(10, 250, s), (s, 1))[..., None], 3, 2).astype(np.uint8)
    faixas = []
    for nivel in A.NIVEIS[1:]:
        x = A.degradar(rampa, "campo", nivel, np.random.default_rng(3))[..., 0]
        v = x[x > 0]
        faixas.append(int(v.max()) - int(v.min()))
    assert all(b < a for a, b in zip(faixas, faixas[1:])), faixas
