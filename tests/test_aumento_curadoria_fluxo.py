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
