import numpy as np
import pytest

from oio_preproc import padronizacao as P


def _disco(h=400, w=560, r=180):
    yy, xx = np.mgrid[0:h, 0:w]
    m = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < r ** 2
    img = np.zeros((h, w, 3), np.uint8)
    img[m] = (190, 100, 40)
    return img, m


def test_fov_recupera_disco():
    img, m = _disco()
    f = P.mascara_fov(img) > 0
    assert (f & m).sum() / (f | m).sum() > 0.97


def test_fov_imagem_preta():
    assert not P.mascara_fov(np.zeros((100, 100, 3), np.uint8)).any()


def test_padronizar_quadrado_e_fundo_zero(retina):
    sq, m = P.padronizar(retina, 512)
    assert sq.shape == (512, 512, 3) and m.shape == (512, 512)
    assert (sq[m == 0] == 0).all()


def test_estender_borda_sem_preto_e_preserva_dentro():
    img, m = _disco()
    ext = P.estender_borda(img, m.astype(np.uint8))
    assert (ext.max(axis=2) > 0).all()
    assert (ext[m] == img[m]).all()


def test_transformar_ponto_coincide_com_padronizar():
    img, _ = _disco()
    img[200, 400] = (255, 255, 255)
    fov = P.mascara_fov(img)
    sq, _ = P.padronizar(img, 512, fov, erosao=0)
    x, y = P.transformar_ponto(400, 200, fov, 512)
    assert sq[int(round(y)) - 2:int(round(y)) + 3, int(round(x)) - 2:int(round(x)) + 3].max() > 200


@pytest.mark.parametrize("graus,esperado", [(45, 0.138), (30, 0.207)])
def test_diametro_disco_proporcional_ao_campo(graus, esperado):
    m = np.zeros((1000, 1000), np.uint8)
    yy, xx = np.mgrid[0:1000, 0:1000]
    m[(yy - 500) ** 2 + (xx - 500) ** 2 < 500 ** 2] = 1
    assert P.diametro_disco_px(m, graus) / 1000 == pytest.approx(esperado, abs=0.005)


def test_recorte_quadrado_tamanho():
    img = np.full((100, 100, 3), 7, np.uint8)
    out = P.recorte_quadrado(img, 5, 5, 40, 64)
    assert out.shape == (64, 64, 3) and out[0, 0].sum() == 0 and out[-1, -1].sum() > 0
