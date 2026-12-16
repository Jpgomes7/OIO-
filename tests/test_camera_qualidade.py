import cv2
import numpy as np

from oio_preproc import camera as C, qualidade as Q
from oio_preproc.padronizacao import mascara_fov


def test_desinverter_e_involucao(retina):
    assert (C.desinverter(C.desinverter(retina)) == retina).all()


def test_reflexo_detectado_no_centro(retina_reflexo):
    m = C.mascara_reflexo(retina_reflexo, mascara_fov(retina_reflexo))
    h, w = m.shape
    assert m[h // 2, w // 2] == 1 and m.mean() < 0.05


def test_remover_reflexo_reduz_brancos(retina_reflexo):
    m = C.mascara_reflexo(retina_reflexo)
    out = C.remover_reflexo(retina_reflexo, m)
    assert (out[m > 0].min(axis=1) > 235).mean() < (retina_reflexo[m > 0].min(axis=1) > 235).mean()


def test_nitidez_cai_com_desfoque(retina):
    assert C.nitidez(cv2.GaussianBlur(retina, (0, 0), 3)) < 0.5 * C.nitidez(retina)


def test_selecao_escolhe_quadro_nitido(retina):
    quadros = [cv2.GaussianBlur(retina, (0, 0), 3), retina, cv2.GaussianBlur(retina, (0, 0), 1.5)]
    melhores, _ = C.selecionar_quadros(quadros, 1)
    assert melhores[0] is retina


def test_media_alinhada_reduz_ruido(retina, rng):
    quadros = [np.clip(retina + rng.normal(0, 12, retina.shape), 0, 255).astype(np.uint8) for _ in range(4)]
    media = C.alinhar_e_media(quadros)
    assert np.abs(media.astype(float) - retina).mean() < 0.7 * np.abs(quadros[0].astype(float) - retina).mean()


def test_campo_plano_remove_vinheta():
    yy, xx = np.mgrid[0:200, 0:200]
    vinheta = (1 - 0.5 * (((yy - 100) ** 2 + (xx - 100) ** 2) / 100 ** 2)).clip(0.3, 1)[..., None]
    branco = (np.full((200, 200, 3), 220) * vinheta).astype(np.uint8)
    cena = (np.full((200, 200, 3), 120) * vinheta).astype(np.uint8)
    assert C.campo_plano(cena, branco).std() < 0.3 * cena.std()


def test_camera_salvar_carregar(tmp_path):
    cam = C.CameraOIO(K=np.eye(3), dist=np.zeros((1, 5)), fov_graus=30)
    cam.salvar(tmp_path / "c.npz")
    c2 = C.CameraOIO.carregar(tmp_path / "c.npz")
    assert np.allclose(c2.K, np.eye(3)) and c2.branco is None and c2.fov_graus == 30


def test_qualidade_aprova_boa_e_reprova_borrada(retina):
    assert Q.avaliar_qualidade(retina).adequada
    lim = dict(Q.LIMIARES_PADRAO, nitidez=(">=", 0.3 * Q.metricas_qualidade(retina)["nitidez"]))
    r = Q.avaliar_qualidade(cv2.GaussianBlur(retina, (0, 0), 6), lim)
    assert not r.adequada and "nitidez" in r.reprovadas and r.motivos


def test_qualidade_reprova_escura(retina):
    r = Q.avaliar_qualidade((retina * 0.15).astype(np.uint8))
    assert not r.adequada


def test_calibrar_limiares_cobertura(retina, rng):
    ms = [Q.metricas_qualidade(cv2.GaussianBlur(retina, (0, 0), s)) for s in rng.uniform(0.1, 1.0, 20)]
    lim = Q.calibrar_limiares(ms, np.ones(20, bool), 0.95)
    aprov = np.mean([Q.aplicar_limiares(m, lim).adequada for m in ms])
    assert aprov >= 0.6


def test_blocagem_e_queda_de_borda_detectam_os_defeitos(retina):
    from oio_preproc import aumento as A, qualidade as Q
    from oio_preproc.padronizacao import padronizar
    sq, _ = padronizar(retina, 512)
    m0 = Q.metricas_qualidade(sq)
    mj = Q.metricas_qualidade(A.degradar(sq, "jpeg", 4))
    mi = Q.metricas_qualidade(A.degradar(sq, "iluminacao", 4))
    assert mj["blocagem"] > m0["blocagem"] + 0.5
    assert mi["queda_borda"] > m0["queda_borda"] + 0.15


def test_calibracao_respeita_limites_por_dano():
    from oio_preproc import qualidade as Q
    met = [{k: 50.0 for k in Q.LIMIARES_PADRAO}] * 20
    lim = Q.calibrar_limiares(met, np.ones(20, bool))
    assert lim["ruido"][1] == Q.LIMITES_POR_DANO["ruido"][1]
