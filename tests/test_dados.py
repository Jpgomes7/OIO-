import numpy as np
import pytest

from oio_preproc import dados
from oio_preproc.glaucoma import vcdr_de_mascaras

precisa_dados = pytest.mark.skipif(not dados.MANIFESTO.exists(), reason="rode scripts/download_data.py")


@precisa_dados
def test_manifesto_ids_unicos_e_arquivos_existem():
    df = dados.carregar_manifesto()
    assert df.id.is_unique
    amostra = df.sample(min(200, len(df)), random_state=0)
    assert all(dados.caminho(a).exists() for a in amostra.arquivo)


@precisa_dados
@pytest.mark.parametrize("tarefa", ["rd_referivel", "glaucoma", "dmri"])
def test_tarefas_binarias(tarefa):
    t = dados.tabela_tarefa(tarefa)
    if len(t):
        assert set(t.y.unique()) <= {0, 1}


@precisa_dados
def test_mascaras_papila_coerentes():
    df = dados.carregar_manifesto()
    p = df[df.mascara_disco != ""].iloc[::12]          # espalhadas: as primeiras 10 escondiam as máscaras defeituosas
    for _, r in p.iterrows():
        d, e = dados.carregar_mascara(r.mascara_disco), dados.carregar_mascara(r.mascara_escavacao)
        img = dados.carregar_rgb(r.arquivo)
        assert d.shape == img.shape[:2]
        assert ((e > 0) & (d > 0)).sum() >= 0.9 * (e > 0).sum()
        assert 0.05 < vcdr_de_mascaras(d, e) < 1.0
        assert 0.005 < d.mean() < 0.15


def test_area_do_grafico_preserva_mascara_pequena():
    """Figura como a do espelho do PAPILA: eixos com traços e uma escavação menor que a borda da figura."""
    import sys
    sys.path.insert(0, str(dados.RAIZ / "scripts"))
    from download_data import _area_do_grafico
    fig = np.full((480, 640), 255, np.uint8)
    fig[58:428, 82:575] = 0
    fig[300, 78:82] = 0            # traço do eixo y
    fig[428:432, 300] = 0          # traço do eixo x
    fig[200:210, 300:308] = 255    # escavação
    m = _area_do_grafico(fig)
    assert m.shape == (370, 493)
    assert (m > 127).sum() == 80
