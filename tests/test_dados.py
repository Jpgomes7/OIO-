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
    p = df[df.mascara_disco != ""].head(10)
    for _, r in p.iterrows():
        d, e = dados.carregar_mascara(r.mascara_disco), dados.carregar_mascara(r.mascara_escavacao)
        img = dados.carregar_rgb(r.arquivo)
        assert d.shape == img.shape[:2]
        assert ((e > 0) & (d > 0)).sum() >= 0.9 * (e > 0).sum()
        assert 0.1 < vcdr_de_mascaras(d, e) < 1.0
        assert 0.005 < d.mean() < 0.15
