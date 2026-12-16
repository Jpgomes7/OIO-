import numpy as np

from oio_preproc import estresse as E


def test_condicoes_e_fov():
    c = E.condicoes()
    assert c[0] == E.LIMPA and len(c) == 1 + 8 * 4
    assert E.fov_efetivo(45, "campo", 4) < E.fov_efetivo(45, "campo", 1) < 45
    assert E.fov_efetivo(45, "ruido", 4) == 45 and E.fov_efetivo(45, "campo", 0) == 45


def test_resumo_limiar_fixo_e_quebra():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(100), np.zeros(100)]
    limpa = np.r_[rng.normal(2, 1, 100), rng.normal(0, 1, 100)]
    pont = {c: limpa.copy() for c in E.condicoes()}
    for n in (1, 2, 3, 4):   # o desfoque empurra os positivos para baixo, cada vez mais
        pont[("desfoque", n)] = np.r_[limpa[:100] - 0.6 * n, limpa[100:]]
    pont[("ruido", 4)][:3] = np.nan
    tab = E.resumir_classificacao(y, pont)
    assert tab.iloc[0].sensibilidade >= 0.90
    assert tab.limiar.nunique() == 1
    sens = E.por_nivel(tab, "sensibilidade").loc["desfoque"].values
    assert all(b < a for a, b in zip(sens, sens[1:]))
    assert tab.set_index(["tipo", "nivel"]).loc[("ruido", 4), "falhas"] == 3
    q = E.ponto_de_quebra(tab, "sensibilidade", 0.85)
    assert q["desfoque"] is not None and q["jpeg"] is None
