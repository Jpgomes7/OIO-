import numpy as np
import pytest

from oio_preproc.sintetico import retina_sintetica


@pytest.fixture(scope="session")
def retina():
    return retina_sintetica(768, seed=1)


@pytest.fixture(scope="session")
def retina_reflexo():
    return retina_sintetica(768, seed=2, condicao="rd", reflexo=True)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
