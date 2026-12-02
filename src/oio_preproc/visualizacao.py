"""Figuras dos notebooks."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np


def grade(imagens, titulos=None, colunas: int = 4, tamanho: float = 3.2):
    linhas = math.ceil(len(imagens) / colunas)
    fig, eixos = plt.subplots(linhas, colunas, figsize=(colunas * tamanho, linhas * tamanho), squeeze=False)
    for i, ax in enumerate(eixos.ravel()):
        ax.axis("off")
        if i < len(imagens):
            im = np.asarray(imagens[i])
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            if titulos:
                ax.set_title(titulos[i], fontsize=8)
    fig.tight_layout()
    return fig


def salvar(fig, nome: str, mostrar: bool = True):
    from .dados import SAIDAS
    pasta = SAIDAS / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    fig.savefig(pasta / f"{nome}.png", dpi=110, bbox_inches="tight")
    if mostrar:
        plt.show()
    plt.close(fig)
