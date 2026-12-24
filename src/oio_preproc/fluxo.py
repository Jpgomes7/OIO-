"""Fluxo completo de uma captura no aparelho: rajada → correção → qualidade → ramos."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .camera import CameraOIO, processar_rajada
from .dmri import preprocessar_dmri
from .glaucoma import CONFIANCA_MIN_DISCO, preprocessar_glaucoma, razao_diametro_disco, recorte_confere, vcdr_de_mascaras
from .qualidade import LIMIARES_PADRAO, ResultadoQualidade, avaliar_qualidade
from .rd import preprocessar_rd
from .texturas import descritores_dmri


@dataclass
class ResultadoFluxo:
    aprovada: bool
    qualidade: ResultadoQualidade
    entradas: dict[str, np.ndarray] = field(default_factory=dict)
    extras: dict = field(default_factory=dict)
    tempos_ms: dict[str, float] = field(default_factory=dict)
    recapturar: dict[str, str] = field(default_factory=dict)   # ramo → motivo; o ramo fica sem entrada


def processar_captura(quadros, camera: CameraOIO | None = None, limiares: dict = LIMIARES_PADRAO,
                      ramos=("rd", "glaucoma", "dmri"), metodo_rd: str = "clahe_lab", tamanho: int = 224,
                      confianca_min_disco: float | None = CONFIANCA_MIN_DISCO, segmentador=None,
                      tamanho_segmentacao: int = 256) -> ResultadoFluxo:
    """`quadros`: lista de RGB (rajada) ou uma única imagem. Capturas reprovadas não seguem para os ramos.
    `segmentador`: função ROI → máscaras (H, W, 2), como `SegmentadorTFLite`. Com ele, o tamanho do disco segmentado
    confere o recorte: se não for plausível, o glaucoma pede recaptura; se for, `extras` traz as máscaras e, se houver escavação, o VCDR."""
    if isinstance(quadros, np.ndarray):
        quadros = [quadros]
    t = {}
    t0 = time.perf_counter()
    cap = processar_rajada(quadros, camera)
    t["captura"] = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    q = avaliar_qualidade(cap["rgb"], limiares, cap["fov"], cap["reflexo"])
    t["qualidade"] = (time.perf_counter() - t0) * 1e3
    if not q.adequada:
        return ResultadoFluxo(False, q, tempos_ms=t)

    fov_graus = camera.fov_graus if camera is not None else 45.0
    entradas, extras, recapturar = {}, {}, {}
    if "rd" in ramos:
        t0 = time.perf_counter()
        entradas["rd"] = preprocessar_rd(cap["rgb"], tamanho, metodo_rd, fov=cap["fov"])
        t["rd"] = (time.perf_counter() - t0) * 1e3
    if "glaucoma" in ramos:
        t0 = time.perf_counter()
        g = preprocessar_glaucoma(cap["rgb"], fov_graus, tamanho=tamanho, fov=cap["fov"],
                                  confianca_min=confianca_min_disco, tamanho_segmentacao=tamanho_segmentacao)
        extras["disco"] = g["disco"]
        motivo = None if g["disco_confiavel"] else "disco óptico não localizado com segurança"
        if motivo is None and segmentador is not None:
            mascaras = segmentador(g["roi_segmentacao"])
            extras["razao_diametro_disco"] = razao_diametro_disco(mascaras[..., 0])
            if recorte_confere(mascaras[..., 0]):
                extras["mascaras_disco"] = mascaras
                if mascaras[..., 1].any():   # sem escavação encontrada não há razão a informar
                    extras["vcdr"] = vcdr_de_mascaras(mascaras[..., 0], mascaras[..., 1])
            else:
                motivo = "o recorte não mostra um disco óptico de tamanho plausível"
        if motivo is None:
            entradas["glaucoma"], entradas["glaucoma_segmentacao"] = g["roi_classificacao"], g["roi_segmentacao"]
        else:   # recorte provavelmente fora do disco: não classificar, pedir nova foto centrada no disco
            recapturar["glaucoma"] = motivo
        t["glaucoma"] = (time.perf_counter() - t0) * 1e3
    if "dmri" in ramos:
        t0 = time.perf_counter()
        d = preprocessar_dmri(cap["rgb"], fov_graus, tamanho=tamanho, fov=cap["fov"])
        entradas["dmri"] = d["roi"]
        extras["descritores_dmri"] = descritores_dmri(d["roi"], d["aneis"])
        extras["fovea_ancora"] = d["ancora"]
        t["dmri"] = (time.perf_counter() - t0) * 1e3
    t["total"] = sum(t.values())
    return ResultadoFluxo(True, q, entradas, extras, t, recapturar)
