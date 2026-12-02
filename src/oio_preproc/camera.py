"""Correções específicas do OIO (lente condensadora de 20 D + câmera M12)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .padronizacao import mascara_fov, reduzir


def desinverter(rgb: np.ndarray) -> np.ndarray:
    """A oftalmoscopia indireta forma imagem invertida nos dois eixos."""
    return cv2.flip(rgb, -1)


def calibrar_tabuleiro(imagens, padrao=(9, 6), lado_mm: float = 1.0):
    """Calibra a distorção da óptica completa com fotos de tabuleiro. Retorna (K, dist, rms)."""
    objp = np.zeros((padrao[0] * padrao[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:padrao[0], 0:padrao[1]].T.reshape(-1, 2) * lado_mm
    obj, img, tam = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for im in imagens:
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        tam = g.shape[::-1]
        ok, cantos = cv2.findChessboardCorners(g, padrao, None)
        if ok:
            obj.append(objp)
            img.append(cv2.cornerSubPix(g, cantos, (11, 11), (-1, -1), crit))
    if len(obj) < 5:
        raise RuntimeError(f"{len(obj)} tabuleiros detectados; são necessários ao menos 5.")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, tam, None, None)
    return K, dist, rms


def mapas_correcao(K, dist, tamanho_wh, alpha: float = 0.0):
    novaK, _ = cv2.getOptimalNewCameraMatrix(K, dist, tamanho_wh, alpha, tamanho_wh)
    return cv2.initUndistortRectifyMap(K, dist, None, novaK, tamanho_wh, cv2.CV_16SC2)


def campo_plano(rgb: np.ndarray, branco: np.ndarray, escuro: np.ndarray | None = None) -> np.ndarray:
    """Remove vinheta e poeira fixa dividindo pela foto de um alvo branco difuso."""
    img = rgb.astype(np.float32)
    ref = cv2.GaussianBlur(branco.astype(np.float32), (0, 0), 3)
    if escuro is not None:
        img -= escuro.astype(np.float32)
        ref -= escuro.astype(np.float32)
    ref = np.maximum(ref, 1.0)
    return np.clip(img / ref * ref.mean(axis=(0, 1), keepdims=True), 0, 255).astype(np.uint8)


def mascara_reflexo(rgb: np.ndarray, fov: np.ndarray | None = None, v_min: int = 235, s_max: int = 50,
                    dilatacao: int = 5) -> np.ndarray:
    """Pixels quase brancos e pouco saturados (reflexo da lente/córnea)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 2] >= v_min) & (hsv[..., 1] <= s_max)).astype(np.uint8)
    if fov is not None:
        m &= fov.astype(np.uint8)
    if dilatacao > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilatacao + 1,) * 2))
    return m


def remover_reflexo(rgb: np.ndarray, mascara: np.ndarray, raio: int = 5) -> np.ndarray:
    if not mascara.any():
        return rgb
    bgr = cv2.inpaint(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (mascara > 0).astype(np.uint8) * 255, raio,
                      cv2.INPAINT_TELEA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def nitidez(rgb: np.ndarray, mascara: np.ndarray | None = None, lado: int = 512) -> float:
    """Variância do Laplaciano normalizada pelo brilho médio² (independe da exposição)."""
    g = cv2.cvtColor(reduzir(rgb, lado), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    m = np.ones(g.shape, bool)
    if mascara is not None:
        mm = cv2.resize(mascara.astype(np.uint8), g.shape[::-1], interpolation=cv2.INTER_NEAREST)
        mm = cv2.erode(mm, np.ones((9, 9), np.uint8)) > 0
        if mm.sum() >= 100:
            m = mm
    mu = g[m].mean() + 1e-6
    return float(lap[m].var() / mu ** 2 * 1e3)


def selecionar_quadros(quadros, k: int = 3, mascara: np.ndarray | None = None):
    notas = [nitidez(q, mascara) for q in quadros]
    ordem = np.argsort(notas)[::-1][:k]
    return [quadros[i] for i in ordem], [notas[i] for i in ordem]


def alinhar_e_media(quadros) -> np.ndarray:
    """Alinha por correlação de fase (translação) e faz a média."""
    ref = cv2.cvtColor(quadros[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
    janela = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    soma = quadros[0].astype(np.float32)
    for q in quadros[1:]:
        g = cv2.cvtColor(q, cv2.COLOR_RGB2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(ref, g, janela)
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        soma += cv2.warpAffine(q, M, q.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.clip(soma / len(quadros), 0, 255).astype(np.uint8)


@dataclass
class CameraOIO:
    """Calibração de um aparelho: distorção (K, dist), campo plano e campo angular."""
    K: np.ndarray | None = None
    dist: np.ndarray | None = None
    branco: np.ndarray | None = None
    escuro: np.ndarray | None = None
    inverter: bool = True
    fov_graus: float = 30.0
    _mapas: tuple | None = field(default=None, repr=False)

    def salvar(self, caminho) -> None:
        vazio = np.zeros(0)
        np.savez_compressed(caminho, K=vazio if self.K is None else self.K, dist=vazio if self.dist is None else self.dist,
                            branco=vazio if self.branco is None else self.branco,
                            escuro=vazio if self.escuro is None else self.escuro,
                            inverter=self.inverter, fov_graus=self.fov_graus)

    @classmethod
    def carregar(cls, caminho) -> "CameraOIO":
        d = np.load(caminho)
        nz = lambda a: a if a.size else None  # noqa: E731
        return cls(nz(d["K"]), nz(d["dist"]), nz(d["branco"]), nz(d["escuro"]), bool(d["inverter"]), float(d["fov_graus"]))

    def corrigir(self, rgb: np.ndarray) -> np.ndarray:
        out = rgb
        if self.branco is not None and self.branco.shape == rgb.shape:
            out = campo_plano(out, self.branco, self.escuro)
        if self.K is not None and self.dist is not None:
            if self._mapas is None:
                self._mapas = mapas_correcao(self.K, self.dist, (rgb.shape[1], rgb.shape[0]))
            out = cv2.remap(out, self._mapas[0], self._mapas[1], cv2.INTER_LINEAR)
        return desinverter(out) if self.inverter else out


def processar_rajada(quadros, camera: CameraOIO | None = None, k: int = 3, inpaint: bool = True) -> dict:
    """Rajada → k quadros mais nítidos → média alinhada → correções → máscara de reflexo."""
    t0 = time.perf_counter()
    melhores, notas = selecionar_quadros(quadros, k)
    img = alinhar_e_media(melhores) if len(melhores) > 1 else melhores[0]
    if camera is not None:
        img = camera.corrigir(img)
    fov = mascara_fov(img)
    reflexo = mascara_reflexo(img, fov)
    if inpaint:
        img = remover_reflexo(img, reflexo)
    return {"rgb": img, "fov": fov, "reflexo": reflexo, "nitidez_quadros": notas,
            "ms": (time.perf_counter() - t0) * 1e3}
