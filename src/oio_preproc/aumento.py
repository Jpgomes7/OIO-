"""Simulação do domínio OIO para treino e transferência de estilo de câmera (FDA)."""
from __future__ import annotations

import cv2
import numpy as np

from .padronizacao import recorte_quadrado


def distorcao_radial(rgb: np.ndarray, k1: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2, h / 2
    xn, yn = (xx - cx) / cx, (yy - cy) / cy
    f = 1 + k1 * (xn ** 2 + yn ** 2)
    return cv2.remap(rgb, (xn * f * cx + cx).astype(np.float32), (yn * f * cy + cy).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def reflexo_especular(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reflexo da lente/córnea: núcleo especular que satura o sensor + halo difuso de baixa intensidade.
    Só o núcleo é removido por inpainting; o halo fica para a correção de iluminação."""
    s = rgb.shape[0]
    centro = (int(s / 2 + rng.normal(0, 0.05 * s)), int(s / 2 + rng.normal(0, 0.05 * s)))
    nucleo = np.zeros(rgb.shape[:2], np.float32)
    cv2.circle(nucleo, centro, max(2, int(s * rng.uniform(0.008, 0.025))), 1.0, -1)
    nucleo = cv2.GaussianBlur(nucleo, (0, 0), 0.003 * s)
    halo = np.zeros_like(nucleo)
    cv2.circle(halo, centro, int(s * rng.uniform(0.03, 0.08)), 1.0, -1)
    halo = cv2.GaussianBlur(halo, (0, 0), 0.025 * s) * rng.uniform(0.15, 0.45)
    g = np.clip(nucleo + halo, 0, 1)[..., None] * (rgb.max(axis=2, keepdims=True) > 0)
    return np.clip(rgb.astype(np.float32) + 255 * g, 0, 255).astype(np.uint8)


def simular_captura(rgb: np.ndarray, rng: np.random.Generator | None = None, p: float = 1.0,
                    lado: int = 768) -> np.ndarray:
    """Degrada a imagem crua (só padronizada, sem realce) como o OIO a capturaria. O pré-processamento
    roda depois, na saída desta função, como no aparelho."""
    from .padronizacao import padronizar
    return simular_oio(padronizar(rgb, lado)[0], rng, p)


def simular_oio(rgb: np.ndarray, rng: np.random.Generator | None = None, p: float = 0.8,
                razao_fov=(0.6, 0.85)) -> np.ndarray:
    """Aproxima uma retinografia de mesa (quadrada, padronizada) de uma captura do OIO:
    campo de ~30°, distorção, reflexo central, desfoque, cor/gama, ruído e JPEG."""
    rng = rng or np.random.default_rng()
    img = rgb.copy()
    s = img.shape[0]
    if rng.random() < p:
        r = rng.uniform(*razao_fov) * s / 2
        img = recorte_quadrado(img, s / 2 + rng.uniform(-0.15, 0.15) * s, s / 2 + rng.uniform(-0.15, 0.15) * s, 2 * r, s)
        yy, xx = np.mgrid[0:s, 0:s]
        img = img * (((xx - s / 2) ** 2 + (yy - s / 2) ** 2) <= (0.49 * s) ** 2)[..., None].astype(np.uint8)
    if rng.random() < 0.6 * p:
        img = distorcao_radial(img, rng.uniform(-0.15, 0.15))
    if rng.random() < 0.6 * p:
        img = reflexo_especular(img, rng)
    if rng.random() < 0.5 * p:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 2.0) * s / 768)  # σ definido a 768 px
    if rng.random() < p:
        f = img.astype(np.float32) / 255 * rng.uniform(0.85, 1.15, 3).astype(np.float32)
        img = (np.clip(f, 0, 1) ** rng.uniform(0.8, 1.2) * 255).astype(np.uint8)
    if rng.random() < 0.6 * p:
        img = np.clip(img + rng.normal(0, rng.uniform(1, 8), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5 * p:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])[1],
                           cv2.IMREAD_UNCHANGED)
    return img


def fda(origem: np.ndarray, alvo: np.ndarray, beta: float = 0.03) -> np.ndarray:
    """Fourier Domain Adaptation: troca a amplitude de baixa frequência de `origem`
    pela de `alvo`, mantendo a fase (estrutura) de `origem`. Fora do pipeline: o alvo seria uma captura real do
    OIO, e o projeto não usa fotos de pessoas tiradas com o aparelho (sem aprovação do comitê de ética)."""
    alvo = cv2.resize(alvo, origem.shape[1::-1], interpolation=cv2.INTER_AREA)
    h, w = origem.shape[:2]
    b, cy, cx = max(1, int(min(h, w) * beta)), h // 2, w // 2
    out = np.empty(origem.shape, np.float32)
    for c in range(3):
        Fo = np.fft.fftshift(np.fft.fft2(origem[..., c].astype(np.float32)))
        Fa = np.fft.fftshift(np.fft.fft2(alvo[..., c].astype(np.float32)))
        amp, fase = np.abs(Fo), np.angle(Fo)
        amp[cy - b:cy + b, cx - b:cx + b] = np.abs(Fa)[cy - b:cy + b, cx - b:cx + b]
        out[..., c] = np.real(np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * fase))))
    return np.clip(out, 0, 255).astype(np.uint8)
