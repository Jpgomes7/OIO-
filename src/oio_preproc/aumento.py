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


def _pintar_reflexo(rgb: np.ndarray, centro, r_nucleo: float, r_halo: float, intensidade_halo: float) -> np.ndarray:
    """Núcleo saturado de raio `r_nucleo` + halo difuso de raio `r_halo` (frações do lado) somados à imagem."""
    s = rgb.shape[0]
    nucleo = np.zeros(rgb.shape[:2], np.float32)
    cv2.circle(nucleo, centro, max(2, int(s * r_nucleo)), 1.0, -1)
    nucleo = cv2.GaussianBlur(nucleo, (0, 0), 0.003 * s)
    halo = np.zeros_like(nucleo)
    cv2.circle(halo, centro, int(s * r_halo), 1.0, -1)
    halo = cv2.GaussianBlur(halo, (0, 0), 0.025 * s) * intensidade_halo
    g = np.clip(nucleo + halo, 0, 1)[..., None] * (rgb.max(axis=2, keepdims=True) > 0)
    return np.clip(rgb.astype(np.float32) + 255 * g, 0, 255).astype(np.uint8)


def reflexo_especular(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reflexo da lente/córnea: núcleo especular que satura o sensor + halo difuso de baixa intensidade.
    Só o núcleo é removido por inpainting; o halo fica para a correção de iluminação."""
    s = rgb.shape[0]
    centro = (int(s / 2 + rng.normal(0, 0.05 * s)), int(s / 2 + rng.normal(0, 0.05 * s)))
    r_nucleo = rng.uniform(0.008, 0.025)
    r_halo = rng.uniform(0.03, 0.08)
    return _pintar_reflexo(rgb, centro, r_nucleo, r_halo, rng.uniform(0.15, 0.45))


def simular_captura(rgb: np.ndarray, rng: np.random.Generator | None = None, p: float = 1.0,
                    lado: int = 768) -> np.ndarray:
    """Degrada a imagem crua (só padronizada, sem realce) como o OIO a capturaria. O pré-processamento
    roda depois, na saída desta função, como no aparelho."""
    from .padronizacao import padronizar
    return simular_oio(padronizar(rgb, lado)[0], rng, p)


def simular_oio(rgb: np.ndarray, rng: np.random.Generator | None = None, p: float = 0.8,
                razao_fov=(0.6, 0.85)) -> np.ndarray:
    """Aproxima uma retinografia de mesa (quadrada, padronizada) de uma captura do OIO:
    campo de ~30°, distorção, reflexo central, desfoque, iluminação desigual, cor/gama, ruído e JPEG.

    Faixas ajustadas ao portão de qualidade (16/12): ruído e iluminação desigual vão até o limite que o portão
    aprova, onde o teste de estresse mostrou que o modelo falhava; JPEG fica em qualidade ≥ 85, já que capturas
    mais comprimidas são recusadas (o aparelho deve gravar sem compressão forte)."""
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
    if rng.random() < 0.5 * p:   # iluminação desigual: queda de brilho para a borda, até 45%
        img = _vinheta(img, rng.uniform(0.05, 0.45), rng)
    if rng.random() < p:
        f = img.astype(np.float32) / 255 * rng.uniform(0.85, 1.15, 3).astype(np.float32)
        img = (np.clip(f, 0, 1) ** rng.uniform(0.8, 1.2) * 255).astype(np.uint8)
    if rng.random() < 0.7 * p:   # ruído do sensor, σ até 5 (o portão recusa a partir de σ ≈ 6)
        img = np.clip(img + rng.normal(0, rng.uniform(1, 5), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5 * p:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(85, 101))])[1],
                           cv2.IMREAD_UNCHANGED)
    return img


def _vinheta(rgb: np.ndarray, queda: float, rng: np.random.Generator) -> np.ndarray:
    """Escurece a imagem do centro para a borda: ganho 1 − queda·(r/R)², com centro levemente deslocado."""
    s = rgb.shape[0]
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    cx, cy = s / 2 + rng.normal(0, 0.05 * s), s / 2 + rng.normal(0, 0.05 * s)
    d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.49 * s) ** 2
    return np.clip(rgb * np.clip(1 - queda * d2, 0, 1)[..., None], 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------
# Degradações com nível de severidade (teste de estresse)
#
# `simular_oio` sorteia uma mistura de defeitos e serve ao treino. Para medir em que ponto cada etapa ou modelo
# deixa de funcionar, cada defeito também existe isolado, em 4 níveis fixos (0 = sem degradação). Os valores
# estão definidos para uma imagem de 768 px e são escalados para outros tamanhos. Os níveis 1–2 cobrem a faixa
# sorteada por `simular_oio`; 3–4 vão além dela, para achar o ponto de quebra. São um ponto de partida: devem ser
# conferidos com as especificações ópticas do OIO (lente de 20 D, câmera M12) e com imagens de câmera portátil.
# ---------------------------------------------------------------------------------------------------------------

SEVERIDADES: dict[str, tuple] = {
    "desfoque": (0.75, 1.5, 3.0, 5.0),          # σ do desfoque gaussiano, em px a 768 px (foco ruim, tremor)
    "ruido": (3.0, 6.0, 12.0, 20.0),            # σ do ruído gaussiano, em níveis de cinza (sensor pequeno, pouca luz)
    "jpeg": (90, 75, 50, 30),                   # qualidade da compressão JPEG
    "campo": (0.85, 0.75, 0.65, 0.55),          # fração do raio da retina que cabe no campo (lente de 20 D: ~30–40°)
    "reflexo": (0.25, 0.5, 0.75, 1.0),          # escala do reflexo da lente/córnea (1 = maior reflexo sorteado no treino)
    "iluminacao": (0.15, 0.3, 0.45, 0.6),       # queda de brilho do centro para a borda (iluminação desigual)
    "cor": (0.05, 0.10, 0.18, 0.28),            # desvio de cor (vermelho ↑, azul ↓) e de gama
    "distorcao": (0.04, 0.08, 0.12, 0.18),      # coeficiente de distorção radial da lente
}
TIPOS_DEGRADACAO = tuple(SEVERIDADES)
NIVEIS = (0, 1, 2, 3, 4)


def _mascara_circular(s: int) -> np.ndarray:
    yy, xx = np.mgrid[0:s, 0:s]
    return (((xx - s / 2) ** 2 + (yy - s / 2) ** 2) <= (0.49 * s) ** 2)[..., None].astype(np.uint8)


def degradar(rgb: np.ndarray, tipo: str, nivel: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Aplica UM defeito com severidade fixa (`nivel` de 0 a 4) a uma imagem quadrada e padronizada.

    A intensidade depende só do nível; o `rng` decide apenas detalhes de posição (onde cai o reflexo, para onde
    se desloca o campo), então o mesmo nível tem a mesma força em todas as imagens."""
    if nivel not in NIVEIS:
        raise ValueError(f"nível deve ser 0–4, recebido {nivel}")
    if nivel == 0:   # sem degradação, qualquer que seja o tipo
        return rgb.copy()
    if tipo not in SEVERIDADES:
        raise ValueError(f"tipo desconhecido: {tipo} (use um de {TIPOS_DEGRADACAO})")
    rng = rng or np.random.default_rng(0)
    v = SEVERIDADES[tipo][nivel - 1]
    s = rgb.shape[0]
    if tipo == "desfoque":
        return cv2.GaussianBlur(rgb, (0, 0), v * s / 768)
    if tipo == "ruido":
        return np.clip(rgb + rng.normal(0, v, rgb.shape), 0, 255).astype(np.uint8)
    if tipo == "jpeg":
        return cv2.imdecode(cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, int(v)])[1], cv2.IMREAD_UNCHANGED)
    if tipo == "campo":
        deslocamento = (1 - v) * 0.5 * s
        ang = rng.uniform(0, 2 * np.pi)
        cx, cy = s / 2 + deslocamento * np.cos(ang), s / 2 + deslocamento * np.sin(ang)
        return recorte_quadrado(rgb, cx, cy, v * s, s) * _mascara_circular(s)
    if tipo == "reflexo":
        centro = (int(s / 2 + rng.normal(0, 0.03 * s)), int(s / 2 + rng.normal(0, 0.03 * s)))
        return _pintar_reflexo(rgb, centro, 0.025 * v, 0.08 * v, 0.45 * v)
    if tipo == "iluminacao":
        return _vinheta(rgb, v, rng)
    if tipo == "cor":
        f = rgb.astype(np.float32) / 255 * np.array([1 + v, 1.0, 1 - v], np.float32)
        return (np.clip(f, 0, 1) ** (1 + v) * 255).astype(np.uint8) * (rgb.max(axis=2, keepdims=True) > 0)
    return distorcao_radial(rgb, v)   # "distorcao"


def degradar_captura(rgb: np.ndarray, tipo: str, nivel: int, rng: np.random.Generator | None = None,
                     lado: int = 768) -> np.ndarray:
    """Como `simular_captura`, mas com um defeito e severidade fixos: padroniza a foto crua e a degrada.
    O pré-processamento roda depois, sobre a saída."""
    from .padronizacao import padronizar
    return degradar(padronizar(rgb, lado)[0], tipo, nivel, rng)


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
