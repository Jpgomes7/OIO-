"""Retinografia sintética para testes (não usar em treino)."""
from __future__ import annotations

import cv2
import numpy as np


def retina_sintetica(tamanho: int = 768, seed: int = 0, condicao: str = "normal", olho: str = "OD",
                     reflexo: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = tamanho
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c, R = s / 2, s * 0.47
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / R
    img = np.dstack([np.full((s, s), 200), np.full((s, s), 90), np.full((s, s), 40)]).astype(np.float32)
    img *= (1 - 0.45 * d ** 2)[..., None]
    lado = 1 if olho == "OD" else -1
    dx, dy = c + lado * 0.42 * R, c - 0.03 * R
    fx, fy = dx - lado * 0.7 * R, dy + 0.084 * R
    rd = 0.14 * R

    vasos = np.zeros((s, s), np.float32)
    for _ in range(10):
        ang, pts = rng.uniform(0, 2 * np.pi), [(dx, dy)]
        for _ in range(25):
            ang += rng.normal(0, 0.18)
            pts.append((pts[-1][0] + np.cos(ang) * s * 0.03, pts[-1][1] + np.sin(ang) * s * 0.03))
        cv2.polylines(vasos, [np.int32(pts)], False, 1.0, thickness=max(2, s // 180), lineType=cv2.LINE_AA)
    vasos = cv2.GaussianBlur(vasos, (0, 0), 1.2)
    img[..., 0] -= 60 * vasos
    img[..., 1] -= 50 * vasos

    img *= (1 - 0.35 * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * (0.06 * R) ** 2)))[..., None]
    razao = 0.75 if condicao == "glaucoma" else 0.35
    img += np.exp(-((xx - dx) ** 2 + (yy - dy) ** 2) / (2 * (rd * 0.55) ** 2))[..., None] * np.float32([55, 110, 90])
    img += np.exp(-((xx - dx) ** 2 + (yy - dy) ** 2) / (2 * (rd * 0.55 * razao) ** 2))[..., None] * np.float32([10, 40, 60])
    if condicao == "rd":
        for _ in range(40):
            x, y = rng.uniform(c - 0.7 * R, c + 0.7 * R, 2)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(1, 4)), (90, 20, 10), -1)
        for _ in range(15):
            x, y = rng.uniform(c - 0.5 * R, c + 0.5 * R, 2)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(3, 7)), (240, 220, 90), -1)
    if condicao == "dmri":
        for _ in range(30):
            cv2.circle(img, (int(fx + rng.normal(0, 0.06 * R)), int(fy + rng.normal(0, 0.06 * R))),
                       int(rng.integers(2, 6)), (235, 200, 110), -1)
    if reflexo:
        img += np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * (0.05 * R) ** 2))[..., None] * 255
    img += rng.normal(0, 3, img.shape)
    img[d > 1] = 0
    return np.clip(img, 0, 255).astype(np.uint8)


def posicao_disco(tamanho: int = 768, olho: str = "OD"):
    c, R = tamanho / 2, tamanho * 0.47
    return c + (1 if olho == "OD" else -1) * 0.42 * R, c - 0.03 * R
