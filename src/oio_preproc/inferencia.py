"""Execução de modelos TFLite (LiteRT) sem TensorFlow completo — usado no Raspberry Pi."""
from __future__ import annotations

import numpy as np


def _interpretador():
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
    return Interpreter


class _TFLite:
    """Recebe uint8 RGB (H×W×3) e devolve a saída do modelo em float32."""

    def __init__(self, caminho: str, threads: int = 4):
        self.it = _interpretador()(model_path=str(caminho), num_threads=threads)
        self.it.allocate_tensors()
        self.entrada = self.it.get_input_details()[0]
        self.saida = self.it.get_output_details()[0]

    def _saida(self, img: np.ndarray) -> np.ndarray:
        x = img[None].astype(np.float32)
        if self.entrada["dtype"] == np.uint8:
            esc, zero = self.entrada["quantization"]
            x = np.clip(np.round(x / esc + zero), 0, 255).astype(np.uint8)
        self.it.set_tensor(self.entrada["index"], x)
        self.it.invoke()
        y = self.it.get_tensor(self.saida["index"]).astype(np.float32)
        if self.saida["dtype"] == np.uint8:
            esc, zero = self.saida["quantization"]
            y = (y - zero) * esc
        return y


class ModeloTFLite(_TFLite):
    """Modelo binário: recebe uint8 RGB (H×W×3) e devolve a probabilidade da classe positiva."""

    def __call__(self, img: np.ndarray) -> float:
        return float(self._saida(img).ravel()[0])


class SegmentadorTFLite(_TFLite):
    """U-Net de disco e escavação: recebe a ROI uint8 RGB e devolve as máscaras (H, W, 2)."""

    @property
    def lado(self) -> int:
        return int(self.entrada["shape"][1])

    def __call__(self, roi: np.ndarray) -> np.ndarray:
        from .segmentacao import limpar_mascaras
        return limpar_mascaras(self._saida(roi)[0])
