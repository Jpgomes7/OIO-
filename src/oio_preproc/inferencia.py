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


class ModeloTFLite:
    """Modelo binário: recebe uint8 RGB (H×W×3) e devolve a probabilidade da classe positiva."""

    def __init__(self, caminho: str, threads: int = 4):
        self.it = _interpretador()(model_path=str(caminho), num_threads=threads)
        self.it.allocate_tensors()
        self.entrada = self.it.get_input_details()[0]
        self.saida = self.it.get_output_details()[0]

    def __call__(self, img: np.ndarray) -> float:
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
        return float(y.ravel()[0])
