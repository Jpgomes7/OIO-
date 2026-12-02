"""Extrator de embeddings com backbone congelado (TensorFlow/Keras)."""
from __future__ import annotations

import numpy as np

ARQUITETURAS = ("efficientnet_b0", "mobilenet_v3_large")


class ExtratorCNN:
    """Backbone ImageNet congelado com pooling global. Entrada: uint8 RGB 0-255."""

    def __init__(self, arquitetura: str = "efficientnet_b0", tamanho: int = 224):
        import tensorflow as tf
        forma = (tamanho, tamanho, 3)
        if arquitetura == "efficientnet_b0":
            self.modelo = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", pooling="avg",
                                                               input_shape=forma)
        elif arquitetura == "mobilenet_v3_large":
            self.modelo = tf.keras.applications.MobileNetV3Large(include_top=False, weights="imagenet", pooling="avg",
                                                                 input_shape=forma, include_preprocessing=True)
        else:
            raise ValueError(arquitetura)
        self.modelo.trainable = False
        self.arquitetura, self.tamanho = arquitetura, tamanho
        self.dimensao = int(self.modelo.output_shape[-1])

    def __call__(self, imagens, lote: int = 64) -> np.ndarray:
        x = np.asarray(imagens, np.float32)
        return self.modelo.predict(x, batch_size=lote, verbose=0)
