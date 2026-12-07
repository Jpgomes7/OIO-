"""Pré-processamento de retinografias do retinógrafo OIO: RD, glaucoma e DMRI.

Os módulos de processamento dependem só de numpy e OpenCV e rodam igual no Colab e no Raspberry Pi.
`dados`, `avaliacao`, `experimentos` e `embeddings` exigem pandas/scikit-learn/TensorFlow e são importados à parte.
"""
from . import aumento, camera, curadoria, dmri, fluxo, glaucoma, padronizacao, qualidade, rd, segmentacao, sintetico, texturas

__all__ = ["aumento", "camera", "curadoria", "dmri", "fluxo", "glaucoma", "padronizacao", "qualidade", "rd",
           "sintetico", "texturas"]
__version__ = "0.1.0"
