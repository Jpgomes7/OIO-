#!/usr/bin/env python
"""Triagem no Raspberry Pi: captura (ou arquivos) → correção → qualidade → ramos → modelos TFLite.

    pip install numpy opencv-python-headless ai-edge-litert && pip install -e . --no-deps
    python scripts/pi_inferencia.py --imagens foto1.jpg foto2.jpg
    python scripts/pi_inferencia.py --camera --rajada 8

Com "segmentacao": {"modelo": "unet_30graus_longo/unet_disco_escavacao_30graus.tflite"} em modelos/config.json, a U-Net
confere o recorte do disco e a saída traz a razão escavação/disco (VCDR). Sem essa chave, nada muda.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from oio_preproc.camera import CameraOIO  # noqa: E402
from oio_preproc.fluxo import processar_captura  # noqa: E402
from oio_preproc.inferencia import ModeloTFLite, SegmentadorTFLite  # noqa: E402
from oio_preproc.qualidade import LIMIARES_PADRAO  # noqa: E402

MODELOS = RAIZ / "modelos"


def capturar(n: int, tamanho=(2592, 1944)) -> list[np.ndarray]:
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_still_configuration(main={"size": tamanho, "format": "RGB888"}))
    cam.start()
    time.sleep(0.5)
    quadros = [cam.capture_array()[..., ::-1].copy() for _ in range(n)]  # RGB888 do picamera2 é BGR na memória
    cam.stop()
    return quadros


def ler(caminho: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(caminho, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imagens", nargs="*", default=[])
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--rajada", type=int, default=8)
    ap.add_argument("--calibracao", default=str(MODELOS / "camera_oio.npz"))
    ap.add_argument("--limiares", default=str(MODELOS / "limiares_qualidade.json"))
    ap.add_argument("--config", default=str(MODELOS / "config.json"))
    a = ap.parse_args()

    quadros = capturar(a.rajada) if a.camera else [ler(p) for p in a.imagens]
    if not quadros:
        ap.error("informe --imagens ou --camera")
    camera = CameraOIO.carregar(a.calibracao) if Path(a.calibracao).exists() else CameraOIO()
    limiares = ({k: tuple(v) for k, v in json.loads(Path(a.limiares).read_text()).items()}
                if Path(a.limiares).exists() else LIMIARES_PADRAO)
    cfg = json.loads(Path(a.config).read_text()) if Path(a.config).exists() else {"ramos": {}}

    ramos = tuple(cfg["ramos"]) or ("rd", "glaucoma", "dmri")
    opcoes = {}
    if "segmentacao" in cfg:
        seg = SegmentadorTFLite(MODELOS / cfg["segmentacao"]["modelo"])
        opcoes = {"segmentador": seg, "tamanho_segmentacao": seg.lado}
        ramos = tuple(dict.fromkeys((*ramos, "glaucoma")))
    r = processar_captura(quadros, camera, limiares, ramos=ramos, metodo_rd=cfg.get("metodo_rd", "clahe_lab"), **opcoes)
    saida = {"aprovada": r.aprovada, "tempos_ms": {k: round(v) for k, v in r.tempos_ms.items()}}
    if not r.aprovada:
        saida["recapturar"] = r.qualidade.motivos
    else:
        if r.recapturar:
            saida["recapturar"] = r.recapturar
        if "vcdr" in r.extras:
            saida["razao_escavacao_disco"] = round(r.extras["vcdr"], 2)
        for ramo, info in cfg["ramos"].items():
            if ramo not in r.entradas:   # ramo pediu recaptura
                continue
            t0 = time.perf_counter()
            p = ModeloTFLite(MODELOS / info["modelo"])(r.entradas[ramo])
            saida[ramo] = {"probabilidade": round(p, 4), "encaminhar": p >= info["limiar"]}
            saida["tempos_ms"][f"modelo_{ramo}"] = round((time.perf_counter() - t0) * 1e3)
        saida["aviso"] = "Triagem de apoio; não substitui avaliação oftalmológica."
    print(json.dumps(saida, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
