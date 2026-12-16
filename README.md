# OIO · Pré-processamento de retinografias

orreção da câmera → portão de qualidade → padronização → ramo da doença → modelo TFLite
          (rajada, desinversão,   (nitidez, ruído,     (FOV, quadrado,  RD: retina inteira + CLAHE-LAB
           distorção, campo plano, exposição, reflexo)  borda, DD)       Glaucoma: ROIs do disco + VCDR
           reflexo)                                                       DMRI: mácula + anéis ETDRS
```

Justificativa de cada etapa: [`docs/PREPROCESSAMENTO.md`](docs/PREPROCESSAMENTO.md) · revisão da literatura:
[`docs/REVISAO_LITERATURA.md`](docs/REVISAO_LITERATURA.md) · dados: [`docs/DADOS.md`](docs/DADOS.md).

## Google Colab

1. Envie `oio-preproc.zip` (código + notebooks + dados) para a raiz do seu Google Drive.
2. No Colab, abra `notebooks/OIO_Completo.ipynb` (`Arquivo → Fazer upload de notebook`), escolha GPU T4 e use
   `Ambiente de execução → Executar tudo`. Ele reúne as partes 00–05 em sequência; os notebooks numerados
   continuam disponíveis para rodar uma parte isolada.
3. A primeira célula monta o Drive, extrai o zip em `/content/oio-preproc` e instala o pacote.

Para gerar o zip de novo: `python scripts/empacotar_colab.py`.

## Ambiente local

**Windows (PowerShell)**
```powershell
.\scripts\setup.ps1             # .venv, dependências, dados (~1 GB) e testes
```
**Linux / macOS**
```bash
./scripts/setup.sh
```
**Raspberry Pi** (só inferência)
```bash
./scripts/setup.sh --pi
```

## Notebooks

| # | Notebook | Conteúdo |
|---|---|---|
| 00 | `00_Dados_e_Curadoria` | composição das bases, tarefas binárias, grupos de divisão (paciente + pHash) |
| 01 | `01_Camera_e_Qualidade` | rajada e média alinhada, reflexo, métricas de qualidade por fonte, limiares, latência |
| 02 | `02_Retinopatia_Diabetica` | 5 variantes de realce; ablação APTOS → IDRiD / Messidor-2, com e sem simulação OIO |
| 03 | `03_Glaucoma` | localizador de disco × máscaras do PAPILA, VCDR, ablação de ROI, U-Net disco/escavação |
| 04 | `04_DMRI` | fóvea, recorte macular, grade ETDRS, 60 descritores, fusão com embeddings |
| 05 | `05_Treino_e_Exportacao` | RD referível com simulação OIO e *focal loss*; TFLite FP16/INT8; `modelos/config.json` |
| — | `OIO_Completo` | 00–05 num único arquivo (gerado por `scripts/juntar_notebooks.py`) |
| — | `resultados/OIO_Completo_executado_2026-12-02` | execução de 02/12 no Colab, com saídas (antes das correções de ordem da simulação, reflexo, U-Net e limiar) |

As ablações usam o mesmo protocolo: backbone congelado (EfficientNet-B0) → regressão logística → AUROC com IC95%
no teste interno e em bases externas, com divisão por grupo. Defina `OIO_AMOSTRA=50` para uma execução rápida.

## Estrutura

```
oio-preproc/
├── src/oio_preproc/
│   ├── padronizacao.py   FOV, recorte, padding, extensão de borda, unidades em DD
│   ├── camera.py         desinversão, distorção, campo plano, reflexo, rajada (CameraOIO)
│   ├── qualidade.py      métricas, limiares, mensagens ao operador, calibração
│   ├── rd.py             CLAHE-LAB, Ben Graham, canal verde, mapa vascular
│   ├── glaucoma.py       localização do disco, ROIs, VCDR
│   ├── dmri.py           fóvea, normalização de cor, anéis ETDRS
│   ├── texturas.py       GLCM, LBP, cor (NumPy puro)
│   ├── aumento.py        simulação do OIO (FDA no código, fora do pipeline)
│   ├── curadoria.py      pHash, quase-duplicatas, grupos
│   ├── fluxo.py          captura → qualidade → entradas dos três ramos
│   ├── inferencia.py     modelos TFLite (LiteRT)
│   ├── dados.py · avaliacao.py · experimentos.py · embeddings.py · visualizacao.py · sintetico.py
├── notebooks/            00–05 · OIO_Completo
├── scripts/              download_data · empacotar_colab · juntar_notebooks · pi_inferencia · calibrar_camera · executar_notebooks · setup
├── tests/                pytest
├── data/                 manifest.csv · grupos.csv · raw/ (gerado)
├── modelos/              config.json · limiares · calibração · .tflite (gerados)
└── docs/
```

## Uso no aparelho

```python
from oio_preproc.camera import CameraOIO
from oio_preproc.fluxo import processar_captura

r = processar_captura(quadros, CameraOIO.carregar("modelos/camera_oio.npz"))
if r.aprovada:
    r.entradas            # {"rd", "glaucoma", "dmri"} → uint8 224×224×3
    r.recapturar          # ramos sem entrada e o motivo, ex.: {"glaucoma": "disco óptico não localizado com segurança"}
else:
    print(r.qualidade.motivos)                                     # pedir nova captura
```

```bash
python scripts/calibrar_camera.py --tabuleiro fotos/xadrez --branco fotos/branco.png
python scripts/pi_inferencia.py --camera --rajada 8
```

## Testes

```bash
python -m pytest -q
```
Os testes de dados são pulados se `data/manifest.csv` não existir.

> Triagem de apoio. Não substitui avaliação oftalmológica.
