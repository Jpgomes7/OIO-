# Dados: fontes, licenças e cuidados

As imagens são retinografias públicas e anonimizadas, baixadas por `python scripts/download_data.py` a partir de
espelhos Parquet no Hugging Face Hub (sem cadastro). Cada imagem é reduzida para 1024 px no maior lado (JPEG q92).
`data/manifest.csv` descreve cada imagem e `data/grupos.csv` guarda o pHash e o grupo de divisão.

| Fonte | Uso | Conteúdo | Resolução original | Licença | Espelho |
|---|---|---|---|---|---|
| **APTOS 2019** | RD, treino | graus ICDR 0–4 | até 3388 px | regras da competição Kaggle (pesquisa) | `EslamHasan/APTOS2019DiabeticRetinopathy` |
| **IDRiD** | RD, teste externo | graus 0–4 (516) | 4288×2848 | CC BY 4.0 | `amin-nejad/idrid-disease-grading` |
| **Messidor-2** | RD, teste externo | graus 0–4 (1744) | até 2240 px | termos ADCIS (pesquisa) | `sngsfydy/Messidor2` |
| **ORIGA** | glaucoma, treino | glaucoma × normal (650) | 2512×2048 | pesquisa | `ai4ophth/ORIGA_dataset` |
| **PAPILA** | glaucoma, treino + segmentação | glaucoma, suspeito, normal (488) + máscaras de disco e escavação | 2576×1934 | CC BY 4.0 | `ai4ophth/PAPILA-dataset` |
| **RFMiD** | glaucoma (ODC) e DMRI | normal (300), DMRI, escavação do disco | 2144×1424 | CC BY 4.0 | `bumbledeep/rfmid` |
| **ODIR-5K** | glaucoma e DMRI | normal (400), glaucoma, DMRI | 512×512 no espelho | pesquisa | `bumbledeep/odir` |

## Tarefas (`dados.tabela_tarefa`)
| Tarefa | Positivo | Negativo | Fontes |
|---|---|---|---|
| `rd_referivel` | grau ICDR ≥ 2 | grau 0–1 | APTOS, IDRiD, Messidor-2 |
| `glaucoma` | glaucoma | normal | ORIGA, PAPILA, RFMiD, ODIR |
| `dmri` | DMRI | normal | ODIR, RFMiD |

## Cuidados
1. **Rótulos herdados.** Nenhum rótulo foi revisado por oftalmologista neste projeto.
2. **RFMiD "glaucoma" = ODC** (escavação do disco): sinal sugestivo, não diagnóstico. Só entram imagens com um único rótulo.
3. **PAPILA:** suspeitos ficam com `condicao = glaucoma_suspeito` e fora da tarefa binária. No espelho, as máscaras
   são figuras do matplotlib; o script recorta a área do gráfico e reamostra para o tamanho da imagem (precisão de ~2 px
   em 1024 px; o VCDR de referência tem erro típico < 0,02).
4. **ODIR está em 512×512** e tem rótulos por paciente; serve como teste de diversidade, não de detalhe fino.
5. **Messidor-2 e APTOS** têm termos de uso próprios: use para pesquisa e não redistribua o pacote de dados publicamente.
6. **Nenhuma base é do OIO.** Os resultados medem robustez entre câmeras de mesa e sob simulação do OIO; o projeto não
   usa fotos de pessoas tiradas com o OIO (sem aprovação do comitê de ética), então nenhum número aqui mede o desempenho
   no aparelho real.

## Imagens do OIO
**Não usar.** O projeto não usa fotos de pessoas tiradas com o OIO, porque não há aprovação do comitê de ética.
Não acrescente linhas com `fonte = "OIO"` ao manifesto. Fotos de alvos sem pessoas (tabuleiro de calibração, alvo
branco) servem só para `scripts/calibrar_camera.py` e não entram no manifesto.

## Esquema de `data/manifest.csv`
| Coluna | Significado |
|---|---|
| `id` | identificador único |
| `fonte` | base de origem |
| `condicao` | `normal`, `rd`, `glaucoma`, `glaucoma_suspeito`, `dmri` |
| `grau_rd` | grau ICDR 0–4 (só bases de RD) |
| `rotulo_original` | rótulo na base de origem |
| `arquivo` | caminho relativo à raiz |
| `largura`, `altura` | tamanho gravado (px) |
| `olho` | `OD`/`OE` quando informado |
| `paciente` | identificador de paciente (ou da imagem, quando a base não informa) |
| `mascara_disco`, `mascara_escavacao` | máscaras PNG (PAPILA) |
| `licenca`, `referencia`, `observacao` | proveniência |
