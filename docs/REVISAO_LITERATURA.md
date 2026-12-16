# Análise de Pré-Processamento para o Retinógrafo OIO (Raspberry Pi 4 · 2 GB)
**Escopo:** RD, Glaucoma e DMRI · cruzamento entre o dossiê (MD), a planilha `levantamento_tecnicas_e_modelos.xlsx` (22 artigos), os 3 links do projeto OIO e uma pesquisa web complementar (dez/2026).
**Entregável associado:** `OIO_Pipeline_PreProcessamento.ipynb` (Colab).

---

## 0. TL;DR — o que muda em relação ao dossiê

| # | Decisão | Status vs. dossiê |
|---|---|---|
| 1 | **Existe um "Ramo 0" que o dossiê não tem: correção da câmera OIO** (inversão da imagem, distorção radial, brilho central, poeira, seleção de quadro). Sem ele, nenhum pré-processamento de doença compensa o *domain shift*. | **NOVO — prioridade máxima** |
| 2 | **O OIO enxerga ~30° de retina; as bases públicas têm 45–50°.** Treinar sem simular isso (recorte central + brilho + distorção) cria a mesma queda do Salongcay (rejeição 7,5% → 15,4%). | **NOVO** |
| 3 | RD: manter **FOV crop + pad quadrado + LAB-CLAHE no canal L**, mas **testar Ben Graham e canal verde em ablação** em vez de descartá-los por argumento. A evidência é mista. | Ajuste |
| 4 | RD: **remover Frangi do pipeline de inferência no Pi** (caro em CPU ARM). Usar *black top-hat* no canal verde se precisar de mapa vascular. | Ajuste |
| 5 | Glaucoma: a VCDR por limiar R/G é só **baseline**. O caminho defensável é **segmentação leve disco/escavação** (U-Net/MobileNetV2) treinada em REFUGE/ORIGA/G1020/PAPILA. ROI de classificação deve **incluir a região peripapilar**, não só o disco. | Ajuste |
| 6 | DMRI: manter iso-regiões, mas **definidas pela grade ETDRS em unidades de diâmetro de disco (DD)**, que é o padrão clínico e independe da resolução. | Ajuste |
| 7 | Hardware: no Pi 4 2 GB usar **`tflite-runtime`/LiteRT + OpenCV apenas** (nada de TensorFlow completo, nada de scikit-image em produção). Os números de latência do dossiê (75–315 ms) **não foram medidos no Pi 4** — precisam ser medidos. | Correção |
| 8 | Avaliar tudo por **AUROC cruzado entre bases** (treina APTOS → testa Messidor-2/IDRiD), não por acurácia intra-base. É a métrica que prevê o desempenho no OIO. | Método |

> **Atenção sobre a planilha:** a aba "Como usar" fala em **50 artigos (28 Críticos/Alta)**, mas o arquivo só contém **22 linhas preenchidas**; as linhas 24–51 da aba "Leitura rápida" estão com `#ERROR!`. Os 28 restantes não chegaram até mim — se existirem, mande o CSV original.

---

## 1. O hardware real e o que ele impõe ao pré-processamento

### 1.1 O que sabemos do OIO (Hackaday / Raspberry Pi News)
- Óptica: **lente condensadora de 20 D** + 2 espelhos frontais + **câmera Pi IR 5 MP com lente M12 de 16 mm**; Raspberry Pi 3 no projeto original (o nosso é Pi 4 2 GB).
- **Campo de visão limitado a ~30°**, nem sempre centrado.
- **Distorção radial** causada pela 20 D + lente M12 (citada explicitamente pelos autores).
- **Brilho/reflexo central** (*glare spots at the center*) é o artefato principal — removido por *inpainting* no projeto original.
- Partes do aparelho (suportes de lente) e **poeira** (riscos brancos, pontos pretos) aparecem nas imagens.
- Funciona **só com pupila dilatada**; foco por cremalheira deslizando o bloco óptico (~50 mm da lente ao olho em emétrope).
- Pipeline original: Raspbian + OpenCV + picamera + Flask; graduação 0–4 de RD por CNN em servidor.
- Física da oftalmoscopia indireta (não citado nas páginas, mas inerente à lente de 20 D): a **imagem aérea é invertida vertical e horizontalmente**. Precisa ser desinvertida antes de qualquer lógica anatômica (lado do disco, posição da mácula).
- A página do Instructables não retornou conteúdo legível na consulta.

### 1.2 Consequências diretas

| Restrição | Consequência para o pré-processamento |
|---|---|
| CPU Cortex-A72 4 núcleos, sem GPU/NPU | Tudo em `uint8` com OpenCV; evitar filtros multiescala (Frangi), *wavelets*, GLCM com muitos ângulos/níveis em alta resolução. |
| 2 GB de RAM | Não carregar TensorFlow completo (~1 GB+). Usar `tflite-runtime`/`ai-edge-litert`. Frame 5 MP RGB = ~15 MB; uma rajada de 10 quadros = ~150 MB — cabe. |
| 30° de FOV | O disco e a mácula **raramente aparecem juntos**. O protocolo de captura precisa de **2 campos por olho**: um centrado no disco (glaucoma) e um centrado na mácula (RD + DMRI). |
| Brilho central / poeira | Máscara de artefatos (*glare mask*) + correção de campo plano (*flat-field*) antes do CLAHE — senão o CLAHE amplifica exatamente o artefato. |
| Sensor barato, ruído alto | **Rajada de quadros + seleção pelo mais nítido + média de N quadros alinhados** reduz ruído em √N sem custo de modelo. Mais barato e mais eficaz que qualquer filtro de denoise. |
| Hardware de treino modesto (Colab T4) | **Pré-processar uma vez e gravar em cache** (256–384 px); primeiro **embeddings congelados + classificador linear** (minutos), só depois *fine-tuning* parcial com *mixed precision*. |

---

## 2. Ramo 0 — Aquisição e correção da câmera OIO (novo)

Ordem recomendada, toda em OpenCV, executada **no Pi**:

1. **Captura em rajada (vídeo curto, 1–2 s)** → nota de nitidez por quadro (variância do Laplaciano dentro do FOV) → manter os *k* melhores (k = 3–5).
   - Literatura: seleção automática de quadros em vídeo de oftalmoscópio de smartphone com CNN ([Heliyon 2024](https://doaj.org/article/77e87009663747e3a3653565cce2b750)); filtragem de quadros borrados em vídeo de oftalmoscopia **indireta** ([tese U. Illinois](https://www.ideals.illinois.edu/items/131896)). Para o Pi, o Laplaciano basta; a CNN é opcional.
2. **Alinhamento + média** dos *k* quadros (correlação de fase para translação — barato).
3. **Desinversão** (`cv2.flip(img, -1)`) — obrigatória para a lógica de lateralidade do glaucoma/DMRI.
4. **Correção de distorção radial**: calibrar **uma vez** com tabuleiro de xadrez através da óptica completa (20 D + M12), salvar `K` e `dist`, aplicar `cv2.remap` com mapas pré-computados (custo ~ms).
5. **Correção de campo plano**: capturar um quadro com alvo branco difuso (e um escuro) — divide e remove vinheta + poeira fixa do sensor/lente.
6. **Máscara de brilho/reflexo**: pixels quase brancos e de baixa saturação (critério do trabalho Arclight, [arXiv 1708.07977](https://arxiv.org/pdf/1708.07977)) → dilatar → **guardar a máscara** e:
   - para o modelo: *inpainting* Telea (rápido) **ou** preencher com a mediana local;
   - para o portão de qualidade: se a área de brilho na região de interesse > limiar → pedir recaptura.
   - Solução definitiva é óptica: **polarizadores cruzados** na iluminação e na câmera (usada em patentes de oftalmoscópio indireto com captura de vídeo). Vale a pena discutir com a equipe de hardware — remove o artefato na origem.
7. **Máscara FOV** (círculo/abertura) → recorte → *padding* quadrado.

> **Por que isso é o mais importante:** o Salongcay (2024) e o Tang (2026) mostram que o que derruba o modelo em campo é a **diferença de aquisição**, não a escolha entre CLAHE e Graham. O Ramo 0 ataca a causa.

---

## 3. Simulação do domínio OIO no treino (novo)

O projeto não usa fotos de pessoas tiradas com o OIO (sem aprovação do comitê de ética). Então trazemos as bases públicas **para perto do OIO** na hora do treino:

| Aumento | Parâmetro sugerido | Justificativa |
|---|---|---|
| Recorte central de FOV | raio 0,6–0,8 do FOV original (30°/45° ≈ 0,67) | Simula o campo estreito do OIO |
| Distorção radial sintética | k1 ∈ [−0,15, 0,15] | Simula 20 D + M12 residual |
| Brilho central sintético | blob gaussiano branco, 2–8% da área | Simula reflexo corneano/lente |
| Desfoque gaussiano / de movimento | σ ∈ [0, 2] | Foco manual por cremalheira |
| Ruído + JPEG | σ ∈ [0, 8], q ∈ [60, 95] | Sensor barato |
| Temperatura de cor / gama | ±15% por canal, γ ∈ [0,8, 1,2] | LED diferente do flash de retinógrafo |
| FDA — Fourier Domain Adaptation: **não usada no projeto** | trocaria a amplitude de baixa frequência (β ≈ 0,01–0,05) pela de uma imagem **real do OIO** | Exige capturas reais do aparelho como referência de estilo, que o projeto não usa (sem aprovação do comitê de ética). Fica registrada só como referência da literatura ([FDG/Fourier DG, arXiv 2309.09866](https://arxiv.org/pdf/2309.09866)); estratégia análoga de adaptação de estilo entre câmeras reduziu falsos positivos em RD ([SCR-Net, BMJ Open Ophthalmol 2025](https://pubmed.ncbi.nlm.nih.gov/41274670/)). |

Alerta complementar: o CauDR ([arXiv 2309.15493](https://arxiv.org/html/2309.15493v1)) mostra que redes de RD aprendem **atalhos de cor/saturação** (imagem mais saturada → grau mais alto). Aumento de cor + normalização em LAB mitiga isso.

---

## 4. Ramo RD — análise e recomendação

### 4.1 O que a literatura diz

| Técnica | Evidência | Leitura crítica |
|---|---|---|
| **LAB-CLAHE no L** (clip 2, 8×8) | Ghadai 2026; Anupama 2025 (LAB-ACE); ablação Deepsahith 2026: CLAHE → 91,2% | Preserva cromaticidade; robusto. Ganho isolado medido é **pequeno** (~1 p.p.). |
| **Adaptive Sigmoid** | Anupama 2025: melhor resultado (96,39%, XGBoost + fusão) | Intra-base (APTOS), sem validação externa. Testar, mas não adotar só por isso. |
| **Canal verde + stretching** | Anupama 2025; tradição clássica (maior contraste vaso/fundo) | Perde informação de cor útil para exsudatos (amarelos) e hemorragias (vermelhas). Melhor como **canal extra**, não substituto. |
| **Ben Graham** (`4·(I − Gσ) + 128`) | Vencedor Kaggle 2015; relatos de +4–5% em transfer learning; [Huang et al. arXiv 2110.14160](https://arxiv.org/pdf/2110.14160) trata Graham e CLAHE como as duas operações padrão que atenuam borrão e iluminação irregular; [comparativo Research Square](https://researchsquare.com/article/rs-654484/v1) testa híbridos | O dossiê rejeita por amplificar ruído. Mas Graham **também normaliza iluminação**, o que pode **ajudar** no *domain shift*. A resposta honesta é: **ablação cruzada entre bases**. |
| Frangi / U-Net de vasos | Deepsahith 2026 | Caro no Pi. Só vale se o mapa vascular virar feature (ex.: GNN). Para triagem binária, dispensável. |

### 4.2 Recomendação
- **Padrão:** Ramo 0 → FOV crop → pad quadrado com **extensão por EDT** (evita halo na borda) → **LAB-CLAHE no L** (clip 2,0, 8×8, *blend* α = 0,7) → resize **224** (EfficientNet-B0) ou **256/288** se a latência permitir.
- **Variantes em ablação (todas no notebook):** `none`, `lab_clahe`, `graham`, `green_clahe`, `lab_clahe+graham_light`.
- **Tarefa:** **binária referível (grau ≥ 2)** com probabilidade calibrada; 5 graus só como saída auxiliar (Tang 2026: AUROC 0,940 vs 0,946 entre câmeras; QWK 0,692 → 0,527).
- **Resolução:** microaneurismas somem em 224 px em imagens de 45°. No OIO (30°), a mesma retina ocupa mais pixels — **vantagem**. Ainda assim, medir 224 vs 288 vs 384 na ablação.
- **Treino multibase** (APTOS + EyePACS amostrado + Messidor-2 + IDRiD + DDR/BRSET se disponíveis), como Men et al. 2025 (+9,1% a +27,4% fora do domínio).

---

## 5. Ramo Glaucoma — análise e recomendação

### 5.1 O que a literatura diz
- **VCDR** por detecção (YOLOv7 disco + YOLOv7 escavação): r = 0,91 e MAE 0,0347 no REFUGE (Gao 2024). Biomarcador explicável.
- **Segmentação OD/OC leve cabe em borda**: U-Net + MobileNetV2, < 29 ms em Edge TPU (Rodríguez Corral 2024); *coarse-to-fine* (localiza disco → recorta → segmenta) é o padrão ([Moris et al., arXiv 2209.14383](https://arxiv.org/pdf/2209.14383v2.pdf)).
- **O sinal de glaucoma não está só no disco**: modelos treinados em recortes de raio variável ao redor da cabeça do nervo óptico e até na periferia (disco removido) ainda detectam glaucoma; com recorte de 60% do raio da ONH, AUC 0,80 em REFUGE externo ([Hemelings et al., Sci Rep 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8514536/)). → **ROI muito apertada joga fora a camada de fibras peripapilar.**
- Grad-CAM no disco é instável (Sigut 2024) → biomarcador geométrico é mais defensável.
- Métrica alternativa: **razão rima-disco** foi relatada como 8–10% mais precisa que a CDR para pré-triagem ([PMC6506519](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6506519/)).
- Meta de produto: sensibilidade ~91% / especificidade ~94% (Senthil 2025, smartphone offline).

### 5.2 Recomendação
1. **Protocolo de captura:** campo **centrado no disco** (no OIO com 30°, é obrigatório).
2. **Localização do disco** em 2 níveis: (a) clássico no Pi — região mais brilhante do canal L/R borrado dentro do FOV, validada por convergência de vasos (custo ~ms); (b) se falhar, regressor leve de heatmap treinado com `idrid_localization` + REFUGE.
3. **Duas ROIs a partir do centro e raio do disco (r):**
   - **ROI de segmentação:** lado ≈ **2,5 DD** (≈ 5r) → 256 px → U-Net leve → máscaras OD/OC → **VCDR, RDR, regra ISNT**.
   - **ROI de classificação:** lado ≈ **4 DD** (≈ 8r) → 224 px → CNN leve, incluindo a região peripapilar.
4. **Realce:** CLAHE suave no L (clip 1,5) — o canal R delimita o disco, o G evidencia a escavação; manter **os três canais** para a rede e usar R/G apenas no baseline analítico.
5. **Saída:** VCDR (explicável) + score da CNN; decisão por regra simples ou regressão logística sobre os dois.

> **Correção ao dossiê:** a ROI "2,4× o raio" (≈ 1,2 DD de lado) corta a borda do disco grande e toda a região peripapilar. Use 2,5 DD para segmentar e ~4 DD para classificar, e **meça na ablação**.

---

## 6. Ramo DMRI — análise e recomendação

### 6.1 O que a literatura diz
- Handcrafted por iso-regiões (Haralick/wavelet) + votação: 96,85% (Abd El-Khalek 2024), sem validação externa.
- ADAM 2020: **1.200 imagens** com rótulo de DMRI; ensembles e **conhecimento clínico** (ex.: recortar a região macular) foram decisivos ([relatório ADAM, arXiv 2009.01548](https://arxiv.org/pdf/2009.01548); [visão geral, arXiv 2202.07983](https://arxiv.org/pdf/2202.07983v3.pdf)).
- Triagem de drusas mapeia a mácula num **raio de 6.000 µm** em torno do centro, seguindo o protocolo AREDS, localizando-a a partir do disco ([PMC10264426](https://pmc.ncbi.nlm.nih.gov/articles/PMC10264426)).
- Pipelines usam gama + CLAHE e recorte de fundo preto; bordas pretas reduzem a acurácia ([revisão PMC11273790](https://pmc.ncbi.nlm.nih.gov/articles/PMC11273790)).
- Segmentação de lesões de DMRI em RGB com U-Net + perdas para desbalanceamento ([arXiv 2510.26778](https://arxiv.org/html/2510.26778v1)) — referência para uma fase 2.

### 6.2 Recomendação
1. **Captura centrada na mácula** (o mesmo campo serve para RD).
2. **Localização da fóvea:** (a) se o disco está visível: fóvea ≈ **2,5 DD temporal e ~0,3 DD inferior** ao centro do disco; (b) senão: mínimo de intensidade do L fortemente borrado próximo ao centro do FOV.
3. **Grade ETDRS em unidades de DD** (1 DD ≈ 1,8 mm): central Ø 1 mm (r ≈ 0,28 DD), interno Ø 3 mm (r ≈ 0,83 DD), externo Ø 6 mm (r ≈ 1,67 DD). Recorte macular de lado ≈ 3,5 DD → 224 px.
4. **Sem CLAHE agressivo:** a cor amarela das drusas é o sinal. Usar **normalização de cor em LAB** (média/desvio do L, a*, b* para uma referência) + gama.
5. **Features por anel (leves, implementadas em NumPy/OpenCV, rodam no Pi):** GLCM (contraste, homogeneidade, energia, correlação — 4 ângulos, 16 níveis), histograma LBP uniforme (P = 8, R = 1), estatísticas de cor (b*, razão G/R, percentis de brilho para drusas).
6. **Classificador:** fusão **embedding congelado da CNN + features dos anéis → regressão logística/XGBoost**. Base pequena → nada de *fine-tuning* profundo.

---

## 7. Portão de qualidade

| Componente | Métrica | Custo no Pi |
|---|---|---|
| Nitidez | variância do Laplaciano normalizada pela média do FOV | < 5 ms |
| Ruído | estimador de Immerkær | < 5 ms |
| Exposição | % de pixels < 10 e > 245 no FOV | < 1 ms |
| Iluminação | razão desvio/média do L muito borrado | < 5 ms |
| **Brilho/reflexo** (novo) | área da máscara de *glare* na ROI | < 5 ms |
| **Conteúdo** (novo) | o disco/mácula esperado foi encontrado? | já calculado |
| Aprendido (QuickQual-MEME adaptado) | LR sobre embeddings do backbone | ~0 ms extra |

**Limiar:** calibrar os limiares nas bases públicas (as imagens graduáveis definem o que passa) e conferir que as degradações sintéticas (desfoque, escurecimento, ruído, reflexo) são reprovadas. Não usamos fotos do OIO para isso (sem aprovação do comitê de ética). O QuickQual caiu para ~0,74 de acurácia em base externa (DeepDRiD) — limiares de EyeQ não transferem direto.

---

## 8. Modelos e implantação no Pi 4 (2 GB)

- **Runtime:** `tflite-runtime` / `ai-edge-litert` com **XNNPACK e 4 threads** (reduz latência 2–3× em CPU A72).
- **Ordem de grandeza no Pi 4** (blogs, não revisado por pares — **medir no nosso Pi**): MobileNetV3-Small ~23 ms; EfficientNet-Lite0 67–136 ms; MobileNetV3-Large ~89 ms; MobileNetV2 FP32 ~90 ms e INT8 ~45 ms ([dev.to/tildalice](https://dev.to/tildalice/mobilenet-v3-vs-efficientnet-lite-pi-4-latency-benchmarks-14am); [Arm Learning Paths](https://learn.arm.com/courses/executorch-on-arm/optimize-image-classification/benchmark-pytorch-and-fp32-executorch-on-the-raspberry-pi/measure-the-runtime-change-on-target-hardware/)). Use `benchmark_model` no Pi.
- **Escolha:** **EfficientNet-B0 ou MobileNetV3-Large** em FP16 como primeira opção (Farah & Alkhatib 2026; queda < 2% em Shain & Daniel 2026). INT8 só depois, com conjunto de calibração representativo (imagens públicas com simulação OIO).
- **Observação:** EfficientNet com ativações *swish* quantiza pior em INT8 que MobileNet; se for para INT8, prefira **EfficientNet-Lite0** ou **MobileNetV3**.
- **Grad-CAM:** só sob demanda, a partir do modelo FP32 (padrão EdgeRetina), e rotulado como "auditoria", nunca como localização de lesão (Dice ≈ 0,13).

---

## 9. Plano de ablação (o que a equipe de pré-processamento deve entregar)

Fixar o resto (backbone congelado EfficientNet-B0, LR com `class_weight`), variar **só o pré-processamento**, e medir:

| Eixo | Variantes | Métrica principal |
|---|---|---|
| RD — realce | none · lab_clahe · graham · green_clahe | **AUROC cruzado** (treina APTOS → testa Messidor-2/IDRiD) |
| RD — resolução | 224 · 288 · 384 | AUROC + latência no Pi |
| RD — simulação OIO | sem · com aumento OIO | AUROC em imagens com recorte 30° + brilho sintético |
| Glaucoma — ROI | imagem inteira · ROI 2,5 DD · ROI 4 DD | AUROC (REFUGE/ORIGA/G1020) |
| DMRI — entrada | imagem inteira · recorte macular · recorte + features ETDRS | AUROC (ADAM/ODIR) |
| Todos | latência de pré-processamento por imagem (ms) | p50/p95 no Colab **e no Pi** |

O notebook implementa os experimentos de RD, glaucoma e DMRI com esse protocolo.

---

## 10. Fontes novas desta pesquisa (além dos 22 do levantamento)

- Hemelings et al. 2021 — glaucoma além do disco óptico: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8514536/
- Moris et al. — *coarse-to-fine* OD/OC: https://arxiv.org/pdf/2209.14383v2.pdf
- Rim-to-Disc vs Cup-to-Disc: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6506519/
- GlauNet / segmentação leve OD/OC (depthwise separable): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7842021/
- ADAM-2020 (relatório e visão geral): https://arxiv.org/pdf/2009.01548 · https://arxiv.org/pdf/2202.07983v3.pdf
- Triagem de drusas com protocolo AREDS (6.000 µm): https://pmc.ncbi.nlm.nih.gov/articles/PMC10264426
- Revisão ML/DL em DMRI: https://pmc.ncbi.nlm.nih.gov/articles/PMC11273790
- Segmentação de lesões DMRI em RGB: https://arxiv.org/html/2510.26778v1
- Fourier Domain Generalization em fundo de olho: https://arxiv.org/pdf/2309.09866
- CauDR (atalhos de cor/frequência em RD): https://arxiv.org/html/2309.15493v1
- SCR-Net — adaptação entre câmeras em RD: https://pubmed.ncbi.nlm.nih.gov/41274670/
- AdvBlur — generalização de domínio em RD: https://arxiv.org/html/2510.24000v1
- Seleção de quadros com CNN em vídeo de oftalmoscópio de smartphone: https://doaj.org/article/77e87009663747e3a3653565cce2b750
- Vídeo de oftalmoscopia indireta — filtragem de quadros e fotomontagem: https://www.ideals.illinois.edu/items/131896
- Detecção de brilho em oftalmoscópio de smartphone (Arclight): https://arxiv.org/pdf/1708.07977
- RD referível em imagens de celular via adaptador de lente indireta: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7718806/
- Comparação de sistemas de retinografia por smartphone com DL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7336606/
- Componentes-chave da ResNet-50 em RD (Graham vs CLAHE): https://arxiv.org/pdf/2110.14160
- Comparação de técnicas de pré-processamento em RD: https://researchsquare.com/article/rs-654484/v1
- CNNs de RD em dispositivos de borda com pouca memória: https://arxiv.org/pdf/2106.01739
- Benchmarks Pi 4 (não revisados): https://dev.to/tildalice/mobilenet-v3-vs-efficientnet-lite-pi-4-latency-benchmarks-14am · https://dev.to/tildalice/mobilenetv3-vs-efficientnet-lite-arm-cpu-latency-benchmark-4cn0
- Projeto OIO: https://hackaday.io/project/11943-open-indirect-ophthalmoscope · https://www.raspberrypi.com/news/ophthalmoscope-eyesight-india/

**Ressalva:** várias fontes novas foram lidas apenas em resumo/snippet (mesma convenção `[P]` da planilha). Conferir no PDF antes de usar esses números em decisões de produto ou em documentação técnica/regulatória.
