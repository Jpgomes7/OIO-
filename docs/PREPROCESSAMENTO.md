# Pré-processamentos e justificativas

A foto passa por 4 etapas, nesta ordem:

```
Foto da câmera → [1] Correção da câmera → [2] Portão de qualidade → [3] Padronização → [4] Ramo da doença (RD | Glaucoma | DMRI)
```

---

## 1. Correção da câmera (vale para todas as doenças)

| Pré-processamento | O que faz | Por que foi usado |
|---|---|---|
| **Rajada + seleção do quadro mais nítido** | Tira várias fotos seguidas e mede a nitidez de cada uma (variância do Laplaciano). Fica com as 3 melhores. | O foco do OIO é manual e o olho do paciente se mexe. Escolher o melhor quadro é mais barato que corrigir uma foto borrada. |
| **Média alinhada dos quadros** | Alinha as 3 fotos (correlação de fase) e tira a média. | O sensor é barato e ruidoso. A média reduz o ruído sem apagar detalhes. É melhor que qualquer filtro de suavização, que borraria as microlesões. |
| **Desinversão** | Gira a imagem 180°. | A lente de 20D forma a imagem de cabeça para baixo e espelhada. Sem isso, o sistema erra o lado do disco e da mácula. |
| **Correção de distorção radial** | Calibra a óptica uma vez com fotos de um tabuleiro de xadrez e "desentorta" a imagem. | O projeto OIO relata distorção causada pela lente 20D + M12. Distorção muda o formato do disco e atrapalha a medida de escavação/disco. |
| **Correção de campo plano (flat-field)** | Divide a foto por uma foto de um alvo branco tirada com o mesmo aparelho. | Remove o escurecimento das bordas (vinheta) e as manchas fixas de poeira na lente, que a IA poderia confundir com lesão. |
| **Máscara de reflexo (glare)** | Marca os pixels quase brancos e sem cor. Essa área é preenchida (*inpainting*) e medida. | O reflexo central é o principal artefato do OIO. No teste, ele **enganou o localizador de disco**, que achou que o reflexo era o disco. Com a máscara, acertou. |

---

## 2. Portão de qualidade

| Medida | O que detecta | Por que foi usada |
|---|---|---|
| **Nitidez relativa** (Laplaciano ÷ brilho) | Foto fora de foco | Desfoque apaga microaneurismas. É a falha de captura mais comum. |
| **Ruído (Immerkær)** | Foto granulada | Ruído pode ser confundido com lesões pequenas. |
| **Exposição** (% escuro / % estourado) | Foto escura ou clara demais | Nas áreas sem informação, a IA chuta. |
| **Iluminação desigual** | Um lado claro e o outro escuro | Sombra da pálpebra ou desalinhamento da luz. |
| **Área de reflexo** | Reflexo cobrindo a retina | Se o reflexo cobre a região clínica, não adianta corrigir: é preciso tirar outra foto. |

**Por que existe:** foto ruim é a maior fonte de falso positivo em campo. Os estudos mostram que IA em câmera portátil rejeita o dobro de fotos. Barrar antes e pedir nova captura na hora, com o paciente ainda presente, é mais seguro do que tentar consertar depois.

---

## 3. Padronização (base comum dos 3 ramos)

| Pré-processamento | O que faz | Por que foi usado |
|---|---|---|
| **Máscara do campo de visão (FOV)** | Separa o círculo da retina do fundo preto. | Os outros passos só devem atuar dentro da retina. |
| **Recorte + padding quadrado** | Corta o excesso de preto e completa até ficar quadrado, sem esticar. | Cada câmera tem um enquadramento diferente. Assim a retina fica sempre do mesmo tamanho e sem deformação. |
| **Extensão da borda (EDT)** | Preenche o fundo preto com a cor do pixel de retina mais próximo, aplica o realce e depois recoloca o preto. | Sem isso, o realce de contraste cria um anel claro artificial (halo) na borda da retina, que a IA pode aprender como se fosse sinal. |
| **Redimensionamento com unidade anatômica (DD)** | Mede as distâncias em "diâmetros de disco" (DD ≈ 1,8 mm), não em pixels. | O OIO vê ~30° de retina e as bases públicas ~45°. Medindo em DD, os recortes têm o mesmo tamanho anatômico em qualquer câmera. |

---

## 4. Pré-processamento específico por doença

**Ideia central:** cada doença fica num lugar diferente da retina e tem uma "assinatura" diferente. Usar um único pré-processamento para todas prejudica pelo menos uma delas.

### 4.1 Retinopatia Diabética: a retina inteira

| Pré-processamento | Por que foi usado |
|---|---|
| **Retina inteira** (sem recorte de região) | As lesões (microaneurismas, hemorragias, exsudatos) ficam espalhadas pela retina toda. Recortar uma região faria perder lesões. |
| **CLAHE só no canal L do espaço LAB** (clip 2,0, blocos 8×8, mistura de 70%) | Aumenta o contraste local, o que destaca os pontinhos vermelhos e amarelos mesmo com iluminação irregular, **sem alterar a cor**. A cor diferencia hemorragia (vermelha) de exsudato (amarelo). A mistura de 70% evita exagerar o ruído. |
| **Por que não Ben Graham como padrão** (`4·(I − blur) + 128`) | Ele normaliza a iluminação, mas tira a cor natural e amplifica o ruído, o que pesa numa câmera barata. **Não foi descartado:** está na comparação. |
| **Por que não o filtro Frangi (vasos)** | É caro demais para a CPU do Raspberry Pi. Quando for preciso um mapa de vasos, usamos o *black top-hat* no canal verde, que é muito mais leve. |
| **Variantes comparadas no notebook** | sem realce · LAB-CLAHE · Ben Graham · canal verde + CLAHE · LAB-CLAHE + Graham suave. A escolha final é a que tiver **melhor resultado em bases externas e em fotos que simulam o OIO**, e não a que for melhor na mesma base do treino. |

### 4.2 Glaucoma: o disco óptico

| Pré-processamento | Por que foi usado |
|---|---|
| **Localização automática do disco** (região mais brilhante + convergência dos vasos, ignorando o reflexo) | Todo o resto depende de saber onde está o disco. O método é clássico, leve (milissegundos) e validado contra as marcações de especialistas do IDRiD. |
| **Recorte de 2,5 DD em volta do disco** → segmentação | Na foto inteira reduzida, o disco ocupa menos de 8% da imagem e a borda da escavação some. O recorte concentra toda a resolução no disco, o que permite medir a **razão escavação/disco vertical (VCDR)**, que é a mesma medida usada pelo oftalmologista. |
| **Recorte de 4 DD** → classificação | Estudos mostram que a região **em volta** do disco (camada de fibras nervosas) também tem sinal de glaucoma. Um recorte apertado demais jogaria isso fora. |
| **CLAHE suave no L** (clip 1,5) | O disco já é a parte mais clara da imagem. Um realce forte saturaria e apagaria a borda da escavação. |
| **Canais R e G** | O vermelho delimita bem a borda externa do disco e o verde destaca a escavação pálida. Esses canais são usados na medida analítica de base; a rede de segmentação recebe os 3 canais. |

### 4.3 DMRI: a mácula

| Pré-processamento | Por que foi usado |
|---|---|
| **Localização da fóvea a partir do disco** (~2,5 DD para o lado, levemente abaixo, refinada pelo ponto mais escuro) | A DMRI acontece na mácula, e a anatomia diz onde ela fica em relação ao disco. Se o disco não aparecer, o sistema usa o centro da foto. |
| **Recorte macular de 3,5 DD** | Concentra a resolução onde a doença está. Bordas e o resto da retina só acrescentam ruído. |
| **Normalização de cor em LAB** (em vez de CLAHE forte) | O sinal da DMRI são as **drusas amareladas**. Um realce agressivo distorce justamente essa cor. A normalização deixa todas as câmeras com a mesma "temperatura de cor" e preserva o amarelo. |
| **3 anéis da grade ETDRS** (centro, interno, externo) | É a divisão clínica padrão da mácula. Dividir em anéis mostra **onde** está a alteração e deixa o resultado explicável. |
| **60 medidas de textura e cor** (GLCM, LBP, cor, por anel) | As bases de DMRI são pequenas (~400 imagens rotuladas). Com pouca imagem, uma rede grande decora em vez de aprender. Medidas de textura são estáveis, rodam no Pi em milissegundos e podem ser combinadas com a rede. |

---

## 5. Simulação do OIO no treino (aumento de dados)

| Transformação | Imita o quê | Por que foi usada |
|---|---|---|
| Recorte para campo de ~30° | O campo estreito do OIO | As bases públicas têm 45°. Sem isso, a IA nunca vê uma foto com o enquadramento do nosso aparelho. |
| Distorção radial sintética | A lente 20D + M12 | A distorção que sobra mesmo depois da calibração. |
| Reflexo central sintético | O reflexo da lente | Ensina a IA a ignorar o reflexo. |
| Desfoque, ruído, compressão JPEG | Foco manual e sensor barato | Robustez a fotos imperfeitas que ainda passam no portão de qualidade. |
| Variação de cor e gama | LED diferente do flash de retinógrafo | Evita que a IA associe cor/saturação ao grau da doença, um atalho que já foi documentado na literatura. |
| **FDA (Fourier Domain Adaptation)** | O "estilo" exato da nossa câmera | Com 20–50 fotos reais do OIO, o estilo da nossa câmera é transferido para milhares de imagens públicas. |

**Por que existe:** ainda não temos milhares de fotos do nosso aparelho com diagnóstico. Então as bases públicas são aproximadas da realidade do OIO na hora do treino.

---

## 6. Síntese para falar (1 minuto)

> "O pré-processamento tem quatro camadas. **Primeiro**, corrigimos os defeitos físicos da nossa câmera: imagem invertida, distorção, poeira, reflexo e ruído. **Segundo**, um portão de qualidade barra a foto ruim e pede uma nova na hora. **Terceiro**, padronizamos a imagem em unidades anatômicas, para que qualquer câmera fique comparável. **Quarto**, cada doença tem o seu ramo, porque cada uma está num lugar diferente da retina:
> - **Retinopatia:** a retina inteira, com contraste aumentado só no brilho, para não perder a cor das lesões.
> - **Glaucoma:** recorte do disco óptico para medir a escavação, o mesmo número que o oftalmologista usa.
> - **DMRI:** recorte da mácula com a cor preservada e medidas de textura por anel, porque as bases são pequenas.
>
> E no treino, simulamos as fotos do nosso aparelho, para que a IA aprenda com o tipo de imagem que ela vai receber de verdade."
