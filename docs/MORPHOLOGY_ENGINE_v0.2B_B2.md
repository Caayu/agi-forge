# Morphology Engine — v0.2B, etapa B2

Estado: **implementada, validada geometricamente e revisada visualmente por mim; aguardando revisão independente e a aprovação visual do responsável** (30/11/2026). Sem push, tag nem release. A B3/B4, as expressões e o NPC-01 não foram iniciados.

Código:
- [`morphology.py`](../src/agi_forge/character_lab/morphology.py): catálogo v1 congelado, bloco 0.2.0;
- [`backends/anny_morphology.py`](../src/agi_forge/character_lab/backends/anny_morphology.py): adaptador e resolução;
- `anny_backend.MorphologyTargets` e `body_dimensions`: deformação e escala;
- [`morphology_qc.py`](../src/agi_forge/character_lab/morphology_qc.py): integridade em execução;
- dados [`anny-bindings.v1.json`](../src/agi_forge/character_lab/data/morphology/anny-bindings.v1.json).

Ferramentas em [`tools/morphology/`](../tools/morphology) e resultados em [`artifacts/v0.2B/morphology/`](../artifacts/v0.2B/morphology).

## 1. Resumo

- **51 dos 65 controles validados** (significado, sinal, região, lado, faixa, integridade e combinações) e **14 reprovados explicitamente**, cada um com o motivo. O adaptador recusa qualquer pedido que toque um controle reprovado, uma direção não validada ou o catálogo-rascunho.
- **Deformação real**: os deltas são os próprios alvos MPFB2 (CC0) que o Anny usa, lidos do wheel e verificados por SHA-256 contra o manifesto de proveniência. Reproduzem os local changes do modelo com erro máximo de 2,4e-16 m (190 alvos, os dois sinais). O modelo de produção não muda (`local_changes="none"`, sem cache novo), e a neutralidade é exata.
- **Normalização de escala** (`anatomical_dimension.v1`): altura da cabeça (vértice–mento, vértices fixos 881/991) nos controles faciais e estatura nos corporais, medidas no corpo macro, em relação ao corpo de referência (30 anos, sexo 0,5; 235,9 mm e 1 829,8 mm).
- **Assimetria controlada**: bilaterais (esquerda = s + a, direita = s − a; 0,25 no rosto e 0,10 nos membros) e antissimétricos (alvos `asym-*`), com o **lado medido**, porque o MPFB2 não segue uma convenção única (`asym-brown-1-l` sobe a sobrancelha **direita**).
- **Integridade em execução**: qualquer geração com morfologia compara o resultado com o corpo macro. Pares novos pele/pele são proibidos; o contato pálpebra/globo tem um limite próprio; dobras e agulhas novas são proibidas e a área tem limites. Em falha: registro com o diagnóstico e nenhum GLB.
- **Corretivos da B1 sob morfologia**: 0 pares nas regiões-alvo e salto na fronteira da reserva dentro do envelope aceito (§7).
- **Personagens contrastantes renderizados no Blender** com enquadramento e luz idênticos (§8). A diversidade é perceptível, com ressalvas visuais listadas. A métrica geométrica **não** é usada como aprovação de diversidade visual.

## 2. Os quatro controles prioritários

Evidência: [`priority_controls.json`](../artifacts/v0.2B/morphology/priority_controls.json) (métricas em marcos fixos, três corpos) e a validação geral.

| Controle | O que se mediu | Decisão |
|---|---|---|
| `eyes.canthal_tilt` | `eye-corner1` atua no canto **externo** (x = 44 mm) e `eye-corner2` no **interno** (x = 19 mm). O rascunho (`corner2-up` sozinho) **inclinava o olho para baixo** (−2,0°) | **Validado** com `corner1-up` (+1) e `corner2-up` (−1): +2,8° / −3,4°. Faixa após combinações: +0,375 / −0,125. Os pares novos são só pálpebra/globo, dentro do limite |
| `eyes.depth` | Nenhum alvo MPFB2 move o globo ocular; os candidatos (`eye-push1/2`, `eye-bag`) movem só as pálpebras (≤ 0,5 mm), e pálpebras que recuam **expõem** mais o olho, o contrário de "fundo" | **Reprovado**. Precisa de translação do globo, ligada ao rig e à órbita (fora da B2) |
| `jaw.mandible_width` | `chin-bones-incr` desce e recua o ângulo mandibular (13,5 mm em Y), sem alargá-lo; `head-scale-horiz` alarga a cabeça inteira; `chin-width` só o mento | **Reprovado**: nenhum alvo alarga a mandíbula isoladamente |
| `adiposity.abdominal` | `stomach-pregnant-incr` só projeta a frente do baixo-ventre (35–44 mm; 0 nos flancos e nas costas); `measure-waist-circ-incr` aumenta as costas tanto quanto a frente; `torso-scale-depth-incr` mexe no tórax | **Reprovado**. `stomach-pregnant-incr` não foi usado em nenhum vínculo (decisão do responsável e teste) |

## 3. Validação dos vínculos

Ferramenta [`validate_bindings.py`](../tools/morphology/validate_bindings.py) (`agi-forge.binding-validation.v1`), relatório [`binding_validation.json`](../artifacts/v0.2B/morphology/binding_validation.json). Ela usa a mesma resolução da produção (`resolve_terms` mais `MorphologyTargets`). Para cada controle:

1. **Significado e sinal**: uma métrica anatômica explícita sobre marcos fixos (canto interno e externo, comissuras pela fronteira pele/cavidade do próprio Anny, nasion, pronasal, mento, vértice, regiões faciais pelo suporte das famílias de alvos), em +1 e −1, no corpo de referência e em um homem e uma mulher. O deslocamento precisa ir no sentido declarado por ≥ 0,3 mm (ou ≥ 0,5° no caso de ângulos).
2. **Região**: ≥ 80% da energia de deslocamento na parte permitida (cabeça, globos e partes da boca para controles de identidade; corpo sem cabeça para os demais; controles de comprimento podem transladar o resto).
3. **Lado**: um pedido só do lado esquerdo deve mover ≥ 95% da energia em +X. Nos antissimétricos, o arquivo cuja métrica dá positiva vira o "+".
4. **Faixa**: coeficientes 1 / 0,75 / 0,5 / 0,25 / 0,125 por sentido, em **20 corpos de teste** que incluem os menores e os maiores do domínio (fatores de escala de 0,76 a 1,25 na cabeça). Critérios:
   - nenhum par novo exato pele/pele ou pele/dentes/língua;
   - contato pálpebra/globo com aumento de profundidade por vértice ≤ 0,3 mm;
   - nenhuma dobra nova; nenhuma agulha nova (< 2°);
   - razão de área entre 0,25 e 4.
5. **Plausibilidade** (§4): limite de 10 mm por controle de identidade.
6. **Combinações por região**: todos os controles da região no extremo (todos +, todos −, alternados e alternados invertidos) nos 20 corpos. Quando falha, procura-se o controle cuja retirada resolve. Se houver um culpado único, só o extremo dele cai à metade; se não, a escala da região cai 0,75. Resultado:
   - nariz em 0,5625;
   - estrutura corporal em 0,75;
   - `nose.base_width` (−) caiu para 0,125, `eyes.canthal_tilt` para +0,375 / −0,125 e `ears.lobe_size` (+) para 0,5;
   - as demais regiões ficaram em 1.

**Reprovados (14)**:

| Controle | Motivo |
|---|---|
| `eyes.depth`, `jaw.mandible_width`, `adiposity.abdominal` | §2 |
| `craniofacial.head_width`, `craniofacial.head_height` | dobras novas, e pares pele/pele no corpo mínimo, mesmo em 0,125 |
| `eyes.spacing`, `eyes.vertical_position` | movem o globo sob a pálpebra fixa: a pele entra de 0,35 a 0,9 mm no globo, mesmo em 0,125 |
| `lips.mouth_width` | pares pele/pele nas comissuras em 0,125 |
| `frame.foot_size` | pares entre os dedos em 0,125 |
| `frame.upper_arm_length`, `frame.forearm_length` | deformam a pele em 13–15 mm, mas os centros articulares quase não se movem (< 0,1 mm): não alongam o segmento |
| `nose.bridge_width` | efeito abaixo do limiar no corpo feminino |
| `asymmetry.mouth_tilt` | `asym-mouth-1` inclina de fato (±4,1 mm), mas cria pares pele/pele em todos os coeficientes |
| `asymmetry.jaw_deviation` | o desvio do centróide da mandíbula (0,28 mm) fica abaixo do limiar |

**Direções únicas** (a outra é recusada):
- só para mais: `brow.height`, `forehead.temple_width`, `cheeks.malar_volume`, `chin.projection`, `ears.size`, `ears.protrusion`, `nose.dorsum_convexity`, `nose.alar_flare`, `nose.length`, `lips.philtrum_depth`, `frame.pelvis_width`;
- só para menos: `lips.upper_volume`, `lips.lower_volume` (**lábios mais cheios criam pares pele/pele**), `jaw.prognathism`, `cheeks.zygomatic_prominence`, `adiposity.gluteofemoral`.

## 4. Decisões de política (sujeitas à revisão)

1. **Contato pálpebra/globo (classe CL-B05)**: o contato já existe em todos os corpos (288–350 pares por olho) e segue em investigação. Os pares novos entre pele e globo são julgados pelo **aumento da profundidade da pele dentro da esfera do globo** (≤ 0,3 mm por vértice), não pela contagem. Os pares pele/pele continuam com tolerância zero. Sem essa regra, todo controle de olho e de sobrancelha seria reprovado; com ela, os sentidos que **fecham** o olho ou **baixam** a sobrancelha, que empurram a pálpebra para dentro do globo (até 2,5 mm), continuam recusados ou limitados.
2. **Limite de plausibilidade de 10 mm** (escolha artística provisória): na revisão no Blender da primeira coleção, extremos geometricamente válidos produziram formas implausíveis, como um crânio em cone (`forehead.height` +1 = 38 mm), uma prateleira supraorbital (`brow.ridge_projection` +1 = 16 mm) e um vinco na testa. Dez controles foram reduzidos (ex.: `forehead.height` +0,263 / −0,458, `craniofacial.occiput_depth` +0,335 / −0,368, `brow.ridge_projection` +0,609).
3. **Cobertura dos corpos de teste**: a primeira validação, com 10 corpos, deixou passar um extremo (lábio superior fino) que dobra a malha num homem de 35 anos. A rodada final usa 20 corpos, e a verificação em execução continua sendo a garantia final, porque nenhuma amostra cobre todo o domínio.
4. **Antissimétricos**: o valor ±1 corresponde ao extremo validado, mas o contrato limita |a| a 0,25. Na prática, o desvio máximo do nariz é cerca de 1 mm e a diferença de altura entre as sobrancelhas cerca de 1,7 mm.

## 5. Normalização e estatura

O fator de escala de cada controle é `D(corpo)/D(referência)`. Assim, um mesmo pedido tem deslocamento proporcional ao tamanho da cabeça, o que está testado (razão de deslocamentos igual à razão de alturas de cabeça, ±2%). Os controles `frame.*` de comprimento mudam a estatura. Somados a uma altura macro extrema, podem tirar o corpo da faixa do QC geométrico preexistente (1,4–2,2 m), e a geração falha explicitamente: três personagens da primeira coleção caíram nisso e foram reautorados. Compensar a estatura é tarefa da B3, com objetivo antropométrico.

## 6. Contrato e compatibilidade

- Catálogo `agi-forge.morphology-catalog.v1` **congelado**, com os mesmos 65 nomes; o rascunho `v1-draft.1` continua legível e nunca é realizável. O bloco de morfologia sobe para **0.2.0** (0.1.0 = rascunho), com o par versão/catálogo verificado. O schema 0.3.0 teve as enumerações estendidas de forma aditiva.
- Os limites validados são **por backend** (dados de vínculo); `ControlDef.validated_range` continua `None` no domínio. Mudaram de significado, antes do congelamento: `brow.angle` passou a ter peso −1 (o alvo "angle-up" baixa o canto externo) e `eyes.upper_lid_fold` passou a significar "sulco palpebral mais alto".
- Specs 0.1.0/0.2.0, goldens e registros históricos não mudaram. Uma spec 0.3.0 com morfologia neutra continua com a geometria do golden (testado). O registro 0.3.0 ganha `morphology.realization` (dimensões, fatores, hash dos dados, integridade) e o QC `morphology_integrity`; os coeficientes do backend ficam em `backend.resolved_parameters`.

## 7. Corretivos da B1 sob morfologia não neutra

[`correctives_with_morphology.py`](../tools/morphology/correctives_with_morphology.py), resultado em [`correctives_with_morphology.json`](../artifacts/v0.2B/morphology/correctives_with_morphology.json). Casos testados:
- presets da região da boca (todos +, todos −, alternados) nos dois corpos fixados do CL-B03 e num subconjunto da grade labial r2;
- presets dos membros inferiores mais assimetria de canela e perna num subconjunto da grade dos dedos r2, incluindo a zona da reserva.

| | Boca (90 casos) | Dedos (144 casos) |
|---|---|---|
| Recusados pelo adaptador | 0 | 0 |
| Pares finais nas regiões-alvo | **0** | **0** |
| Falhas de integridade morfológica | 0 | 0 |
| Reserva | labial 0; dos dedos 12 (corpos femininos baixos da grade labial) | dos dedos 20 |
| Deslocamento acumulado máx. (campo + reserva) | 0,74 mm | 0,74 mm |

Fronteira da reserva dos dedos com morfologia (idade 42, altura 0,05, sexo de 0,45 a 0,81, bissecção a 1e-4): saltos de **0,15 e 0,22 mm** com membros inferiores todos +, todos − ou assimétricos, **dentro do envelope da B1** (0,15–0,28 mm). A dívida não aumentou e não surgiram interseções nem falhas; não foi preciso um r3. Execução: 1 083 s.

Achado sobre a dívida da B1: nos corpos em que a reserva dos dedos atua, ela comprime triângulos entre os dedos a 22–24% da área original. Por isso o QC de integridade avalia a qualidade da malha na morfologia antes dos corretivos e avalia os pares novos na malha final (um par criado pela morfologia e resolvido pelo corretivo não é falha).

## 8. Evidências visuais (Blender)

As folhas foram feitas com `tools/blender/run_inspection.py --collection`, que usa Workbench com a mesma luz de estúdio e a mesma cor, câmera ortográfica fixa (janela de 2,1 m, ou 2,4 m para as pessoas) e rosto com janela de 0,34 m a partir do topo da cabeça.

- [`faces_front.jpg`](../artifacts/v0.2B/morphology/blender/faces_front.jpg), [`faces_three_quarter.jpg`](../artifacts/v0.2B/morphology/blender/faces_three_quarter.jpg), [`faces_side.jpg`](../artifacts/v0.2B/morphology/blender/faces_side.jpg): **sete rostos no mesmo corpo**, masculino e feminino de 35 anos (neutro, longo-angular, curto-redondo, agudo-arrebitado, arcada pesada, estreito-delicado, assimétrico).
- [`people_bodies.jpg`](../artifacts/v0.2B/morphology/blender/people_bodies.jpg), [`people_faces.jpg`](../artifacts/v0.2B/morphology/blender/people_faces.jpg): oito pessoas contrastantes (sexo, idade, porte e morfologia).
- [`atlas/`](../artifacts/v0.2B/morphology/atlas): **cada controle facial validado sozinho** no extremo −/0/+ no mesmo corpo, uma folha por região, para a validação anatômica direcionada.
- GLBs e registros dos 22 personagens em `artifacts/v0.2B/morphology/characters/`: Khronos 2.0.0-dev.3.10 com 0 erros e 0 avisos em todos (a mesma nota informativa `TEXCOORD_0` dos assets anteriores). As specs estão em `specs/characters/v0.2B/morphology/`.

**Minha leitura visual** (não substitui a sua):
- **Diversidade perceptível**: rosto longo contra curto e largo, arcada pesada contra estreito-delicado, testa e mento, orelhas, nariz convexo. Corpos claramente distintos.
- **Ressalvas**:
  - (a) `short-round` mostra um vinco horizontal no alto da testa, efeito da combinação de testa baixa com os demais controles;
  - (b) `muscle.shoulder_arm` +1 cria uma transição abrupta na altura do cotovelo (`cl-p01`);
  - (c) `sharp-upturned` e `asymmetric` ficam perto do neutro: nariz e olhos têm amplitude pequena depois das reduções;
  - (d) lábios: só "mais finos" é realizável;
  - (e) o detalhe fino (pele, rugas) não existe nesta malha (13 718 vértices) e é tarefa da aparência.

**Métrica geométrica** (distância de forma da cabeça, Procrustes, mm):

| Conjunto | Média | Mínimo |
|---|---|---|
| Rostos no mesmo corpo masculino | 3,73 | 1,16 |
| Rostos no mesmo corpo feminino | 3,37 | 1,04 |
| Pessoas contrastantes | 4,43 | 2,24 |

O critério geométrico aprovado (coleção ≥ 10, média ≥ 3,0, mínimo ≥ 1,5) é da coleção de referência da B4. Este conjunto autoral tem 7 rostos por corpo e **não atinge o mínimo** (o par mais próximo é o neutro contra o assimétrico). A métrica não prova diversidade visual.

## 9. Performance

[`performance.json`](../artifacts/v0.2B/morphology/performance.json): mesmo processo, modelo e dados aquecidos, mediana de 5 execuções alternadas, máquina sem outras tarefas; pedido de morfologia com 8 controles (rosto e corpo).

| Corpo | v0.2A | B1 (corretivos) | B2 (corretivos + morfologia) | Aplicar deltas | Integridade |
|---|---|---|---|---|---|
| cl-b02 | 1,80 s | 2,36 s (1,31×) | 2,42 s (**1,35×**) | 0,6 ms | 0,067 s |
| cl-b04 | 1,88 s | 2,28 s (1,22×) | 2,32 s (**1,23×**) | 0,6 ms | 0,060 s |
| cl-b05 | 1,89 s | 2,37 s (1,26×) | 2,41 s (**1,28×**) | 0,5 ms | 0,057 s |

**Dentro da meta de 1,5×.** A primeira medição da B2 deu 1,88–2,15×, uma regressão real causada pela integridade (1,1–1,4 s, que repetia a detecção exata de interseções). Correção: a integridade reaproveita os pares da malha final que o `anatomy_qc` consultivo já calcula em toda geração, e só os pares que envolvem um triângulo movido são retestados exatamente no corpo macro. Em 21 personagens e num caso de falha forçada, o resultado é **idêntico** ao do caminho anterior (21/21; 74 pares pele/pele nos dois), e o custo caiu de 1,04 s para 0,068 s por personagem. Uma medição intermediária teve um corpo fora do padrão por ruído da máquina (forward de 0,30 s, contra 0,01 s); repetida, deu os números acima.

## 10. Limitações e pendências

- 14 controles reprovados (§3). Lábios cheios, largura da boca, posição e espaçamento dos olhos, largura da mandíbula, profundidade dos olhos, tamanho do pé, comprimento do braço e adiposidade abdominal não existem nesta versão.
- O limite de 10 mm, a regra pálpebra/globo e as reduções por combinação são **escolhas provisórias** que aguardam a sua aprovação visual.
- As combinações entre regiões não são testadas de forma exaustiva; a verificação em execução recusa casos ruins (aconteceu com 2 rostos e 3 pessoas da primeira coleção).
- A métrica de cada controle é um indicador geométrico com marcos de vértice, não antropometria de pessoas.
- A dívida da B1 (salto ≤ 0,28 mm na zona da reserva) continua, e a reserva comprime triângulos entre os dedos (§7).
- Licença: os alvos MPFB2 são CC0 (hash conferido contra a proveniência). Os assets continuam derivados dos tensores NAVER, de licença inferida, e não há autorização comercial.
