# Investigação — Character Lab v0.2B (Morphology Engine)

Estado: **investigação concluída, implementação não iniciada** (30/11/2026). Nada nesta etapa altera `generate()`, specs, registros, GLBs, goldens ou o `xfail` estrito do CL-B03. A v0.2A continua byte a byte igual. Sem push e sem tag.

Os números deste documento vêm de duas sondagens reproduzíveis, executadas uma vez neste ambiente (Windows 11 x86_64, anny 0.6.2, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1):

| Sondagem | Saída versionada | Tempo registrado |
|---|---|---|
| [`tools/probes/defect_correctives.py`](../tools/probes/defect_correctives.py) | [`defect_correctives.json`](../artifacts/v0.2B/analysis/defect_correctives.json), [toes](../artifacts/v0.2B/analysis/cl-b04_toes_corrective.png), [lábios](../artifacts/v0.2B/analysis/cl-b03_lips_corrective.png) | 64,3 s |
| [`tools/probes/morphology_capacity.py`](../tools/probes/morphology_capacity.py) | [`morphology_capacity.json`](../artifacts/v0.2B/analysis/morphology_capacity.json), [rostos](../artifacts/v0.2B/analysis/face_capacity.png), [mesma antropometria](../artifacts/v0.2B/analysis/same_anthropometry.png) | 176,0 s |

Funções comuns em [`tools/probes/morph_probe_lib.py`](../tools/probes/morph_probe_lib.py). O modelo de sondagem é o Anny 0.6.2 com o rig e a topologia de produção (`anny`/`anny`), mais todos os local changes e quatro ações faciais (`jawOpen`, `mouthSmileLeft/Right`, `eyeBlinkLeft`), usadas só para testar a boca. Com esses coeficientes em zero, a geometria de repouso é **bit a bit igual** à de produção (verificado e gravado pelas duas sondagens).

```powershell
uv run python tools/probes/defect_correctives.py out/v02b-probe
```

```powershell
uv run python tools/probes/morphology_capacity.py out/v02b-probe
```

---

## 1. Resumo das conclusões

1. **O Anny tem controles suficientes para uma primeira Morphology Engine** sem novos dados nem dependências: 256 local changes aditivos (129 faciais), 31 pares de alvos de assimetria `asym` (CC0, presentes no wheel mas não expostos pela API) e controle esquerda/direita independente em 65 pares de rótulos. Seis presets autorais num **único corpo** produzem rostos tão distintos entre si (2,54 mm RMS de forma, em média) quanto os seis personagens da v0.1B, que têm corpos, sexos e idades diferentes (2,73 mm), sem nenhuma interseção nova.
2. **Esses controles não são anatomia.** São deltas de superfície autorais do MakeHuman: absolutos (o mesmo deslocamento em milímetros em qualquer corpo, medido exatamente igual em três corpos), com nomes às vezes enganosos (`nose-hump-incr+` e `nose-trans-up−` têm cosseno 0,98), sem esqueleto craniofacial e sem conhecimento de tecido. A engine precisa de uma camada semântica com limites validados, normalização de escala e QC, não de acesso direto aos rótulos.
3. **CL-B04 (dedos) tem causa identificada e correção local validada.** É um defeito dos dados do modelo-base: os alvos femininos colocam o 5º dedo 0,27 mm dentro do 4º, e a interpolação linear entre os alvos masculino e feminino aprofunda a penetração até 0,78 mm em `sex_morph` ≈ 0,5. Não é topológico (o corpo masculino, com a mesma topologia, tem folga de 0,87 mm) e não depende de músculo nem de peso. Um corretivo de duas bases, guiado pelo próprio peso feminino do Anny, zera os 14 corpos de validação, com deslocamento ≤ 0,46 mm, e deixa os corpos masculinos bit a bit iguais.
4. **CL-B03 (comissuras) também tem correção local validada, e uma hipótese do backlog foi refutada.** A interseção é um contato pele/pele de repouso, com profundidade ≤ 0,36 mm, nas comissuras (x = ±13,4 mm). Ela **some** com `jawOpen` ≥ 0,25 em todos os corpos testados; não "aparece com a boca aberta". O sorriso das Face Units cria 80 a 138 pares em **todos** os corpos, inclusive nos que não têm CL-B03: isso é um problema do conjunto de expressões (v0.6), não do CL-B03. Um corretivo de duas bases (≤ 0,33 mm) zera os 23 corpos de validação, entre eles os dois corpos fixados da regressão negativa.
5. **Diversidade e precisão antropométrica podem coexistir.** Com as 26 medidas B2A presas à tolerância, uma intenção morfológica (musculatura superior ou redistribuição de gordura) sobrevive com 2,9 a 7,7 mm RMS de mudança de forma nos quatro casos testados. Mas a compensação de norma mínima escolhe regiões arbitrárias (panturrilhas, busto) e, num caso, só convergiu abandonando parte da intenção. **A compensação precisa de conjuntos anatômicos definidos**, não de espaço nulo livre.
6. **Limitações do modelo que nenhum controle resolve**: sem estrutura óssea craniofacial (ângulo goníaco, arco zigomático e espessura de tecido mole não são parâmetros); 13 718 vértices, com 4 128 na cabeça (o nível de detalhe "Starfield" exige mapas de detalhe ou malha mais densa, fora da v0.2B); os eixos macro "race" mudam o corpo inteiro (22 a 121 tolerâncias de B2A) e carregam semântica étnica (permanecem fixos em 1/3).

---

## 2. Capacidade real do modelo

### 2.1 Como o Anny produz a forma (código lido: `anny/models/phenotype.py`, `full_model.py`, `model_data.py`)

```
V(b, c, f) = T + Σ_k w_k(b) · B_k + Σ_j (c_j⁺ · L_j⁺ + c_j⁻ · L_j⁻) + Σ_a f_a · F_a
```

- `w_k(b)`: produto dos pesos de interpolação linear de cada fenótipo (idade, sexo, músculo, peso, altura, proporções e, fixos em produção, `race`, `cupsize`, `firmness`). Com os demais controles fixos, a geometria é **exatamente afim** em cada fenótipo (afinidade em `sex_morph` medida antes do aterramento: desvio de 2,2e-16 m).
- `L_j±`: os 256 local changes, cada um um par de alvos MakeHuman (`c > 0` aplica o alvo positivo; `c < 0`, o oposto). São **deltas fixos**: o mesmo vetor em qualquer corpo (desvio 0,0 m entre o homem de 30 anos, `cl-b05` e `cl-b02` para três rótulos testados).
- `F_a`: as 52 ações faciais das Face Units (estilo ARKit), CC0.
- As juntas também são combinações lineares (`bone_heads_blendshapes`, 652 linhas): um local change move o esqueleto de forma coerente (ex.: `l-upperarm-scale-vert-incr` = 1 move cabeças de osso em 1,6 mm). Isso importa para a v0.5 (rig).
- O mapeamento de um arquivo `.target.gz` do MPFB2 para a topologia `anny` (índices via `base_mesh_vertex_indices`, decímetros → metros, eixos do MakeHuman = eixos glTF) foi verificado contra as próprias blendshapes do modelo: diferença máxima de 1,2e-16 m em cinco rótulos.

### 2.2 O que cada família de controles alcança

Distância de forma da cabeça = RMS residual após Procrustes de similaridade (translação, rotação e escala removidas) nos 4 128 vértices cujo osso dominante é `head`.

| Controle (extremos) | Forma da cabeça (mm RMS) | Escala da cabeça | Observação |
|---|---|---|---|
| `sex_morph` 0 → 1 | 4,02 | 0,90 | a maior variação facial dos macros |
| `age_years` 18 → 90 | 0,99 | 1,00 | envelhecimento facial quase nulo (CL-B02) |
| `muscle` 0 → 1 | 1,01 | 1,00 | |
| `weight` 0 → 1 | 0,46 | 1,00 | rosto praticamente não engorda |
| `height` 0 → 1 | 1,00 | 1,45 | estatura × 1,81: cabeça ∝ estatura^0,63 (subisométrico; referência populacional não verificada) |
| `proportions` 0 → 1 | 0,001 | 1,00 | não toca o rosto |
| "race" (cada canto × mistura 1/3) | 1,95–3,27 | 0,99–1,02 | mas muda 22 a 121 tolerâncias de B2A (corpo inteiro) |
| Seis rostos v0.1B, par a par | 0,13–4,22 (média 2,73) | | explica o CL-B01 |
| 129 local changes faciais a ±1 | 0,09–7,63 (mediana 0,63) | | deslocamento máx. mediano 6,1 mm |
| Seis presets autorais **no mesmo corpo**, par a par | 1,49–3,80 (média 2,54) | | 0 interseções novas em todos |

Base facial: os 258 vetores unilaterais (129 rótulos × 2 sinais) têm posto 247; 6, 10 e 32 componentes explicam 90 %, 95 % e 99 % da energia (dominada pelos rótulos de escala da cabeça). Há quase duplicatas: `nose-scale-vert-incr` × `nose-base-up` (|cos| 0,96) e `nose-trans-up` × `nose-hump-incr` (0,98). A semântica dos rótulos não pode ser tomada pelo nome.

Cobertura por região (rótulos): nariz 21, boca 22, olhos 32 (16 por lado), orelhas 22 (11 por lado), queixo/mandíbula 7, maçãs do rosto 8 (4 por lado), testa 4, sobrancelhas 3, cabeça 10. Corpo: `measure-*` 20 (modificadores de medida do MakeHuman), tronco 9, quadril 7, abdômen 4, glúteos 1, pelve 1, braços 22, pernas 24, mãos 10, pés 14, pescoço 8, mamas 4.

### 2.3 Acoplamento com o B2A da v0.2A

Variação das 26 medidas por local change a ±0,5, em tolerâncias (`b2a_coupling` no JSON):

| Corpo | Neutros (< 0,1) | Fracos (0,1–1) | Acoplados (≥ 1) |
|---|---|---|---|
| cl-b01 (masc.) | 97 | 37 | 122 |
| cl-b02 (fem.) | 98 | 37 | 121 |

- **Rosto**: dos 119 rótulos faciais fora de `head-*`, só três passam de 1 tolerância: `forehead-scale-vert-incr` (18,9, estatura), `forehead-nubian-incr` (17,3, estatura) e `chin-height-incr` (1,6, área). Os rótulos `head-*` movem a estatura (ex.: `head-scale-vert-incr` 11,6). Todos os presets faciais ficaram abaixo de 1,8 tolerância, exceto o rosto longo (15,2, por causa da testa).
- **Corpo**: praticamente todo rótulo corporal muda volume, área ou circunferências (só os de mamilo são neutros). Gordura e músculo regionais passam de 1 tolerância a ±0,5 (ex.: `torso-muscle-pectoral-incr` 6,4 em volume).
- **Lacuna do B2A v1**: não há circunferência de braço, tórax, pescoço ou cabeça, nem medidas faciais. Nessas regiões a morfologia é "livre" em relação ao contrato da v0.2A, o que é conveniente para diversidade e ruim para controle. Além disso, as juntas do B2A são regredidas da superfície (COCO): `torso-muscle-pectoral-incr` = 1 desloca `shoulder_joint_breadth` em 0,58 tolerância. O B2A mistura tecido mole e esqueleto.

### 2.4 Mesma antropometria, morfologia diferente

`same_anthropometry` no JSON e [figura](../artifacts/v0.2B/analysis/same_anthropometry.png). A intenção é aplicada em coeficientes unilaterais. A compensação é um passo de mínimos quadrados com limites (BVLS) sobre 238 colunas de local changes corporais: ela mantém os coeficientes perto da intenção e leva as 26 medidas de volta à tolerância, com peso crescente nos resíduos, Gauss-Newton e atualização de Broyden. Controles macro, idade e sexo ficam inalterados.

| Corpo e intenção | Só a intenção (máx., tol.) | Compensado (máx., tol.) | Forma restante (RMS / máx.) | Compensadores | Avaliações |
|---|---|---|---|---|---|
| b02 · musculatura superior | 23,0 (volume) | 0,36 | 3,1 / 16,9 mm | 67 | 245 |
| b02 · gordura abdominal → glúteo-femoral | 47,6 | 0,16 | 3,0 / 13,9 mm | 45 | 247 |
| b03 · musculatura superior | 31,4 | 0,32 | 7,7 / 27,7 mm | 20 | 246 |
| b03 · gordura abdominal → glúteo-femoral | 54,1 | 0,03 | 3,7 / 18,6 mm | 67 | 250 |

Nenhum caso acrescentou interseções corpo-corpo. O que se aprende:

- **A identidade antropométrica não fixa a forma.** Há milímetros a centímetros de liberdade com as 26 medidas dentro da tolerância. Isso é o mecanismo de "variações dentro de uma mesma identidade".
- **Volume e área globais dominam** (tolerância de 0,1 L): mais músculo obriga a retirar volume em outro lugar, o que é anatomicamente correto (recomposição corporal).
- **A compensação livre não é anatomia.** A norma mínima retirou volume das panturrilhas e do busto em `measure-*`; no b03 · musculatura, a convergência veio com `upperarm-shoulder-muscle` e `lowerarm-muscle` zerados e o peitoral em 1,0, ou seja, a intenção foi distorcida. Na engine, a intenção é restrição forte e os compensadores são um conjunto anatômico declarado (ex.: gordura subcutânea regional), nunca "qualquer rótulo".

### 2.5 Assimetria

- A topologia é perfeitamente espelhada: o mapa de espelho em X tem erro 0,0 mm em todos os vértices do corpo. Os seis corpos v0.1B têm assimetria **zero** (máx. 0,065 mm em `cl-b04`). Todos os personagens atuais são perfeitamente simétricos, o que é antinatural.
- Os 62 alvos `asym-*` do MPFB2 (31 pares `-l/-r`; licença: o `LICENSE.md` CC0 da pasta `mpfb2`, a mesma já declarada) **não são carregados pelo Anny** (`target.json` não os lista). Eles se aplicam à topologia pelo mapeamento verificado em 2.1. A peso 1, deslocam de 0,9 a 20 mm. A fração antissimétrica da energia vai de 0,50 (unilaterais) a 1,00 (deformações antissimétricas puras). Só `asym-mouth-1-l` cria interseções a peso 1 (8 pares). Os pares `-l/-r` nem sempre são espelhos um do outro (erro relativo 0 a 0,97). `asymm-trunk-1` move 4 600 vértices até 20 mm (inclinação do tronco) e deve ficar fora da v0.2B.
- Há 130 local changes com lado (`l-`/`r-`, 65 pares) em olhos, orelhas, maçãs do rosto, braços, pernas, mãos e pés. Eles permitem assimetria controlada também no corpo.

---

## 3. CL-B03 e CL-B04: diagnóstico e encaminhamento

### 3.1 CL-B04 — 4º e 5º dedos dos pés

| Fato medido | Valor |
|---|---|
| Região | só o par toe4/toe5, nos dois pés, com a mesma contagem (11–29 pares por pé nos corpos medidos; os 28–54 do backlog são a soma dos dois pés) |
| Profundidade ao longo de `sex_morph` (30 anos, demais 0,5) | folga de +0,87 mm em 0; +0,43 em 0,125; −0,02 em 0,25; −0,78 em 0,5; −0,56 em 0,75; −0,27 em 1,0 |
| Músculo e peso (sexo 1) | sem efeito (−0,268 mm de 0,1 a 0,9) |
| Altura e idade (sexo 1) | `height` 0,2: −0,07 mm; 0,8: −0,46 mm; 80 anos: −0,22 mm |
| Corpos do repositório | b02, b04, b06, c02 e c03 penetram (−0,07 a −0,74 mm); b01, b03, b05 e c01 (masculinos) têm folga de 0,89–0,97 mm |

**Classificação**: defeito geométrico dos **dados do modelo-base** (alvos macro femininos do MakeHuman/MPFB2), agravado pela **interpolação** (a mistura linear de posições entre dois pés válidos ou quase válidos gera penetração maior no meio do intervalo). Não é topológico, não é causado pelo skinning (a malha é de repouso) e não depende dos controles de tecido.

**Correção prototipada** (`toes.corrective`):

- Campo de separação harmônico: os vértices do 4º e do 5º dedo a menos de 0,3 mm da superfície do outro dedo, ou atrás dela, recebem um alvo de deslocamento ao longo da normal dessa superfície, com componente Y nula para não mexer no apoio no chão. O restante dos dois dedos é interpolado por um Laplaciano uniforme (membrana), com zero fora dessa região. Não é suavização: a forma fora da região não muda, e dentro dela o deslocamento é limitado pelos alvos (princípio do máximo).
- Por corpo: 1 a 2 iterações, deslocamento máx. 0,19–0,81 mm, 142–550 vértices > 0,05 mm, variação de B2A ≤ 0,008 tolerância, zero pares depois.
- **Corretivo guiado pelo fenótipo**: `D(s) = s · C₁ + 4s(1 − s) · C₂`, em que `s` é o próprio peso feminino de interpolação do Anny. Treinado em s = 0,25, 0,5, 0,75 e 1,0 (30 anos, demais 0,5). Resultado em **14 corpos não vistos** (s = 0,125, 0,375, 0,625 e 0,875; b02, b04, b06, c02, c03; altura 0,2 e 0,8; 80 anos; peso 0,9; músculo 0,9): **0 pares em todos**, folga final de +0,04 a +0,67 mm e B2A ≤ 0,0067 tolerância. Suporte de 534 vértices, deslocamento máx. 0,455 mm. Em s = 0 o corretivo é exatamente zero: os corpos masculinos ficam **bit a bit iguais**.
- Ponto fraco: a folga final mínima foi de 0,043 mm (c03, s = 0,5). Na implementação, a altura entra como terceira variável do corretivo e a margem é verificada em execução (seção 6).

### 3.2 CL-B03 — comissuras labiais

| Fato medido | Valor |
|---|---|
| Superfícies | 16 pares (8 por comissura) **pele/pele** (segmentação UV `mouth_cavity` do Anny), em x = ±13,4 mm |
| Profundidade | 0,13–0,36 mm |
| Corpo do b05 (masc., músculo 0,2, peso 0,3, prop. 0,3), mapa idade × altura | presente com `height` ≤ 0,18 aos 30 e 50 anos; ≤ 0,24 aos 65 e 79; ≤ 0,30 aos 90; também com `height` 0,05 aos 18 anos |
| Corpo padrão (demais 0,5) | presente com ≤ 0,22 aos 30 anos e ≤ 0,24 aos 79; ausente com `sex_morph` 0,5 e 1 |
| `jawOpen` 0,25 / 0,5 / 1,0 | **0 pares** em b05, b05 h0,24, homem de 30 anos e b02 |
| Sorriso 0,5 / 1,0 (Face Units) | 80–138 pares, profundidade até 1,18 mm, em **todos** esses corpos, inclusive nos sem CL-B03 |
| Indicador `(1 − sexo) · w_old · (1 − altura)` | não separa presença e ausência (presente a partir de 0,278; ausente até 0,467) |

**Classificação**: defeito geométrico de **contato em repouso** (lábios fechados que se interpenetram por menos de 0,4 mm nas comissuras), induzido pela combinação dos alvos masculino × idade × baixa estatura dos **dados do modelo-base**. Não é topológico. A hipótese do backlog de que "tende a aparecer com a boca aberta" foi **refutada**: abrir a mandíbula separa os lábios. A hipótese r2 (interação idade × altura baixa no morph masculino) está **confirmada e ampliada**: o limiar de altura sobe com a idade. Continua não sendo uma regra simples de um único produto de pesos.

**Achado colateral (v0.6, não v0.2B)**: as expressões de sorriso das Face Units interpenetram os lábios em todos os corpos, com e sem corretivo (após o corretivo, o b05 com sorriso 0,5 tem 76 pares contra 112 antes). Quando houver expressões, elas precisam de corretivos próprios. Registrar no backlog, sem implementar agora.

**Correção prototipada** (`lips.corrective`):

- Campo harmônico na região da boca (os 876 vértices movidos pelos rótulos `mouth-*`). Os vértices atrás do plano do triângulo oposto são empurrados ao longo da normal dele, por metade da profundidade do par mais 0,3 mm. Zero fora da região.
- Por corpo (b05 e b05 h0,24): 1 iteração, máx. 0,32 mm, cerca de 310 vértices, zero pares também no detector completo, B2A ≤ 0,013 tolerância. Continua sem pares com `jawOpen` 0,5.
- **Corretivo guiado pelo fenótipo**: `D = g₁ · C₁ + g₂ · C₂`, com `g₁ = (1 − sexo)(1 − altura)` e `g₂ = g₁ · w_old(idade)`, todos pesos do Anny. Treinado em quatro corpos (30 anos h0,18, 65 h0,24, 79 h0,18, 90 h0,30). Resultado em **23 corpos não vistos** (o restante do mapa, corpo padrão, homem de 30 anos, b02, sexo 0,5, alturas 0,05 aos 18 e aos 90 anos): **0 pares na boca em todos**, corretivo de 0,0–0,33 mm e nenhuma interseção nova com `jawOpen` 0,5. O b02 e o corpo de sexo 0,5 continuam com 30 e 52 pares no detector completo, que são do CL-B04 nos pés.
- Diferença em relação ao CL-B04: este corretivo também é aplicado, com 0,15–0,24 mm, a corpos masculinos sem defeito, porque o indicador não prevê a presença. A alternativa, aplicar só onde o detector acusa, cria descontinuidade no espaço de parâmetros (corpos vizinhos com geometrias "com e sem correção"). Recomendação: corretivo sempre ligado, por continuidade. **Decisão do responsável** (seção 9).

### 3.3 O que não foi aceito como correção

- `notoes` (topologia do Anny sem dedos): troca topologia e UVs e colapsa os dedos, o que o critério do CL-B04 proíbe.
- Suavização global ou Laplaciana sobre a malha inteira; aumentar `height` ou mudar a idade; esconder com calçado; retirar `cl-b05` dos testes.
- Rótulos `mouth-*` para "consertar" a boca: mudam a identidade labial e vários deles **criam** interseções a ±1 (sondagem da v0.1B).

---

## 4. Arquitetura proposta da Morphology Engine

```
spec 0.3.0 ──▶ Body (macro, igual à 0.2.0) + MorphologySpec (semântica, versionada)
                     │
     Population/seed │ streams "morphology.face.v1", "morphology.body.v1", "morphology.asym.v1"
                     ▼
  morphology.resolve: controles semânticos → coeficientes de rótulos do backend
        · catálogo semântico versionado (nome, região, unidade, limites validados, vínculo)
        · normalização de escala (tamanho da cabeça/segmento relativo à referência)
        · bilateral = simétrico ± antissimétrico
                     ▼
  backends/anny_backend.py  (único módulo que importa anny)
        · modelo com subconjunto FIXO de local changes por versão do catálogo
        · alvos asym carregados dos .target.gz CC0 (hash registrado)
        · corretivos de fenótipo (dados versionados, esparsos) somados ao repouso
                     ▼
  HumanMesh ──▶ morphology QC regional (dedos, boca; profundidade) ──falha──▶ separação por corpo (determinística, registrada)
                     │
          anthropometry (B2A) ──▶ A2B estendido (macro livres + conjunto de compensação anatômico), se houver objetivo
                     ▼
  anatomy_qc (global) · qc geométrico/GLB/UV · métricas de diversidade e assimetria ──▶ registro 0.3.0 + GLB
```

Decisões de arquitetura:

1. **Contrato**: uma spec **0.3.0** com bloco `morphology` opcional (`schema: agi-forge.morphology`, `version`), `corrective_profile` (`none` | `agi-forge.correctives.v1`) e um registro 0.3.0. As specs 0.1.0 e 0.2.0 não mudam de caminho: continuam no modelo `local_changes="none"`, sem corretivos, com os mesmos bytes. Um teste de neutralidade garante que uma spec 0.3.0 sem morfologia e sem corretivos tenha geometria bit a bit igual à da 0.2.0 equivalente.
2. **Isolamento do backend**: o catálogo semântico é do domínio (nomes neutros, ex.: `nose.dorsum_convexity`). O vínculo com os rótulos do Anny (`nose-hump-incr`, `nose-trans-up`…) fica em `backends/`, para que um backend futuro possa oferecer o mesmo catálogo.
3. **Subconjunto fixo de rótulos**: medido na sondagem, o modelo com os 256 rótulos e 4 ações faciais leva 29 ms por forward (3,6 vezes o de produção, 8 ms) e grava cerca de 590 MB de cache. Um subconjunto pequeno leva 8 ms, mas cada lista distinta grava um cache novo de centenas de MB (o cache local passou de 1,4 para 2,5 GB nesta investigação). Por isso: **uma lista por versão do catálogo**, declarada e registrada.
4. **Corretivos como dados**: campos esparsos (534 e 389 vértices) gerados por uma ferramenta determinística a partir do próprio modelo, com manifesto (hash, gerador, corpos de treino) e teste de regeneração. Na execução, um detector regional verifica o resultado (medido uma vez, mediana de 5: dedos dos dois pés 0,10 s, boca 0,04 s, contra 0,96 s do detector completo). Se algo restar, roda a separação por corpo, que é determinística e fica registrada no relatório. Assim o "zero interseções" vale também fora da amostra de treino.
5. **Sem ruído por vértice**: toda variação passa por controles com significado. A seed escolhe valores de controles a partir de uma distribuição declarada, como o `uniform_jitter.v1` faz hoje.

---

## 5. Representação matemática e semântica dos controles

### 5.1 Geometria

```
V(b, m, a) = T + Σ_k w_k(b) B_k                       (macro do Anny, inalterado)
           + Σ_j φ(c_j(b, m)) L_j                      (local changes; φ separa os lados ±)
           + Σ_r a_r A_r                               (assimetria: alvos asym e pares l/r antissimetrizados)
           + Σ_q g_q(b) C_q                            (corretivos de fenótipo, CL-B03/CL-B04)
```

- `m ∈ ℝᴹ`: controles semânticos normalizados em [−1, 1] (0 = neutro).
- `c(b, m) = S(b) · P · m`: `P` é a matriz esparsa de vínculo semântico → rótulos (versionada, com pesos). `S(b)` é a normalização de escala por região: os deltas do Anny são absolutos, então um controle facial é multiplicado pela razão entre o tamanho da cabeça do corpo e o da referência, para que "nariz +0,5" signifique o mesmo em proporção num corpo pequeno e num grande. Isso é uma escolha de projeto a validar com revisão humana.
- Controles bilaterais: `c_l = m_sym + m_asym`, `c_r = m_sym − m_asym`. A assimetria é um parâmetro explícito, nunca efeito colateral.
- `g_q(b)`: funções dos pesos de interpolação do próprio Anny (CL-B04: `s`, `4s(1 − s)` e, na implementação, a altura; CL-B03: `(1 − s)(1 − h)` e `(1 − s)(1 − h)·w_old`). Em `g = 0` o corretivo é exatamente zero.

Tudo é linear nos coeficientes para um corpo fixo. A não linearidade está só em `w_k(b)`, em `φ` (lado) e nas medidas. Isso torna exatos os Jacobianos de vértices e explica a convergência rápida da compensação (seção 2.4).

### 5.2 Catálogo semântico v1 (proposta inicial)

Cerca de 30 controles faciais, coerente com os 32 componentes que explicam 99 % da base facial, e cerca de 12 corporais. Cada entrada declara nome, região, significado, vínculo, limites validados (sem interseção nova e sem falha de QC nos extremos e nas combinações da mesma região), acoplamento B2A medido e se aceita assimetria.

| Região | Controles (exemplos) | Rótulos-base | Observação |
|---|---|---|---|
| Proporções craniofaciais | altura do terço inferior, largura facial, profundidade da cabeça | `chin-height`, `head-scale-*`, `forehead-scale-vert` | acoplados à estatura: exigem compensação ou bloqueio quando a estatura é alvo |
| Testa e arcada supraorbital | inclinação da testa, proeminência supraorbital | `forehead-trans-forward`, `eyebrows-trans-forward`, `forehead-nubian` | |
| Olhos | profundidade, inclinação, abertura, prega | `eye-push*`, `eye-eyefold-*`, `eye-height*`, `eye-epicanthus` | `eye-height3` e `eyebrows-trans-up` aumentam o contato com o globo (CL-B05): limites estreitos |
| Nariz | convexidade do dorso, projeção, largura da base, ponta | `nose-hump`, `nose-trans-forward`, `nose-width*`, `nose-point-*` | quase duplicatas (seção 2.2) fundidas num controle |
| Lábios | volume superior/inferior, largura, filtro | `mouth-*lip-volume`, `mouth-*lip-height`, `mouth-philtrum-volume` | vários criam interseção a ±1: limites validados com o detector da boca |
| Mandíbula e queixo | largura bigonial (aproximada), projeção, altura, prognatismo | `chin-width`, `chin-prominent`, `chin-prognathism`, `chin-height` | sem ângulo goníaco verdadeiro (limitação) |
| Maçãs do rosto | proeminência zigomática, volume malar | `cheek-bones`, `cheek-volume` | `cheek-volume+` cria interseção a +1 |
| Orelhas | tamanho, abano, lóbulo, forma | `ear-*` | `ear-wing+` cria interseção a +1 |
| Músculo regional | ombro e braço, tórax, perna | `*-muscle-*` | acoplados a volume e área |
| Adiposidade regional | eixo androide/ginoide, membros, papada | `stomach-*`, `buttocks-volume`, `*-fat-*`, `neck-double` | acoplados a cintura, quadril e coxa |
| Proporções corporais | comprimentos segmentares, ombros | `measure-*`, `torso-*`, `hip-*` | normalmente compensadores do A2B |
| Assimetria | facial (olhos, sobrancelhas, nariz, boca, mandíbula, orelhas), membros | `asym-*`, pares `l-/r-` | amplitude baixa e limitada; tronco fora da v0.2B |

Os eixos "race" ficam **fora** do catálogo (seção 8).

---

## 6. Estratégias

### 6.1 Preservação antropométrica

1. **Classificar** cada controle semântico pelo Jacobiano B2A medido: neutro, fraco ou acoplado, gravado no catálogo.
2. **Neutros** (a maior parte do rosto) são aplicados livremente. O B2A é recalculado e relatado de qualquer forma.
3. **Acoplados com objetivo antropométrico**: A2B estendido com incógnitas = controles macro livres + **conjunto de compensação anatômico declarado** (ex.: para recomposição muscular, gordura subcutânea regional; para proporções, `measure-*` do mesmo segmento). A intenção morfológica entra como restrição forte, não como prior fraco. A sondagem mostra o que acontece sem isso (seção 2.4).
4. **Método**: Jacobiano por diferenças finitas sobre as colunas da compensação (≈ 250 avaliações; os quatro casos da sondagem somaram 48,2 s) mais Gauss-Newton com limites e atualização de Broyden; mesmo orçamento global e mesmos estados do A2B v1. O contrato `anthropometry-goal` sobe de versão (0.2.0), porque passa a aceitar o bloco de morfologia.
5. **Sem objetivo antropométrico**: a morfologia é aplicada, e o relatório mostra a variação de cada medida em relação ao corpo sem morfologia.
6. Controles verticais do crânio (testa, altura do queixo, escala da cabeça) mudam a estatura. Quando a estatura é alvo, eles são compensados por `height` ou bloqueados.

### 6.2 Diversidade facial e corporal

- **Diversidade é cobertura do espaço morfológico, medida no conjunto**, não ruído. Uma coleção de N personagens é avaliada por: distância de forma da cabeça par a par (Procrustes RMS, mínimo e média), distâncias regionais (nariz, boca, olhos, orelhas, queixo, maçãs e testa, com regiões definidas pelo suporte dos próprios rótulos: 338, 555, 872, 900, 513, 122, 248 e 226 vértices) e, no corpo, distância após normalização pela estatura.
- **Amostragem**: prior declarado sobre os controles semânticos (independente ou com covariância artística documentada **como escolha artística**, não como estatística populacional; o Knowlogy proíbe inventar médias e covariâncias), truncado aos limites validados, com streams de seed versionados. Para coleções, seleção por distância mínima entre candidatos (farthest-point) em vez de sorteio puro.
- **Coerência de identidade**: faixas condicionais ao sexo e à idade quando houver motivo anatômico documentado; normalização de escala (5.1); nenhuma associação de aparência a personalidade, profissão ou moral (Knowlogy).
- **Dentro da mesma identidade antropométrica**: compensação (6.1) com intenções semânticas diferentes. A sondagem mostra 3 a 8 mm RMS de diferença com as 26 medidas na tolerância.

### 6.3 Assimetria natural

- Parâmetros antissimétricos explícitos por região, de amplitude baixa (os alvos `asym` a peso 1 deslocam até 10 mm na face, o que é muito; a amplitude útil fica numa fração disso, a calibrar com revisão humana).
- Medida: **índice de assimetria** = RMS de `|p − M(p)|/2` por região (M = espelho pelo mapa de vértices verificado). Hoje vale 0 em todos os corpos.
- As faixas do índice ficam como **escolha artística** até haver fonte publicada verificada. Nenhum número da literatura foi verificado nesta investigação.

---

## 7. Controle de qualidade e critérios de aceitação

### 7.1 QC proposto

| Verificação | Método | Gating na 0.3.0 |
|---|---|---|
| Interseções regionais (dedos, boca) | detector exato restrito à região, com profundidade (distância com sinal, profundidade par-plano) | sim: zero |
| Interseções globais | `anatomy_qc` atual | consultivo, exceto: **nenhum aumento** em relação ao mesmo corpo sem morfologia |
| Deformação | razão de área e de aresta por triângulo em relação ao corpo sem morfologia, ângulo mínimo, dobras | limites a definir com o catálogo (p99) |
| Plausibilidade dos controles | limites por controle, validados na sondagem de extremos e combinações | sim |
| Antropometria | 26 medidas B2A dentro da tolerância quando há objetivo | sim (como no A2B v1) |
| Assimetria | índice por região dentro da faixa declarada | sim |
| Diversidade (coleção) | distâncias de forma par a par, globais e regionais | relatório; limiar na coleção de referência |
| Expressões (informativo) | `jawOpen`, sorriso | não (v0.6) |
| Revisão humana | folha de contato do Blender com o registro do revisor | registro obrigatório, sem gating automático |

### 7.2 Critérios mensuráveis de aceitação da v0.2B

1. **Preservação**: `uv run pytest` verde. Goldens v0.1A, v0.1B e v0.2A inalterados. O `xfail` estrito do CL-B03 continua sobre as specs 0.2.0 (ver decisão 9.2).
2. **Neutralidade**: spec 0.3.0 sem morfologia e com `corrective_profile: none` ⇒ `geometry_sha256` igual ao da 0.2.0 equivalente.
3. **CL-B04**: zero pares nos pés numa grade fixa de validação (`sex_morph` 0–1 a cada 0,125 × `height` 0,05–0,95 em 5 níveis × idade 18–90 em 4 níveis, mais todos os corpos do repositório). Corretivo ≤ 1,0 mm, confinado aos dedos 4 e 5. Variação de B2A ≤ 0,05 tolerância. Corpos com `sex_morph` = 0 bit a bit iguais.
4. **CL-B03**: zero pares na boca na grade (idade 18–90 × `height` 0,0–0,5 × `sex_morph` 0, 0,25, 0,5 × extremos de músculo, peso e proporções), incluindo os dois corpos fixados de `cl-b05` em spec 0.3.0. Corretivo ≤ 1,0 mm na região da boca. Nenhum par novo com `jawOpen` 0,25, 0,5 e 1,0. Variação de B2A ≤ 0,05 tolerância.
5. **Controles**: cada controle semântico nos seus limites, isolado e combinado com os da mesma região, sem aumento de interseções globais e sem falha do QC geométrico.
6. **Diversidade (CL-B01)**: uma coleção de referência de pelo menos 10 rostos **no mesmo corpo** com distância de forma da cabeça média ≥ 3,0 mm e mínima ≥ 1,5 mm (referência medida: presets 2,54/1,49; v0.1B 2,73/0,13 com corpos diferentes). Pelo menos 5 das 8 regiões com contribuição ≥ 1 mm RMS em algum par. Revisão humana registrada. Os limiares são propostas para confirmação.
7. **Antropometria**: os 6 objetivos de ida e volta da v0.2A combinados com pelo menos 2 intenções morfológicas acopladas cada, todos `within_tolerance`, com a intenção mantida a ≥ 80 % do valor pedido em cada controle e o mesmo orçamento global de avaliações.
8. **Assimetria**: índice facial dentro da faixa declarada em 100 % de uma coleção semeada, sem interseções novas.
9. **Reprodutibilidade**: mesma spec ⇒ mesmo `geometry_sha256` em duas execuções e em lote. Streams novos declarados no registro.
10. **Custo**: geração com morfologia e corretivos ≤ 1,5 vez o tempo da 0.2.0 no mesmo processo, medido e registrado (estimativa a partir de medições isoladas das sondagens: forward ≈ 8 ms com subconjunto fixo, detectores regionais ≈ 0,14 s).
11. **Licenças**: manifesto de proveniência atualizado com os alvos `asym` lidos e os dados dos corretivos (hash, gerador, status herdado). `LICENSING.md` revisado.

---

## 8. Riscos, limitações e alternativas descartadas

### Riscos e limitações

- **Corretivos ajustados em amostra**: podem falhar fora dela. Mitigação: grade de validação ampla, detector regional em execução e separação por corpo como reserva registrada.
- **Semântica dos rótulos MakeHuman**: nomes enganosos, quase duplicatas e deltas absolutos. Mitigação: catálogo próprio com vínculos medidos e normalização de escala.
- **Interações**: vários rótulos labiais, de bochecha e de orelha criam interseções a ±1. Combinações da mesma região precisam de validação conjunta; a explosão combinatória é limitada testando extremos por região.
- **B2A v1 incompleto para morfologia**: sem braço, tórax, pescoço, cabeça e face; juntas regredidas da superfície. Acrescentar medidas exige `b2a.v2` aditivo, sem mudar a v1.
- **Teto de detalhe**: 13 718 vértices (4 128 na cabeça). Rugas, definição muscular fina e poros pertencem a mapas de detalhe (Appearance, v0.4) ou a uma malha mais densa. A meta "acima de Starfield" não se alcança só com morfologia nesta malha.
- **Estrutura óssea**: sem crânio nem mandíbula como ossos parametrizados. Controles como ângulo goníaco ou arco zigomático são aproximações por superfície. Uma variação craniofacial com covariância anatômica real exigiria um modelo estatístico de cabeça treinado em escaneamentos com licença comercial (nenhum verificado) ou alvos autorais feitos por artista com referência anatômica.
- **Faixas de obesidade e envelhecimento**: `weight` = 1 não chega à obesidade (v0.1B) e a idade quase não muda o rosto (0,99 mm de 18 a 90 anos). `extrapolate_phenotypes=True` não foi avaliado. O CL-B02 continua para a v0.7.
- **Licenças**: os tensores NAVER continuam com licença inferida, e os corretivos derivados herdam esse status. Sem autorização comercial definitiva.
- **Cache**: cada configuração de rótulos grava centenas de MB.

### Alternativas descartadas

| Alternativa | Motivo |
|---|---|
| Expor os 256 rótulos diretamente na spec | sem semântica estável, sem limites, deltas absolutos; a sondagem mostra rótulos que se interpenetram ou se duplicam |
| Morph targets novos e arbitrários (esculpidos ou gerados) | não garantem anatomia; exigiriam pipeline artístico e licença dos novos dados |
| Ruído por vértice para diversidade ou assimetria | proibido; sem significado anatômico |
| Compensação de espaço nulo livre como gerador de diversidade | mostrou-se capaz de mover volume para regiões arbitrárias e distorcer a intenção (seção 2.4) |
| Eixos "race" (`african/asian/caucasian`) como controles | mudam o corpo inteiro (22 a 121 tolerâncias de B2A), carregam semântica étnica e conflitam com a diretriz do Knowlogy de não inferir origem pela aparência; ficam fixos em 1/3, como hoje |
| Topologia `notoes` para o CL-B04 | colapsa os dedos e troca topologia e UVs; critério do backlog |
| Suavização global para CL-B03/CL-B04 | proibida; a correção proposta é local, limitada e medida pelo mesmo detector |
| `local_changes="all"` em produção | 3,6 vezes o custo do forward e ≈ 590 MB de cache; um subconjunto fixo custa o mesmo que hoje |
| SMPL-X, FLAME | não comerciais |
| Trocar de modelo-base agora (MHR, GNM etc.) | prematuro; licenças não verificadas nesta investigação; o protocolo `BodyBackend` permite avaliar depois |

---

## 9. Sequência de implementação e decisões pendentes

### 9.1 Etapas (cada uma com checkpoint e commits locais)

| Etapa | Entrega | Critérios cobertos |
|---|---|---|
| **B0 Contratos** | schema da spec 0.3.0 (bloco `morphology`, `corrective_profile`), registro 0.3.0, teste de neutralidade; nenhuma geometria nova | 1, 2, 9 |
| **B1 Corretivos** | detectores regionais com profundidade; ferramenta geradora e dados versionados dos corretivos CL-B04/CL-B03 (com a altura no CL-B04); verificação em execução e reserva por corpo; grade de validação; backlog e `xfail` conforme 9.2 | 3, 4, 11 |
| **B2 Vínculo no backend** | modelo com subconjunto fixo de rótulos; leitor dos alvos `asym` com hash; catálogo semântico v1 com limites medidos; normalização de escala | 5, 10, 11 |
| **B3 Antropometria** | A2B estendido (objetivo 0.2.0) com conjuntos de compensação anatômicos e intenção como restrição | 7 |
| **B4 Diversidade e assimetria** | prior declarado, streams, seleção de coleção, índice de assimetria, coleção de referência | 6, 8 |
| **B5 Validação** | Blender, Khronos, goldens dos novos assets, revisão humana registrada, `VALIDATION_v0.2B.md`, handoff | todos |

### 9.2 Decisões do responsável

1. **Corretivo labial sempre ligado** (contínuo; muda 0,15–0,24 mm em corpos masculinos sem defeito) **ou ligado só quando o detector acusa** (descontínuo)? Recomendação: sempre ligado.
2. **`xfail` estrito do CL-B03**: manter sobre as specs 0.2.0 (histórico, continua falhando "como esperado") e acrescentar um teste positivo para os mesmos corpos em spec 0.3.0 com corretivos? Recomendação: sim. O texto atual do teste fala em "correção futura sem mudar o corpo", o que a 0.3.0 atende, mas o `xfail` olha a 0.2.0.
3. **Limiares de diversidade e faixas de assimetria** (7.2, itens 6 e 8): aprovar as propostas ou definir após a primeira coleção e a revisão humana.
4. **Eixos "race"**: confirmar a exclusão.
5. **Achado das expressões** (sorriso das Face Units interpenetra os lábios em todos os corpos): registrar no backlog como item da v0.6?
