# Backlog — Character Lab (problemas encontrados na revisão da v0.1B)

Criado no checkpoint final da v0.1B (29/11/2026). Nenhum item foi iniciado. Evidências em `artifacts/v0.1B/qc/` e nos registros dos personagens. A ordem de execução é decisão do responsável.

## Critérios de classificação

**Sobreposição anatômica intencional (tolerada)**: interpenetração prevista pela construção do modelo, com função e sem custo visual. Precisa atender a **todos** os critérios:
1. ocorre entre **componentes distintos** da malha (ex.: globo ocular dentro da órbita da pele), nunca na mesma superfície de pele;
2. é **estrutural**: aparece igual em todos os corpos e não depende dos controles;
3. fica **oculta** em todas as vistas plausíveis em repouso e continuará oculta sob as deformações previstas (piscar, olhar, expressões);
4. não inverte nem fura a superfície visível e não quebra normais, UVs ou skinning.

**Defeito geométrico prejudicial**: a superfície da pele atravessa a si mesma (`body_body` no `anatomy_qc`), ou a interpenetração é induzida pelos controles, fica visível ou vai ficar visível em pose/expressão, ou atrapalha sombreamento, colisão, vestuário ou skinning.

**Limitação de capacidade do modelo**: não é erro geométrico. É falta de expressividade dos controles para um objetivo do produto.

**Abordagens proibidas para todos os itens**: suavização global, mudança arbitrária de proporções ou de controles (por exemplo, subir `height`) para esconder o defeito, e retirar um caso de regressão para os testes passarem. A correção tem de ser local, explicável e medida pelo mesmo detector.

## Itens

| ID | Item | Classe | Evidência medida | Critério de aceite |
|---|---|---|---|---|
| CL-B01 | Baixa diversidade facial | Limitação de capacidade | Os seis rostos são muito parecidos nas folhas de contato: os fenótipos quase não alteram a face. Sondagem: 137 local changes faciais viáveis com a mesma licença e geometria bit a bit inalterada em zero; 18 deles criam interseções em ±1 | Diversidade facial controlada por spec versionada, medida por distâncias entre landmarks faciais, sem novas interseções `body_body`. Pertence à Morphology Engine |
| CL-B02 | Envelhecimento estrutural insuficiente | Limitação de capacidade | 18–90 anos cobre só 0,770–0,926 do eixo `age` do Anny (âncora "old" = 110 anos); 18 → 90 anos move vértices no máximo 3,1 cm (masc.) / 3,6 cm (fem.) e reduz a estatura em 6–14 mm. Sem mudança de postura, redistribuição de gordura ou flacidez visível | Envelhecimento com efeitos estruturais documentados (postura, tecidos moles, face) e verificáveis por medida, sem defeitos novos. Não confundir com escolher idades maiores |
| CL-B03 | Interseções labiais (cantos da boca) | **Defeito geométrico prejudicial** | `body_body` de 8–16 pares nas comissuras. Oculta em repouso; tende a aparecer com a boca aberta ou em expressão. Ver "Diagnóstico CL-B03" abaixo: o que foi investigado, o que foi observado e a hipótese ainda não generalizada | Zero interseções labiais em toda a faixa de estatura e idade suportada, **inclusive em pessoas de baixa estatura e idosas**, sem alterar idade, altura ou proporções. `cl-b05` (0,18) e a variante 0,24 são **regressões negativas permanentes** (teste `xfail` estrito) que a Morphology Engine terá de superar |
| CL-B04 | Interpenetração dos dedos dos pés | **Defeito geométrico prejudicial** | `body_body` entre o 4º e o 5º dedo com `sex_morph` > 0: 28 pares em 0,25, 52–54 em 0,5–0,75, 30 em 1,0 (b02, b04, b06: 22–30). Visível no close-up superior | Zero interseções nos dedos para todo `sex_morph` em [0, 1], com correção local no pé. Não vale esconder com calçado nem colapsar dedos |
| CL-B06 | Interpenetração labial no sorriso (expressões) | **Defeito geométrico prejudicial** (em expressão) | Sondagem v0.2B: as ações de sorriso das Face Units a 0,5 e 1,0 criam 80–138 pares pele/pele, profundidade até 1,18 mm, em **todos** os corpos testados, com e sem CL-B03; o corretivo labial de repouso reduz mas não elimina (b05 com sorriso 0,5: 112 → 76 pares). `jawOpen` 0,25–1,0 não cria pares | **Marco v0.6** (face/expressões), decisão 5 do responsável (30/11/2026). Corretivos próprios de expressão, versionados como perfil de corretivos; zero pares nas expressões do conjunto suportado; não resolver com suavização nem limitando a amplitude da expressão sem registro |
| CL-B05 | Relação geométrica entre olhos, órbitas e pálpebras | **Em investigação** (candidato a sobreposição intencional) | `body_part` de 288–350 pares por olho em **todos** os corpos, inclusive no neutro da v0.1A; estrutural e independente dos controles (critérios 1 e 2 atendidos). Nas renderizações a pálpebra cobre o contato (indício do critério 3, não prova). Três local changes (`eyebrows-trans-up`, `{l,r}-eye-height3-incr`) aumentam muito o contato | Medir a profundidade de penetração do globo, a visibilidade do globo através da pálpebra em vistas e aberturas plausíveis e o comportamento sob piscar e olhar. Classificar como intencional só se os quatro critérios forem demonstrados; caso contrário, tratar como defeito |

## Diagnóstico CL-B03 (revisão r2)

Gravado em `anatomy_qc.findings[].diagnosis` desde o registro 0.2.1 (`agi-forge.anatomy-diagnosis.r2`).

- **Causa investigada:** quais controles fazem as comissuras labiais se interpenetrarem. Fatores variados: `height`, `age_years`, `muscle`, `weight`, `proportions`, `sex_morph`.
- **Condições observadas** (≈30 corpos amostrados, todos registrados no diagnóstico):
  - morph masculino, 30 anos, demais controles 0,5: presente em `height` 0,18 (16 pares), 0,20 (8) e 0,22 (8); ausente em 0,24–0,30;
  - 30 anos e `height` 0,5 com músculo 0,2, peso 0,3 ou proporções 0,3 (um por vez): ausente;
  - `height` 0,5 aos 79 anos e na varredura de 18 a 90 anos: ausente;
  - `sex_morph` 0,5 e 1, 30 anos, `height` 0,18: ausente;
  - corpo do b05 (79 anos, músculo 0,2, peso 0,3, proporções 0,3): presente em `height` 0,18 e em 0,24 (16 pares nos dois);
  - corpo do b05 em `height` 0,24: ausente com a idade em 30; ainda presente com músculo, peso ou proporções em 0,5 (um por vez).
- **Hipótese (não generalizada):** há interação entre altura baixa e idade avançada no morph masculino; a altura em que a interseção some depende da idade. Não se afirma limiar para outras idades, valores intermediários de `sex_morph` ou outras combinações.

A revisão r1 (registros 0.2.0) dizia "height ≤ 0,22 … ausente a partir de 0,24" como causa geral. Isso foi observado só aos 30 anos e é contrariado pelo corpo do b05. Os registros r1 continuam preservados como histórico ([artifacts/v0.1B/records/README.md](../artifacts/v0.1B/records/README.md)), e o teste `test_mouth_diagnosis_does_not_state_a_universal_height_rule` impede que o texto incorreto volte.

## Casos de regressão preservados

| Caso | Spec | Fixado por |
|---|---|---|
| **Regressão negativa permanente**: comissuras, homem idoso baixo (`height` 0,18) | `specs/characters/v0.1B/cl-b05-m79-short-slight.json` | corpo fixado em `PINNED_BODIES`; golden `v0.1B-collection`; `test_v01b_b05_variant.py` (inclui `xfail` estrito da correção futura) |
| **Regressão negativa permanente**: a mesma, com `height` 0,24 | `specs/characters/v0.1B/variants/cl-b05-m79-short-slight-h024.json` | idem; golden `v0.1B-variants` |
| Observações aos 30 anos e efeito da idade no corpo do b05 | corpos sintéticos | `test_observed_mouth_at_age_30_present_height_022_absent_024`, `test_observed_b05_body_mouth_present_at_height_024_absent_when_age_30` |
| Diagnóstico sem regra universal | `anatomy_qc.FINDING_DIAGNOSES` | `test_mouth_diagnosis_does_not_state_a_universal_height_rule` |
| Dedos com `sex_morph` > 0 | corpos sintéticos e b02/b04/b06 | `test_toe_interpenetration_appears_with_female_morph`, contagens golden |
| Olho × órbita estrutural | neutro da v0.1A | `test_eyeball_socket_intersection_is_base_mesh_and_eye_only` |
| Registros históricos r1 intactos | `artifacts/v0.1B/{characters,variants}/*/*.record.json` | `test_historical_records_preserved_and_superseded_only_in_diagnosis` |

O `xfail` estrito (`test_future_fix_removes_mouth_intersection_without_changing_the_body`) passa a **falhar** quando a interseção desaparecer nos corpos fixados. Isso obriga a registrar a correção e atualizar os goldens de forma consciente. Mudar idade, altura ou proporções desses corpos quebra `test_negative_regression_bodies_are_pinned`.

Quando uma correção mudar uma contagem fixada, o teste deve falhar e a mudança deve ser explicada no commit, como qualquer mudança de asset (AGENTS.md).

## Investigação v0.2B (30/11/2026)

Detalhes, números e figuras em [INVESTIGATION_v0.2B_MORPHOLOGY.md](INVESTIGATION_v0.2B_MORPHOLOGY.md) §3. Nenhuma correção foi integrada: classificações, `FINDING_DIAGNOSES` (r2), registros, goldens e o `xfail` estrito continuam como estão.

- **CL-B03**: contato pele/pele de repouso nas comissuras, com profundidade ≤ 0,36 mm. O limiar de altura sobe com a idade no morph masculino: a hipótese r2 foi confirmada e ampliada, mas continua sem regra simples. A frase "tende a aparecer com a boca aberta" foi **refutada**: `jawOpen` ≥ 0,25 elimina a interseção em todos os corpos testados. Correção local prototipada (corretivo de fenótipo de duas bases, ≤ 0,33 mm): zero em 23 corpos não vistos.
- **CL-B04**: defeito dos dados do modelo-base (alvos femininos: −0,27 mm em `sex_morph` 1), agravado pela interpolação masculino/feminino (−0,78 mm em 0,5). Não é topológico e não depende de músculo nem de peso. Correção local prototipada (corretivo de duas bases, ≤ 0,46 mm; masculinos bit a bit iguais): zero em 14 corpos não vistos.
- **CL-B01**: seis presets de local changes num único corpo têm distância de forma da cabeça média de 2,54 mm, contra 2,73 mm dos seis personagens v0.1B com corpos diferentes, sem interseções novas.
- **Novo achado, registrado como CL-B06 (v0.6)**: as expressões de sorriso das Face Units interpenetram os lábios em todos os corpos (80–138 pares, até 1,18 mm), inclusive nos que não têm CL-B03. Fica para os corretivos de expressão.

## v0.2B B0 — contratos (30/11/2026)

Decisões do responsável sobre a investigação: corretivo labial contínuo e sempre ativo no perfil `agi-forge.correctives.v1` (validação na B1); `xfail` estrito do CL-B03 mantido nas specs 0.2.0, com testes positivos dos mesmos corpos em spec 0.3.0 a partir da B1 (na B0 esse pedido é recusado explicitamente); critérios de diversidade e faixas de assimetria documentados em [MORPHOLOGY_CONTRACT.md](MORPHOLOGY_CONTRACT.md) §7; eixos `race` excluídos; CL-B06 acima. Nenhuma classificação, contagem fixada, golden ou registro mudou.

## v0.2B B1 — corretivos (30/11/2026)

Detalhes em [CORRECTIVES_v0.2B_B1.md](CORRECTIVES_v0.2B_B1.md). As classificações, os goldens, os registros históricos e o `xfail` estrito do CL-B03 (specs 0.2.0) não mudaram.

- **CL-B03**: corrigido regionalmente pelo perfil `agi-forge.correctives.v1` em spec 0.3.0 (corretivo contínuo, sempre ativo). Rodada 2 independente: 0 pares na boca em 188 corpos, inclusive os dois corpos fixados (16 → 0 pares, corpo inalterado, testes positivos), sem pares com `jawOpen` 0,25, 0,5 e 1,0. Novo fato: o contato também ocorre em corpos femininos ou intermediários com altura muito baixa e idade avançada (s 0,625–1, h ≤ 0,05, 85–90 anos); o gate r2 cobre esse caso.
- **CL-B04**: corrigido regionalmente (0 pares em 180 corpos independentes). Novo fato: com s = 1 e altura ≤ 0,05, o contato muda para os dedos 2/3 (e dentro do dedo 2); a região passou a cobrir todos os dedos. **Pendência**: a reserva por corpo atua numa zona delimitada (s ≈ 0,53–0,74, h ≤ ≈ 0,24) e cria um salto de 0,15–0,28 mm no deslocamento corretivo na fronteira de ativação. Candidato a r3 (treino na zona, nova amostra independente) por decisão do revisor.
- **CL-B05**: inalterado; impede a aprovação anatômica completa (o contato olho/pálpebra continua em todos os corpos).
- **CL-B06** (sorriso, v0.6): preservado; nada foi feito nas expressões.

## v0.2B B2 — Morphology Engine (30/11/2026)

Detalhes em [MORPHOLOGY_ENGINE_v0.2B_B2.md](MORPHOLOGY_ENGINE_v0.2B_B2.md). Nenhuma classificação anterior mudou.

- **CL-B01** (diversidade facial): 51 controles validados; diversidade perceptível em rostos no mesmo corpo (folhas do Blender), aguardando a aprovação visual do responsável. O critério formal (coleção ≥ 10, média ≥ 3,0 mm, mínimo ≥ 1,5 mm) é da B4; o conjunto autoral da B2 tem média 3,4–3,7 mm e mínimo 1,0–1,2 mm.
- **CL-B05**: interage com todos os controles do olho e da sobrancelha (pálpebra × globo). A B2 adotou um limite provisório de profundidade (≤ 0,3 mm de aumento por vértice); fechar o olho ou baixar a sobrancelha continua recusado. A classificação definitiva do CL-B05 desbloquearia `eyes.spacing`, `eyes.vertical_position` e os sentidos negativos.
- **Novos itens candidatos** (não iniciados): adiposidade abdominal (sem alvo com padrão central), largura mandibular, profundidade dos olhos (translação do globo), lábios cheios e largura da boca (pares nas comissuras: corretivo de morfologia ou alvos novos), comprimento de braço/antebraço (alvos que não movem as articulações), tamanho do pé (pares entre os dedos), vinco da testa em combinações e transição do cotovelo com `muscle.shoulder_arm` +1.
- **B1 sob morfologia**: ver §7 do documento da B2; a reserva dos dedos comprime triângulos a 22–24% da área.

## NPC-01 Ulfar (01/12/2026)

Detalhes e números: [NPC-01_ULFAR](NPC-01_ULFAR.md).

| Id | Item | Classe | Estado |
|---|---|---|---|
| NPC01-B01 | Saia, avental e cinto atravessados pelas coxas em trote, corrida, rolamento e ataque (11–23 % dos vértices > 3 mm) | Limitação (roupa sem simulação) | Aberto: pesos por cluster/correção de pose ou bake de simulação |
| NPC01-B02 | Barba entra no pescoço/peito com a cabeça muito baixa (rolamento 22 %, ataque 19 %) | Limitação de pesos | Aberto |
| NPC01-B03 | Custo: 141 k vértices (cabelo+barba ≈ 80 k), 25 submalhas, 140 MB de GPU compartilhados; GPU 3–5× o villager no bench; caminho CPU estoura a arena de upload de 64 MB com 32 personagens | Desempenho | Aberto: LOD de cards e menos submalhas antes de qualquer população |
| NPC01-B04 | Cabelo listrado na engine (recorte alfa binário a 0,5, sem alpha-to-coverage) | Limitação do renderer | Registrado; sem mudança na engine |
| NPC01-B05 | Pé roça a ponta da bota em passadas fortes | Defeito de deformação menor | Aberto: remover a pele oculta nas botas ou folga maior na biqueira |
| NPC01-B06 | 6 dobras novas da ancestralidade experimental (orelhas, asas nasais), pálpebra/globo +0,73 mm no corpo | Defeito geométrico (consultivo) | Registrado; o olho autoral elimina o contato com a pálpebra |
| NPC01-B07 | Sem rig facial, piscar, fala, dentes | Fora do escopo do slice | v0.6 |
| NPC01-B08 | Retarget só por direção dos ossos (sem torção da UAL); trote e sprint estilizados com passadas longas | Limitação de animação | Registrado (como no M5) |
| NPC01-B09 | Licença comercial dos tensores NAVER (Anny) não confirmada: o Ulfar e a variante não estão aptos para distribuição comercial | Licença (bloqueante comercial) | Aberto: confirmação da NAVER |

## NPC-01C — Character Pipeline Consolidation (01/12/2026)

Detalhes: [NPC-01C_CHARACTER_PIPELINE](NPC-01C_CHARACTER_PIPELINE.md). NPC01-B01..B09 continuam abertos; esta unidade não corrigiu nenhum deles (consolidação, não refinamento).

| Id | Item | Classe | Estado |
|---|---|---|---|
| NPC01C-F01 | Os GLBs aprovados **não** contêm `asset.extras.agi_forge` (ids, hashes, seed, status de licença): `pygltflib.GLTF2.save(fname, asset=Asset())` substitui o objeto `asset` e descarta os extras definidos antes. A documentação do NPC-01 e o LICENSING afirmavam o contrário | Defeito de metadado (achado) | **Mantido idêntico ao aprovado, aguardando decisão do responsável**. A proveniência vai em `<id>-<variante>.provenance.json` ao lado do GLB. Correção proposta: `gl.save(out, asset=gl.asset)` (muda só o JSON do GLB, não a geometria nem as texturas) |
| NPC01C-F02 | `build.json` do NPC-01 registrava em `skin.maps` os hashes de todos os PNG presentes no diretório no momento (inclusive atlas de cabelo de uma execução anterior, diferentes dos finais) | Registro não confiável (achado) | Resolvido pelo pipeline: cada etapa registra só os próprios arquivos; o `build.json` antigo fica como registro histórico |
| NPC01C-F03 | O cache do modelo Anny (896 MB, criado na primeira geração) fica em `.cache/anny` relativo ao diretório de trabalho; uma worktree ou diretório novo paga ~2 min na primeira geração do corpo | Custo de ambiente | Registrado (backend não alterado nesta unidade); usar `AGI_FORGE_CACHE_DIR` para compartilhar |
| NPC01C-F04 | Os pesos de construção (`weights`) das shells aprovadas (camisa, calça, botas) foram sobrescritos pela etapa `weights` de `4d06fd1` (mutação in-place) e renormalizados de novo nas execuções seguintes; o pipeline sem mutação calcula uma vez: 1 ulp de float32 (≤ 6e-8) num peso de 103 vértices da camisa e 15 da calça nos GLBs engine/PBR | Diferença numérica do asset aprovado (achado) | **Aguardando avaliação do responsável**; deslocamento ≤ ~0,1 µm, índices de ossos idênticos |
| NPC01C-B01 | Cada etapa Blender reabre o Blender e refaz o retarget dos 7 clipes por variante; editar a lista de vistas de render invalida as exportações (mesmo script) | Desempenho / granularidade | Aberto: separar dados de vistas e reaproveitar o retarget entre variantes |
| NPC01C-B02 | Presets únicos (`ulfar-skin.v1`, `ulfar-eyes.v1`, groom e outfit `ulfar.v1`); campos de cabelo, olhos e pele da aparência são ignorados | Escopo (honesto) | Aberto: v0.4 (aparência configurável) e B4 (diversidade) |
