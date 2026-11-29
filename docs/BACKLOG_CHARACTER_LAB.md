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
| CL-B03 | Interseções labiais (cantos da boca) | **Defeito geométrico prejudicial** | `body_body` de 16 pares nas comissuras. Morph masculino aos 30 anos: aparece com `height` ≤ 0,22. No corpo do b05 (79 anos) **persiste com `height` 0,24** e some só voltando a idade a 30: é interação idade avançada × altura baixa. Oculta em repouso; tende a aparecer com a boca aberta ou em expressão | Zero interseções labiais em toda a faixa de estatura e idade suportada, **inclusive em pessoas de baixa estatura**, sem alterar altura ou proporções. `cl-b05` (0,18) e a variante 0,24 continuam como casos de regressão |
| CL-B04 | Interpenetração dos dedos dos pés | **Defeito geométrico prejudicial** | `body_body` entre o 4º e o 5º dedo com `sex_morph` > 0: 28 pares em 0,25, 52–54 em 0,5–0,75, 30 em 1,0 (b02, b04, b06: 22–30). Visível no close-up superior | Zero interseções nos dedos para todo `sex_morph` em [0, 1], com correção local no pé. Não vale esconder com calçado nem colapsar dedos |
| CL-B05 | Relação geométrica entre olhos, órbitas e pálpebras | **Em investigação** (candidato a sobreposição intencional) | `body_part` de 288–350 pares por olho em **todos** os corpos, inclusive no neutro da v0.1A; estrutural e independente dos controles (critérios 1 e 2 atendidos). Nas renderizações a pálpebra cobre o contato (indício do critério 3, não prova). Três local changes (`eyebrows-trans-up`, `{l,r}-eye-height3-incr`) aumentam muito o contato | Medir a profundidade de penetração do globo, a visibilidade do globo através da pálpebra em vistas e aberturas plausíveis e o comportamento sob piscar e olhar. Classificar como intencional só se os quatro critérios forem demonstrados; caso contrário, tratar como defeito |

## Casos de regressão preservados

| Caso | Spec | Fixado por |
|---|---|---|
| Comissuras, homem idoso baixo (`height` 0,18) | `specs/characters/v0.1B/cl-b05-m79-short-slight.json` | `tests/golden.json` (`v0.1B-collection`), `test_v01b_collection.py`, `test_v01b_b05_variant.py` |
| Comissuras persistem com `height` 0,24 | `specs/characters/v0.1B/variants/cl-b05-m79-short-slight-h024.json` | `tests/golden.json` (`v0.1B-variants`), `test_v01b_b05_variant.py` |
| Limiar de altura aos 30 anos e efeito da idade | corpos sintéticos | `test_mouth_corner_intersection_threshold_in_male_height`, `test_mouth_intersection_is_age_times_low_height_interaction` |
| Dedos com `sex_morph` > 0 | corpos sintéticos e b02/b04/b06 | `test_toe_interpenetration_appears_with_female_morph`, contagens golden |
| Olho × órbita estrutural | neutro da v0.1A | `test_eyeball_socket_intersection_is_base_mesh_and_eye_only` |

Quando uma correção mudar uma contagem fixada, o teste deve falhar e a mudança deve ser explicada no commit, como qualquer mudança de asset (AGENTS.md).

## Correção de registro pendente

O texto `known_cause` gravado pelo `anatomy_qc` para as comissuras ("sex_morph 0 with height <= 0.22 (absent from 0.24 up…)") está **incompleto**: vale aos 30 anos e não cobre a interação com a idade. Os registros versionados do `cl-b05` e da variante carregam esse texto. Ele não foi corrigido no código para não alterar o `record.json` original do `cl-b05`, que deve ser preservado. A correção (texto novo, registros regenerados com hashes de GLB inalterados) aguarda decisão do responsável.
