# Contrato de morfologia — spec 0.3.0 (v0.2B, etapa B0)

Estado: **contratos implementados (B0); corretivos implementados e validados regionalmente (B1, ver [CORRECTIVES_v0.2B_B1.md](CORRECTIVES_v0.2B_B1.md)); Morphology Engine implementada (B2, ver [MORPHOLOGY_ENGINE_v0.2B_B2.md](MORPHOLOGY_ENGINE_v0.2B_B2.md)): catálogo v1 congelado, bloco 0.2.0, 51 controles validados e 14 recusados explicitamente** (30/11/2026). Fundação: [INVESTIGATION_v0.2B_MORPHOLOGY.md](INVESTIGATION_v0.2B_MORPHOLOGY.md), aprovada pelo responsável com as decisões listadas na seção 1. Código: [`morphology.py`](../src/agi_forge/character_lab/morphology.py) (domínio), [`spec.py`](../src/agi_forge/character_lab/spec.py) (spec 0.3.0 e migração), [`backends/anny_morphology.py`](../src/agi_forge/character_lab/backends/anny_morphology.py) (adaptador-rascunho), [schema 0.3.0](../schemas/character-spec-0.3.0.schema.json). Testes: [`test_morphology_contract.py`](../tests/test_morphology_contract.py) (108, sem Anny) e [`test_spec_030_neutrality.py`](../tests/test_spec_030_neutrality.py) (2, com Anny).

O que a B0 **não** faz: nenhuma deformação, nenhum corretivo aplicado, nenhum limite validado. Todo pedido não neutro, e todo pedido com corretivos, é recusado antes de o backend rodar (`MorphologyNotRealizable`), sem gravar arquivos.

---

## 1. Decisões do responsável incorporadas

| # | Decisão | Onde está no contrato |
|---|---|---|
| 1 | Corretivo labial contínuo, sempre ativo na nova versão | `CorrectiveDef.activation = "continuous"` para CL-B03 e CL-B04 no perfil `agi-forge.correctives.v1`; nunca acionado por detector. A validação sem regressão é critério da B1 (§8). |
| 2 | `xfail` estrito do CL-B03 preservado nas specs 0.2.0; testes positivos em 0.3.0 depois | O `xfail` não mudou. Na B0, o mesmo corpo em 0.3.0 com corretivos é **recusado** explicitamente (`test_cl_b03_pinned_bodies_with_correctives_are_refused_until_b1`); a B1 troca esse teste por testes positivos. |
| 3 | Direção dos critérios de diversidade e das faixas de assimetria | `DIVERSITY_CRITERIA` e `ASYMMETRY_CRITERIA` (§7), fixados por teste. Mudança de valor = decisão do responsável registrada aqui, nunca ajuste para teste passar. |
| 4 | Eixos `race` excluídos | Nenhum controle étnico no catálogo; chaves com `race`, `ethnic`, `african`, `asian` ou `caucasian` são recusadas com mensagem própria. O backend continua com os eixos fixos em 1/3. |
| 5 | Interpenetração labial no sorriso → backlog v0.6 | [BACKLOG_CHARACTER_LAB.md](BACKLOG_CHARACTER_LAB.md), item CL-B06. |
| 6 | Camada semântica própria e normalização por dimensões anatômicas | Catálogo neutro (§3) e `scale_normalization` (§4). |
| 7 | Conjuntos de compensação anatômicos explícitos | `COMPENSATION_SETS` (§5). |

---

## 2. Spec 0.3.0 e separação das camadas

```json
{
  "schema": "agi-forge.character-lab.character-spec",
  "schema_version": "0.3.0",
  "character_id": "…", "seed": "…", "backend": {…}, "body": {…},
  "body_variation": {…}, "export": {…},
  "correctives": {"profile": "none"},
  "morphology": {
    "schema": "agi-forge.character-lab.morphology",
    "version": "0.1.0",
    "catalog": "agi-forge.morphology-catalog.v1-draft.1",
    "scale_normalization": "anatomical_dimension.v1",
    "controls": {"nose.dorsum_convexity": 0.4, "eyes.size": -0.3},
    "asymmetry": {"eyes.size": 0.1, "asymmetry.nose_deviation": -0.2},
    "compensation_sets": ["soft_tissue.adiposity"]
  },
  "pose": "rest"
}
```

- `correctives` é **obrigatório** na 0.3.0: a escolha de corretivos nunca fica implícita.
- `morphology` é **opcional**. Ausente = neutro. Presente com todos os valores em 0 = neutro, mas é um pedido diferente (outro `spec_sha256`), porque a spec registra o que foi escrito.
- O bloco tem versão própria (`version`), independente da spec, para crescer (ex.: amostragem semeada na B4) sem mexer no resto.

| Camada | O que é | Quem controla | Pode ser compensada? |
|---|---|---|---|
| Antropometria | Medidas B2A (saída) e alvos de um objetivo (entrada do A2B) | `body` (macro) + controles `frame` | — (são as restrições) |
| `frame` | Proporções esqueléticas: comprimentos de segmento, larguras | `morphology.controls` | sim, só pelo conjunto do mesmo segmento |
| `soft_tissue` | Músculo e adiposidade regionais: a "condição" do corpo | `morphology.controls` | sim, só pelos conjuntos de tecido mole |
| `identity` | Rosto, orelhas e assimetria: o que torna a pessoa reconhecível | `morphology.controls` e `asymmetry` | **nunca**; nenhum solver mexe |

Medidas não são parâmetros de morfologia. A antropometria entra como alvo num objetivo (contrato `anthropometry-goal`; a versão 0.2.0, com morfologia, é da B3).

---

## 3. Controles semânticos

**Domínio**: adimensional, `[-1, 1]`, neutro `0`, limites inclusivos. `+1`/`−1` significam o extremo **validado** do catálogo no sentido de `meaning`, depois da normalização de escala. Valores fora do domínio são recusados na leitura; nada é truncado. `-0.0` vira `0.0` para que pedidos iguais tenham o mesmo hash.

**Limites validados**: `validated_range = None` em todos os 65 controles (46 de identidade, 10 `frame`, 9 `soft_tissue`; 38 de linha média, 23 bilaterais, 4 antissimétricos). Eles serão medidos na B2 (extremos e combinações por região sem interseção nova e sem falha de QC, investigação §7.2 item 5). Até lá nenhum adaptador realiza valor diferente de zero.

**Catálogo** `agi-forge.morphology-catalog.v1-draft.1` (status `draft`; vira `…catalog.v1` ao ser congelado na B2; qualquer mudança antes disso sobe o número do rascunho):

| Camada | Região | Controles |
|---|---|---|
| identity | craniofacial | `head_width`, `head_depth`, `head_height`*, `occiput_depth` |
| identity | forehead / brow | `forehead.height`*, `forehead.projection`, `forehead.temple_width`, `brow.ridge_projection`, `brow.height`, `brow.angle` |
| identity | eyes | `spacing` (linha média); `size`, `depth`, `canthal_tilt`, `aperture`, `upper_lid_fold`, `epicanthal_fold`, `vertical_position` (bilaterais) |
| identity | nose | `length`, `projection`, `dorsum_convexity`, `bridge_width`, `base_width`, `alar_flare`, `tip_rotation`, `tip_width` |
| identity | lips | `mouth_width`, `upper_volume`, `lower_volume`, `philtrum_depth`, `cupids_bow` |
| identity | chin_jaw | `chin.projection`, `chin.height`, `chin.width`, `jaw.mandible_width`, `jaw.prognathism` |
| identity | cheeks / ears | `zygomatic_prominence`, `malar_volume`; `ears.size`, `protrusion`, `lobe_size`, `vertical_position` (bilaterais) |
| identity | desvios (só assimetria) | `asymmetry.nose_deviation`, `mouth_tilt`, `jaw_deviation`, `brow_height` |
| frame | tronco, pescoço, membros | `shoulder_breadth`, `torso_length`*, `neck_length`*, `pelvis_width`; `upper_arm_length`, `forearm_length`, `thigh_length`*, `shank_length`*, `hand_size`, `foot_size` (bilaterais) |
| soft_tissue | músculo | `shoulder_arm` (bilateral), `chest`, `back`, `leg` (bilateral) |
| soft_tissue | adiposidade | `abdominal`, `gluteofemoral`, `upper_limb` (bilateral), `lower_leg` (bilateral), `submental` |

\* `stature_coupled`: muda a estatura B2A (investigação §2.3). Com estatura como alvo, a B3 compensa por `height` ou bloqueia; sem objetivo, o registro lista esses controles em `stature_coupled_requested`.

Limitações conhecidas do catálogo: `jaw.mandible_width` é aproximação de superfície (o modelo não tem ângulo goníaco nem mandíbula como osso); a semântica de cada vínculo com o Anny ainda não foi verificada; `brow.height` e `eyes.aperture` tendem a aumentar o contato olho-pálpebra (CL-B05) e devem ter faixas estreitas.

---

## 4. Assimetria bilateral e normalização de escala

**Bilaterais**: o valor simétrico `s` fica em `controls` e o antissimétrico `a` em `asymmetry`. Lado esquerdo do personagem = `s + a`, direito = `s − a` (glTF: +X é a esquerda do personagem). Regras: `|a| ≤ asymmetry_limit` do controle; `|s| + |a| ≤ 1` (senão `IncompatibleMorphologyError`, código `side_outside_domain`). Inverter o sinal de `a` espelha os coeficientes do backend (testado).

**Antissimétricos** (`asymmetry.*`): desvio de uma estrutura da linha média; só existem em `asymmetry`, positivo para a esquerda do personagem. **Linha média** não aceita assimetria.

**Fora da v0.2B**: assimetria de tronco (o alvo do modelo move 4 600 vértices até 20 mm) e de mamas.

**Normalização** (`scale_normalization`):

- `anatomical_dimension.v1` (padrão): o coeficiente do backend de um controle é multiplicado por `D(corpo) / D(referência)`, com `D` medido no corpo só com os controles macro. Dimensões: `head_height` (vértice ao mento, m) para todo controle de identidade; `stature` (B2A, m) para `frame` e `soft_tissue`. O corpo de referência é fixado na B2.
- `none`: sem normalização (deltas absolutos do backend; uso diagnóstico).

Motivo: os deltas do Anny são absolutos (mesmos milímetros em qualquer corpo, investigação §2.1), e a cabeça cresce com estatura^0,63. Sem normalização, "nariz +0,5" seria proporcionalmente maior numa cabeça pequena. É escolha de projeto a validar com revisão humana.

---

## 5. Conjuntos de compensação anatômica

Usados apenas dentro de um ajuste antropométrico (B3). Cada conjunto declara membros, os grupos de alvos B2A que absorve (`anthropometry_goal.TARGETS[*].group`) e a justificativa.

| Conjunto | Membros | Absorve |
|---|---|---|
| `soft_tissue.adiposity` | os 5 controles `adiposity.*` | cintura, quadril, coxa, volume, área |
| `soft_tissue.muscle` | os 4 controles `muscle.*` | coxa, volume, área |
| `frame.upper_limb` | braço, antebraço, mão | comprimentos do braço e do antebraço |
| `frame.lower_limb` | coxa, perna, pé | estatura, alturas do quadril e do joelho, comprimentos da coxa e da perna |
| `frame.trunk` | tronco, pescoço, ombros, pelve | estatura, altura e largura dos ombros, largura do quadril |

Invariantes (testados): nenhum membro é de `identity`; cada membro pertence à camada do próprio conjunto; os conjuntos são disjuntos; todo controle `frame` ou `soft_tissue` pertence a exatamente um conjunto. Pedir um conjunto que contém um controle que o próprio pedido define (inclusive só pela assimetria) é incompatível: `compensation_overlaps_intent`. Sem objetivo antropométrico, o conjunto fica registrado como inativo, com o motivo.

---

## 6. Precedência e pedidos incompatíveis

Ordem (a primeira vence), em `PRECEDENCE`:

1. **domínio**: fora do domínio ou do catálogo ⇒ recusado na leitura;
2. **corpo fixo**: `age_years` e `sex_morph` nunca mudam por morfologia, compensação ou solver;
3. **identidade**: aplicada exatamente como pedida; nunca compensada nem resolvida;
4. **alvos antropométricos**: com objetivo, as medidas dentro da tolerância são restrição forte, atendida só pelos controles macro livres do objetivo e pelos conjuntos declarados;
5. **intenção morfológica** (`frame`, `soft_tissue`): mantida em ≥ `MIN_INTENT_RETENTION` = 0,8 do valor pedido (investigação §7.2 item 7); a compensação nunca mexe num controle pedido;
6. **incompatível**: se 4 e 5 não cabem juntos, o resultado é `incompatible_request`, com resíduos e retenção; nenhum lado é descartado em silêncio.

Ordem de avaliação da geometria (`EVALUATION_ORDER`): macro → morfologia → assimetria → corretivos → QC regional → antropometria.

| Situação | Tratamento na B0 |
|---|---|
| Valor fora de `[-1, 1]`, NaN, ±∞, booleano, texto | `MorphologyError` (é um `SpecError`); CLI sai com 2 |
| Controle desconhecido, chave étnica, antissimétrico em `controls`, linha média em `asymmetry` | `MorphologyError` |
| `|s| + |a| > 1` | `IncompatibleMorphologyError("side_outside_domain")` |
| Conjunto de compensação sobre controle pedido | `IncompatibleMorphologyError("compensation_overlaps_intent")` |
| Spec 0.1.0/0.2.0 com `morphology` ou `correctives` | recusada (`unknown keys`); só a migração leva à 0.3.0 |
| Pedido válido não neutro, ou com `agi-forge.correctives.v1` | `MorphologyNotRealizable` com a lista de bloqueios, antes de criar diretórios ou rodar o backend; o lote inteiro é recusado antes do primeiro personagem; CLI sai com 1 |
| Estatura-alvo com controle acoplado à estatura; retenção < 0,8 | dependem de um objetivo: verificados no objetivo 0.2.0 (B3) |

---

## 7. Critérios aprovados (decisão 3)

### Diversidade facial (`DIVERSITY_CRITERIA`, status `approved`)

| Critério | Métrica | Unidade | Valor |
|---|---|---|---|
| tamanho da coleção | rostos na coleção de referência, todos no **mesmo corpo** | contagem | ≥ 10 |
| forma da cabeça, média | RMS residual após Procrustes de similaridade sobre os vértices da cabeça, média dos pares | mm | ≥ 3,0 |
| forma da cabeça, mínimo | mesma métrica, menor par | mm | ≥ 1,5 |
| limiar regional | RMS regional que conta como contribuição | mm | ≥ 1,0 |
| cobertura regional | regiões de `DIVERSITY_REGIONS` (nariz, lábios, olhos, orelhas, queixo/mandíbula, maçãs, testa, sobrancelhas) com contribuição em algum par | regiões | ≥ 5 de 8 |

Justificativa: referências medidas na investigação — seis presets autorais num corpo: média 2,54 mm, mínimo 1,49 mm; seis personagens v0.1B com corpos diferentes: 2,73 e 0,13 mm (CL-B01). Os limiares pedem diversidade acima dos presets, vinda só do rosto.
Limitações: o Procrustes remove escala, então a diferença de tamanho da cabeça não conta; a métrica é geométrica, não perceptiva, e por isso a revisão humana continua obrigatória; as regiões vêm do suporte dos controles do backend, não de landmarks anatômicos.

**Revisão da B1 (responsável):** os critérios iniciais de diversidade estão aprovados como **métricas geométricas, não como garantia de diversidade perceptiva**. As amplitudes de assimetria de 0,25 (rosto) e 0,10 (membros) estão aprovadas **provisoriamente** (`approved_provisional`). O índice de assimetria por região será definido na B4.

### Assimetria (`ASYMMETRY_CRITERIA`)

| Critério | Unidade | Valor | Status | Justificativa |
|---|---|---|---|---|
| amplitude no rosto | normalizada | \|a\| ≤ 0,25 | aprovado provisoriamente (B1) | escolha artística: a peso 1, os alvos de assimetria do modelo movem 0,9–10,5 mm no rosto, o que a investigação julgou excessivo |
| amplitude nos membros | normalizada | \|a\| ≤ 0,10 | aprovado provisoriamente (B1) | escolha artística: diferenças de segmento inteiro são visíveis e afetam a simetria do rig |
| piso do índice | mm | > 0,01 quando há assimetria pedida | provisório | piso numérico: os corpos atuais medem 0,0 (máx. 0,0026 mm RMS no cl-b04) |
| faixa do índice por região | mm | **pendente** | `pending_B4` | a investigação não propôs números e nenhuma fonte publicada foi verificada; definir após a primeira coleção semeada e a revisão humana |
| interseções novas | pares | = 0 | aprovado | investigação §7.2 item 8 |

Índice de assimetria: RMS de `|p − M(p)|/2` por região, com `M` o espelho em X = 0 pelo mapa de vértices (erro 0,0 mm medido). Limitações: não separa assimetria de forma e de posição; depende do mapa de espelho da topologia; amplitudes são **escolhas artísticas**, não estatística populacional (o Knowlogy proíbe inventar médias e covariâncias).

---

## 8. Corretivos anatômicos

| Perfil | Corretivos |
|---|---|
| `none` | nenhum (geometria da 0.2.0) |
| `agi-forge.correctives.v1` | `toes.lateral_separation` (CL-B04) e `lips.commissure_separation` (CL-B03) |

Contrato de cada corretivo (`CorrectiveDef`): defeito tratado, região, ativação **contínua**, controles macro que dirigem o gate (nunca controles de morfologia), condição em que é exatamente zero, deslocamento máximo ≤ 1,0 mm, variação de B2A ≤ 0,05 tolerância e verificação em execução (detector regional; resíduo ⇒ separação por corpo determinística e registrada).

| Corretivo | Gate (investigação §3) | Zero quando |
|---|---|---|
| CL-B04 dedos (região `foot.toes`; até a rodada 1 eram só os dedos 4/5) | `s(1−h)`, `s·h`, `4s(1−s)(1−h)`, `4s(1−s)·h` (dados r2) | `sex_morph = 0` (masculinos bit a bit iguais) |
| CL-B03 comissuras | `(1−s)(1−h)`, `(1−s)(1−h)·w_old`, `s(1−h)·w_old` (dados r2) | `height = 1`; senão sempre aplicado (decisão 1) |

**Mudanças de contrato na B1** (antes de qualquer asset do perfil): a região do CL-B04 passou de `foot.toes_4_5` para `foot.toes`, porque a rodada 1 encontrou contato entre os dedos 2 e 3 com s 1 e altura 0,05, e o critério do backlog cobre "os dedos"; a condição de zero do CL-B03 passou de `(1−s)(1−h) = 0` para `h = 1`, porque a rodada 1 encontrou contato labial também em corpos femininos baixos e idosos.

Dados, validação, continuidade, evidências e performance: [CORRECTIVES_v0.2B_B1.md](CORRECTIVES_v0.2B_B1.md). Resultado da B1: aprovação **regional** dos dois corretivos numa amostra independente; aprovação anatômica completa não concedida (CL-B05 em investigação); reserva dos dedos com salto de até 0,28 mm numa zona delimitada.

---

## 9. Adaptador de backend e independência do Anny

- O domínio define o protocolo `MorphologyAdapter` (`plan(morphology, corrective_profile) → MorphologyPlan`). O plano traz adaptador, versão, catálogo, perfil, `realizable`, `blockers`, as dimensões de escala que o backend terá de medir e um `backend_parameters` opaco.
- `backends.get_morphology_adapter("anny")` devolve o `AnnyMorphologyAdapter` 0.1.0-draft. Ele **não importa** `anny`. Contém a tabela de vínculos-rascunho (controle → rótulos `local_change` do Anny ou alvos de assimetria do MPFB2, com sinal) e a função pura `translate`: linha média `w·m`; bilateral `w·(s ± a)` nos rótulos `l-`/`r-`; antissimétrico no alvo `-l` (a > 0) ou `-r` (a < 0).
- Verificado por teste: os vínculos cobrem exatamente o catálogo; todo nome existe na lista de rótulos do modelo gravada pela sondagem (256 rótulos, 62 alvos); nenhum rótulo é compartilhado entre controles; os coeficientes ficam em `[-1, 1]`. **Não verificado**: significado, sinal e faixa de cada vínculo (B2).
- Nenhum identificador interno do Anny aparece no schema 0.3.0, em `morphology.py`, em `spec.py`, no catálogo, nos conjuntos, nos corretivos ou nos critérios (teste com a lista real de nomes e com padrões `-incr`, `-decr`, `asym-`, `measure-`, `l-…-`). O registro coloca os coeficientes do backend fora da seção de morfologia.
- Outro backend entra com seu próprio adaptador que declara os catálogos e perfis suportados. Um catálogo que ele não realiza é recusado no plano, não ignorado.

---

## 10. Migração explícita

`migrate_spec(spec, "0.3.0", corrective_profile="none")` e `agi-forge character migrate <spec> [--corrective-profile …] [--out arquivo]`.

- Mantém identificador, seed, backend, corpo, variação, exportação e pose. Na 0.1.0, os padrões implícitos viram explícitos (`body_variation` amplitude 0, `export.texcoords` falso: o perfil `static-v1` continua).
- Não acrescenta `morphology`. Com `corrective_profile="none"` o relatório diz `geometry_preserving: true`. Outro perfil é declarado como mudança de geometria.
- Determinística (mesma entrada ⇒ mesma spec e mesmo relatório); recusa entrada já 0.3.0 e destino desconhecido; a CLI nunca sobrescreve o arquivo de origem.
- Carregar uma spec antiga **não** a migra: specs 0.1.0/0.2.0 continuam lidas, serializadas e com hash como antes (verificado nos 25 registros com spec em `artifacts/`).
- **Neutralidade medida**: a spec v0.1A (0.1.0) e a `cl-b05` (0.2.0) migradas geram o mesmo `geometry_sha256` dos goldens; o `cl-b05` continua com os 16 pares do CL-B03 (sem correção silenciosa).

---

## 11. Diagnósticos e rastreabilidade

Uma spec 0.3.0 gera registro **0.3.0** (specs anteriores continuam com 0.2.1): o registro 0.2.1 mais a seção `morphology`, com versão do contrato, presença e neutralidade, catálogo e status, normalização, pedido por camada (`symmetric`/`antisymmetric`), valores por lado, controles acoplados à estatura, compensação (conjuntos, ativa ou não, motivo), corretivos (perfil, declarados, aplicados), plano do adaptador (sem os coeficientes do backend) e `geometry_effect`. O `seed_usage` não muda: a morfologia da B0 não consome streams; a amostragem semeada (`morphology.*.v1`) é da B4.

---

## 12. Extensibilidade (sem implementação)

| Futuro | Como o contrato acomoda |
|---|---|
| Refinamento, subdivisão, outras resoluções e LODs | Controles semânticos, não por vértice; o plano é do adaptador, que pode ter uma tabela por topologia. Corretivos são dados por topologia, com hash. |
| Rig corporal e facial | No Anny, os local changes também movem as juntas (investigação §2.1); a camada `frame` já separa o que é esqueleto. |
| Corretivos de expressão (v0.6, CL-B06) | Novo perfil de corretivos, versionado, com outro tipo de driver. |
| Identidade visual e envelhecimento | `identity` fica estável; envelhecimento estrutural (CL-B02) e aparência entram como camadas próprias, não como controles de identidade. |
| Materiais humanos | Fora da geometria; `TEXCOORD_0` já existe. |
| AGI Motion / AGI Engine | O registro rastreia o pedido, o plano e os hashes; a exportação para runtime continua sendo o GLB validado. |

Nenhum desses sistemas tem tipo, pacote ou campo reservado nesta etapa.

## 13. Mudanças da B2

- Catálogo `agi-forge.morphology-catalog.v1` congelado (mesmos 65 nomes); bloco de morfologia 0.2.0 ↔ catálogo v1, 0.1.0 ↔ rascunho (legível, nunca realizável). Enumerações do schema 0.3.0 estendidas de forma aditiva.
- Limites validados por backend (dados `anny-bindings.v1.json`); `validated_range` continua `None` no domínio. +1/−1 = extremo validado do sentido, após o limite de plausibilidade e as reduções por combinação.
- Significados ajustados antes do congelamento: `brow.angle` (vínculo com sinal invertido, medido) e `eyes.upper_lid_fold` ("sulco palpebral mais alto").
- QC `morphology_integrity` (gating): nenhum par novo pele/pele; contato pálpebra/globo com aumento de profundidade ≤ 0,3 mm; nenhuma dobra/agulha nova e área 0,25–4 avaliadas na morfologia antes dos corretivos. Falha ⇒ registro sem GLB.
- Normalização `anatomical_dimension.v1` implementada com altura da cabeça por vértices fixos (vértice 881, mento 991) e estatura (máx. Y), no corpo macro; B2A v2 não foi necessário.
