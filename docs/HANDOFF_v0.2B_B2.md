# Handoff — Character Lab v0.2B, etapa B2 (Morphology Engine)

Estado: **B2 concluída localmente, aguardando revisão independente e a aprovação visual do responsável** (30/11/2026). Sem push, tag ou release. B3, B4, expressões e NPC-01 não iniciados. Detalhes: [MORPHOLOGY_ENGINE_v0.2B_B2.md](MORPHOLOGY_ENGINE_v0.2B_B2.md).

## Entregue

- **Catálogo v1 congelado** e bloco de morfologia 0.2.0 (o rascunho 0.1.0 continua legível e nunca realizável).
- **51 vínculos validados e 14 recusados explicitamente**, com significado, sinal, região, lado, faixa, integridade em 20 corpos e combinações por região. Dados com hash de cada alvo, conferidos contra a proveniência.
- **Controles prioritários**:
  - `eyes.canthal_tilt` corrigido (o rascunho inclinava o olho para baixo) e validado;
  - `eyes.depth`, `jaw.mandible_width` e `adiposity.abdominal` recusados com evidência;
  - `stomach-pregnant-incr` não é usado.
- **Deformação, assimetria e normalização** no backend, com os alvos MPFB2 (CC0) aplicados como deltas exatos e sem mudar o modelo de produção.
- **Integridade em execução** (`morphology_integrity`, gating) e registro 0.3.0 com `morphology.realization`.
- **Corretivos da B1 sob morfologia**: 234 casos sem falha; salto da reserva de 0,22 mm, dentro do envelope de 0,28 mm.
- **Evidências no Blender** com enquadramento e luz idênticos:
  - 7 rostos no mesmo corpo masculino e 7 no feminino;
  - 8 pessoas contrastantes;
  - atlas de cada controle facial em −/0/+.

  Os 22 GLBs foram validados pelo Khronos com 0 erros e 0 avisos.

## Para a sua aprovação visual

Folhas em `artifacts/v0.2B/morphology/blender/` (`faces_front`, `faces_three_quarter`, `faces_side`, `people_bodies`, `people_faces`) e `artifacts/v0.2B/morphology/atlas/atlas_<região>.jpg`. Ressalvas que já vi:
1. vinco horizontal no alto da testa do rosto `short-round` (combinação);
2. transição abrupta no cotovelo com `muscle.shoulder_arm` +1 (`cl-p01`);
3. nariz e olhos com amplitude pequena depois das reduções; `sharp-upturned` e `asymmetric` ficam perto do neutro;
4. lábios só podem afinar.

A métrica geométrica (média de 3,4–3,7 mm no mesmo corpo, mínimo de 1,0–1,2 mm) não aprova diversidade visual e não atinge o mínimo do critério formal da B4.

## Decisões provisórias que pedem a sua confirmação

1. **Pálpebra/globo (classe CL-B05)**: pares novos aceitos se a pele entrar no máximo 0,3 mm a mais na esfera do globo; pele/pele continua com tolerância zero.
2. **Limite de plausibilidade**: 10 mm por controle de identidade (escolha artística, depois da revisão visual da primeira coleção).
3. **Redução dirigida nas combinações**: cai o extremo do controle culpado e, só sem culpado único, a escala da região (nariz em 0,5625, estrutura corporal em 0,75).

## Regressões e pendências

- **Performance (corrigida)**: a primeira medição deu 1,88–2,15× a v0.2A por causa do QC de integridade. Com o reaproveitamento dos pares do `anatomy_qc` (resultado idêntico em 21/21 casos), a geração com morfologia fica em **1,23–1,35×** (meta ≤ 1,5×); a integridade custa 0,06–0,07 s.
- Os 14 controles recusados viram candidatos no backlog. A cobertura dos corpos de teste é amostral, e a verificação em execução é a garantia final (recusou 2 rostos e 3 pessoas na primeira coleção, que foram reautorados).
- A reserva dos dedos da B1 comprime triângulos a 22–24% da área nos corpos em que atua (registrado; a qualidade da morfologia é julgada antes dos corretivos).

## Testes

`uv run pytest`: **330 aprovados, 1 xfail estrito** (CL-B03), 234 s. Novos testes em `test_morphology_b2.py`: dados de vínculo, decisões prioritárias, proveniência, lado medido, recusas, escala, neutralidade, determinismo, hash adulterado e falha de integridade sem GLB. Adaptados em `test_morphology_contract.py` apenas os testes que documentavam o estado da B0/B1 (catálogo rascunho e recusa de toda morfologia não neutra). O `xfail` histórico e os goldens não mudaram.

## Próximo passo sugerido

Validação anatômica direcionada, com você, sobre o atlas e as folhas; ajustes de faixa conforme a sua aprovação. Depois, o NPC-01 (anatomia de referência congelada), com B3/B4 em paralelo, conforme a proposta aprovada.
