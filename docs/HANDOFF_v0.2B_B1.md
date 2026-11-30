# Handoff — Character Lab v0.2B, etapa B1 (corretivos anatômicos)

Estado: **B1 concluída localmente, aguardando revisão independente** (30/11/2026). A B2 não foi iniciada. Sem push, tag ou release. Detalhes técnicos e números em [CORRECTIVES_v0.2B_B1.md](CORRECTIVES_v0.2B_B1.md).

## Entregue

- **Perfil `agi-forge.correctives.v1` habilitado** para specs 0.3.0 com morfologia neutra. Morfologia não neutra continua recusada até a B2. Specs 0.1.0/0.2.0 não mudaram, e 0.3.0 com `none` mantém a geometria.
- **CL-B04 (dedos)**: corretivo contínuo dirigido pelos pesos do Anny (sexo e altura), restrito aos dedos, sem componente vertical e exatamente zero com `sex_morph = 0`.
- **CL-B03 (comissuras)**: corretivo contínuo e sempre ativo (decisão 1), dirigido por sexo, altura e idade. Dentes, língua e olhos não se movem; o sorriso (CL-B06) não foi tocado.
- **Dados** esparsos, versionados e determinísticos, com manifesto completo e teste de regeneração byte a byte. São recusados quando a topologia, o modelo de origem, o backend ou algum hash diverge.
- **Verificação em execução**: detectores regionais com pares e profundidade, reserva por corpo determinística e registrada, limite de 1 mm sobre a soma do campo e da reserva, e diagnóstico explícito em caso de falha (registro gravado, GLB não escrito).
- **Registro 0.3.0** com os corretivos aplicados, os gates, os deslocamentos, os detectores antes/depois/final, o uso da reserva e o QC `corrective_regional_verification`.
- **Validação** em duas rodadas com amostras fixadas antes, mais a regressão; **evidências visuais** reais; **4 GLBs corrigidos** (Khronos sem erros nem avisos; folhas de contato do Blender); **performance** 1,23–1,24× a v0.2A.
- `LICENSING.md`: os dados derivados herdam a licença inferida da NAVER, sem autorização comercial.

## Resultado em uma linha

Aprovação **regional** dos dois corretivos numa amostra independente: 0 pares, 0 falhas, ≤ 0,72 mm por corretivo, B2A ≤ 0,018 tolerância, nenhum par novo, inclusive com `jawOpen`. **Não** há aprovação anatômica completa, porque o CL-B05 segue em investigação. **Pendência** de continuidade: a reserva dos dedos atua numa zona delimitada e salta até 0,28 mm na fronteira.

## Histórico honesto das rodadas

1. Os dados r1 foram **reprovados** no CL-B04 na rodada 1: contato entre os dedos 2/3 com altura 0,05 e reserva usada em todo s = 0,5. A rodada 1 também revelou contato labial em corpos femininos baixos e idosos.
2. Depois de ver a rodada 1, mudei o treino, os gates e a região dos dedos (dados r2) e fixei **uma nova amostra independente antes de avaliar**. Nada foi ajustado sobre a amostra 2.
3. Antes da rodada 1, troquei um corpo de treino labial herdado da investigação, porque ele era o próprio corpo fixado `cl-b05`, que precisava ser validação.

## Testes

`uv run pytest`: **311 aprovados, 1 xfail estrito** (CL-B03), 162,8 s. Os 285 anteriores foram preservados.

- Novos: 17 de maquinaria (sem Anny), 8 com o Anny e o backend real: positivos para os dois `cl-b05` em 0.3.0 e para o `cl-b04`, pés masculinos bit a bit iguais, continuidade dos gates, dados de outra topologia recusados, falha não publicada e regeneração byte a byte.
- Adaptados: os três testes da B0 que documentavam a indisponibilidade temporária dos corretivos. Além deles, `test_every_recorded_spec_keeps_its_hash` passou a aceitar os registros 0.3.0 novos de `artifacts/v0.2B`, verificando também o hash deles. As garantias sobre os registros 0.1.0/0.2.0 continuam as mesmas, e o teste exige que nenhum registro histórico tenha virado 0.3.0.
- Corrigido durante a verificação: o conjunto "corpos do repositório" das amostras era montado por glob e passou a incluir as specs 0.3.0 novas (`specs/characters/v0.2B`). Agora está fixado nos 18 corpos originais. As rodadas registradas já tinham usado esses 18, e a regeneração voltou a ser byte a byte idêntica.
- O `xfail` estrito histórico do CL-B03 (specs 0.2.0) e os goldens não mudaram.

## Commits desta etapa

`11ff3ca` (amostras 1), `388cd15` (maquinaria e integração), `03cd8e9` (gerador e dados r1), `ff91e5f` (rodada 1), `7f98270` (amostras 2 e treino r2), `0e8b2a7` (dados r2), `cddc43f` (rodada 2 e regressão), `8bfc177` (evidências, GLBs, performance e fixação dos corpos do repositório), `3824f2c` (testes com o Anny), `b29de73` (documentação) e o commit que registra estes hashes.

## Para a revisão independente

1. **Zona de reserva dos dedos** (s ≈ 0,53–0,74, h ≤ ≈ 0,24): aceitar o salto de ≤ 0,28 mm ou pedir um r3 (treino na zona e nova amostra independente).
2. **Mudanças de contrato** feitas antes de qualquer asset do perfil: a região do CL-B04 passou a cobrir todos os dedos, e a condição de zero do CL-B03 passou a ser `h = 1`.
3. **Corretivo labial em corpos femininos sem defeito** (efeito do gate `s(1−h)·w_old`): pequeno e contínuo, como já ocorria nos masculinos.
4. **Avaliação visual**: [`artifacts/v0.2B/correctives/evidence/`](../artifacts/v0.2B/correctives/evidence) (folhas antes/depois) e [`glb/`](../artifacts/v0.2B/correctives/glb) (GLBs e folhas do Blender).

## Decisões registradas (revisão da B1)

- Amplitudes de assimetria 0,25 (rosto) e 0,10 (membros): aprovadas provisoriamente. O índice por região fica para a B4.
- Critérios de diversidade: métricas geométricas, não garantia de diversidade perceptiva.
- NPC-01 aprovado; implementação só depois da B2 e de uma validação anatômica direcionada.
- B2 deve investigar especialmente `eyes.canthal_tilt`, `eyes.depth`, `jaw.mandible_width` e `adiposity.abdominal`. O uso de `stomach-pregnant-incr` como gordura abdominal **não está aprovado** sem validação anatômica.

## Escopo sugerido da B2 (não iniciada)

Validar o significado, o sinal e a faixa de cada vínculo, com prioridade para os quatro controles acima. Medir as faixas validadas, carregar os alvos de assimetria com hash, implementar a normalização de escala (medida `head_height`, B2A v2 aditivo) e a deformação dos controles. Retestar os corretivos com morfologia não neutra: os corretivos foram treinados só com o corpo macro, e o detector com reserva é a rede de segurança.

## Riscos

- Os corretivos podem não bastar com morfologia não neutra (B2); a reserva e o limite acumulado tratam o caso, mas com descontinuidade.
- Determinismo garantido só no ambiente declarado (Windows x86_64, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1).
- Licença dos tensores NAVER ainda inferida.
