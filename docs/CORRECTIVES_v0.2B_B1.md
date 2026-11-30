# Corretivos anatômicos — v0.2B, etapa B1 (CL-B03 e CL-B04)

Estado: **implementados, validados regionalmente numa amostra independente, aguardando revisão independente** (30/11/2026). Perfil `agi-forge.correctives.v1`, dados **r2**. Os 65 controles semânticos continuam em rascunho e não deformam nada (B2). Sem push, tag nem release.

Fontes: [investigação](INVESTIGATION_v0.2B_MORPHOLOGY.md) §3 e §7.2, [contrato](MORPHOLOGY_CONTRACT.md) §8. Código: [`correctives.py`](../src/agi_forge/character_lab/correctives.py) (domínio), `anny_backend.corrective_gates` e `AnnyBackend.corrective_data` (backend), [`tools/correctives/`](../tools/correctives) (amostras, gerador, validação, evidências, GLBs, performance). Resultados: [`artifacts/v0.2B/correctives/`](../artifacts/v0.2B/correctives).

## 1. Resumo

| | CL-B04 dedos | CL-B03 comissuras |
|---|---|---|
| Rodada 2 (independente): corpos / com defeito antes | 180 / 134 | 188 / 76 |
| Pares finais nas regiões | **0** | **0** |
| Corpos reprovados | 0 | 0 |
| Deslocamento acumulado máx. (campo + reserva) | 0,72 mm | 0,33 mm no campo labial (0,79 mm no corpo, contando a reserva dos dedos) |
| Variação B2A máx. | 0,017 tolerância | 0,018 tolerância |
| Pares novos em qualquer lugar da malha | 0 | 0 |
| `jawOpen` 0,25 / 0,5 / 1,0 | — | 0 pares, 0 novos |
| Reserva por corpo | 9 corpos | 0 |
| Aprovação **regional** | **sim** | **sim** |
| Continuidade | campo contínuo; **reserva ativa numa zona delimitada, com salto de até 0,28 mm na fronteira** | campo contínuo; reserva não usada |

**Aprovação anatômica completa: não.** Em 77 corpos com o detector completo (dos quais 35 na grade dos dedos e 42 na dos lábios, com os do repositório contados nos dois), `body_body` ficou em 0 depois do perfil e nenhum tipo de interseção aumentou. Mas o contato olho/pálpebra (`body_part`, CL-B05) continua presente em todos os corpos e segue em investigação. Por isso a aprovação é só regional.

## 2. Modelo

```
D(b) = Σ_k g_k(b) · C_k        C_k: deslocamentos esparsos (suporte S × 3), em metros, frame glTF
```

Gates (`anny_backend.CORRECTIVE_GATE_MODELS`), todos produtos dos pesos de interpolação do próprio Anny. O peso feminino é `s = sex_morph` (2 âncoras). Os pesos de altura mínima e máxima são `1 − h` e `h` (2 âncoras). O peso de velhice é `w_old = clip(3·(idade_anny − 2/3), 0, 1)`.

| Corretivo | Bases | Zero quando |
|---|---|---|
| `toes.lateral_separation` (CL-B04) | `s(1−h)`, `s·h`, `4s(1−s)(1−h)`, `4s(1−s)·h` | `s = 0`: **todas as bases são exatamente zero**, nenhuma aritmética é feita e os corpos masculinos ficam bit a bit iguais |
| `lips.commissure_separation` (CL-B03) | `(1−s)(1−h)`, `(1−s)(1−h)·w_old`, `s(1−h)·w_old` | `h = 1`; fora disso é sempre aplicado (decisão 1: contínuo, nunca acionado pelo detector) |

A altura entra no corretivo dos dedos como variável adicional, conforme a investigação. A região dos dedos cobre todos os dedos de cada pé e a da boca cobre 876 vértices (suporte dos alvos `mouth-*`). Os dois corretivos movem só vértices do componente da pele. Os componentes separados (olhos, dentes, língua) têm deslocamento 0,0000 mm. O corretivo dos dedos tem componente vertical nula, e o contato com o chão não muda.

Ordem: macro → corretivos (em float64, no frame glTF, antes da conversão para float32 e antes dos landmarks; o B2A mede a malha corrigida) → detectores regionais → reserva, se preciso → QC.

## 3. Verificação em execução e reserva por corpo

- **Detectores regionais** (`agi-forge.regional-detector.v1`): o teste exato de pares de triângulos do `anatomy_qc`, restrito às regiões (os triângulos de cada pé e os da boca), aplicado às posições float32 exportadas. Cada par recebe a profundidade pelo plano do outro triângulo. O registro traz pares e profundidade em três momentos: antes, depois dos campos e no final.
- **Reserva** (`agi-forge.harmonic-separation.v1`): roda só onde restam pares. Cada vértice atrás do plano do triângulo oposto recebe um alvo ao longo da normal, igual à metade da profundidade mais 0,3 mm. O campo é harmônico dentro da região, zero fora dela, com o eixo vertical fixo nos dedos. É determinística e é registrada (`reserve.used`, iterações, deslocamento).
- **Limite de 1 mm sobre a soma** do campo e da reserva em cada vértice. Status possíveis: `clean`, `corrected_with_reserve`, `failed_residual_intersections` e `failed_displacement_limit`. Com falha, o registro é gravado com o diagnóstico, o QC `corrective_regional_verification` fica `ok: false` e **o GLB não é escrito**.
- O detector completo **não** foi acrescentado ao caminho normal. O `anatomy_qc` consultivo, que já existia na v0.2A, continua rodando como antes.

## 4. Dados, manifesto e recusa

- Gerador `tools/correctives/build_correctives.py` (`agi-forge.corrective-generator.v2`). É determinístico: duas execuções dão arquivos byte a byte iguais (42 s). Há teste de regeneração: `test_regeneration_is_byte_identical`.
- Formato `agi-forge.corrective-field` 1: JSON canônico com arrays em base64 little-endian. Dedos: 1 476 vértices de suporte, 4 bases. Boca: 875 vértices, 3 bases.
- O [manifesto](../src/agi_forge/character_lab/data/correctives/agi-forge.correctives.v1/manifest.json) traz:
  - gerador e algoritmo; backend (`anny` 0.6.2, rig e topologia `anny`);
  - hash da topologia (`agi-forge.topology-hash.v1`) e hash do modelo de origem (template, blendshapes macro, projeção e âncoras);
  - hashes dos arquivos de origem (`cached/anny.pth` e os 22 alvos `mouth-*`);
  - hash de cada corretivo;
  - amostras de treino e validação (r1 e r2); região; deslocamento máximo medido numa grade densa do domínio (dedos 0,72 mm, boca 0,34 mm);
  - resultados do treino; licença (`inherits_inferred_license`).
- **Recusa**: qualquer divergência de backend, topologia, modelo de origem ou hash de arquivo, um arquivo ausente, valor não finito ou índice fora do intervalo gera `CorrectiveDataError` antes de aplicar qualquer coisa. Tudo isso está testado com dados adulterados.

## 5. Amostras e rodadas (registro completo)

As amostras foram fixadas em commits próprios **antes** de cada avaliação ([`samples.py`](../tools/correctives/samples.py)).

1. **Amostra 1** (`11ff3ca`). O treino labial da investigação incluía o próprio corpo fixado `cl-b05` (79 anos, h 0,18). Ele foi trocado por (79, 0,12) antes de qualquer avaliação, para que os corpos fixados fossem validação.
2. **Dados r1** (`03cd8e9`) → **rodada 1** (`ff91e5f`, 440 corpos, 1 157 s). Antes dela houve só uma execução rápida da ferramenta em 10 desses corpos, com os mesmos dados. Resultado:
   - CL-B03 aprovado regionalmente;
   - **CL-B04 reprovado**: 3 corpos com contato entre os dedos 2 e 3 (s 1, h 0,05, de 18 a 66 anos), fora da região dos dedos 4/5; reserva em 28 corpos (todo s = 0,5);
   - contato labial também em corpos femininos ou intermediários com h 0,05 e 90 anos.

   O resumo foi recalculado a partir dos resultados por corpo para separar a reserva por corretivo (erro de relatório, registrado no arquivo).
3. **Amostra 2 e treino r2** (`7f98270`), fixados juntos antes de gerar ou avaliar o r2: grades deslocadas (outros valores de sexo, altura e idade), sem nenhum ponto de treino.
4. **Dados r2** (`0e8b2a7`) → **rodada 2** (independente, 2 005 s) e **regressão** sobre a amostra 1 (já vista, 1 779 s), as duas no commit seguinte. Tabela da seção 1.

Nenhum ajuste foi feito sobre a amostra 2.

| Rodada | Corretivo | Corpos | Com defeito | Pares finais | Reprovados | Acumulado máx. | B2A máx. | Reserva própria |
|---|---|---|---|---|---|---|---|---|
| 1 (r1) | dedos | 198 | 148 | 24 | **3** | 0,80 mm | 0,014 | 28 |
| 1 (r1) | lábios | 242 | 111 | 0 | 0 | 0,71 mm | 0,014 | 0 |
| 2 (r2, independente) | dedos | 180 | 134 | 0 | 0 | 0,72 mm | 0,017 | 9 |
| 2 (r2, independente) | lábios | 188 | 76 | 0 | 0 | 0,79 mm | 0,018 | 0 |
| regressão (r2 na amostra 1) | dedos | 198 | 148 | 0 | 0 | 0,75 mm | 0,018 | 4 |
| regressão (r2 na amostra 1) | lábios | 242 | 111 | 0 | 0 | 0,58 mm | 0,014 | 0 |

Grades (investigação §7.2):
- **Dedos**: s de 0 a 1 em passos de 0,125 × 5 alturas entre 0,05 e 0,95 × 4 idades entre 18 e 90 (rodada 1), mais os 18 corpos do repositório. Na rodada 2, s em {0,0625 … 0,9375, 1} × {0,02, 0,15, 0,4, 0,6, 0,85, 0,98} × {25, 55, 80} anos.
- **Lábios**: sexo {0, 0,25, 0,5} × 7 idades × 8 alturas de 0 a 0,5, com os extremos de músculo, peso e proporções, os dois corpos fixados do CL-B05, o repositório e `jawOpen` 0,25, 0,5 e 1,0. Na rodada 2, sexo {0, 0,125, 0,375, 0,625, 0,875, 1} × {24, 48, 72, 86} anos × 6 alturas, com os extremos.

## 6. Continuidade

- **Campos**: no máximo 0,0005 mm de variação por 0,001 de sexo ou altura e 0,058 mm por ano de idade (`field_continuity`). Os gates são polinômios de pesos contínuos.
- **Reserva**: a continuidade **não** está comprovada só porque o campo é contínuo. A partir de cada corpo que usou a reserva, a ferramenta caminhou ao longo de cada driver até a reserva desligar e localizou a fronteira por bissecção (1e-4). Resultados:
  - a reserva dos dedos está ativa numa zona delimitada, com s entre cerca de 0,53 e 0,74 e altura até cerca de 0,24 (o limite de altura desce com a idade: 0,24 aos 18 anos, 0,19 aos 90);
  - **na fronteira, o deslocamento corretivo muda 0,15–0,28 mm**, contra ≤ 0,0001 mm na mesma distância sem troca. É uma descontinuidade real, pequena e localizada nos dedos 4/5;
  - a reserva labial não foi usada nas amostras r2;
  - experimento de estresse declarado (campo dos dedos × 0,5, fora de produção): salto de 0,26 mm na troca, contra 0,0075 mm sem troca.

Encaminhamento proposto (decisão do revisor): um r3 que enriqueça o treino nessa zona, com nova amostra independente, para dispensar a reserva; ou aceitar o salto de ≤ 0,28 mm, que fica registrado por corpo (`reserve.used`).

## 7. Aparência da boca

As [evidências](../artifacts/v0.2B/correctives/evidence) são capturas da malha real (software render), não ilustrações. Mostram vista frontal, ampliação da comissura com wireframe, vista lateral superior, mapa de |d|, profundidade dos pares por cor, cortes horizontal e sagital ±4 mm em torno da comissura, `jawOpen` 0,5 e vista inferior com as partes separadas.

O que se vê:
- antes, os contornos dos lábios superior e inferior se cruzam na comissura; depois, ficam separados, sem mudar a forma fora dela;
- o deslocamento máximo é 0,27 mm, concentrado na linha de contato dos lábios; os componentes separados (dentes, língua, olhos) têm 0 mm;
- não aparece nenhum par com a boca aberta.

Os rótulos `mouth-*` não foram usados para "consertar" a boca, e a identidade labial não muda. O sorriso das Face Units **não** é tratado: continua como CL-B06 (v0.6).

Os quatro GLBs corrigidos, gerados a partir das specs de `specs/characters/v0.2B/`, estão em `artifacts/v0.2B/correctives/glb/`, com registro, relatório do Khronos e folha de contato do Blender. Todos foram exportados com status `clean` e `body_body` = 0. O Khronos glTF-Validator 2.0.0-dev.3.10 deu 0 erros e 0 avisos em todos, com a mesma nota informativa `UNUSED_OBJECT TEXCOORD_0` dos assets anteriores.

## 8. Performance

Medição de [`performance.json`](../artifacts/v0.2B/correctives/performance.json): mesmo processo, modelo e dados aquecidos, mediana de 5 execuções alternadas.

| Etapa | Tempo |
|---|---|
| Aplicação dos campos | 0,5–0,8 ms |
| Detectores regionais (antes, depois dos campos; 3 regiões) | 0,39–0,40 s |
| Reserva (caso de estresse declarado) | 0,26 s |
| Detector completo (referência; só na validação) | 1,14 s |
| Geração completa v0.2A → 0.3.0 com corretivos | 1,63 → 2,00 s (cl-b02), 1,62 → 2,01 s (cl-b04), 1,66 → 2,06 s (cl-b05) |
| **Razão** | **1,23–1,24×** (meta: ≤ 1,5×) |

Nenhuma regressão acima da meta. O detector "antes" (cerca de metade do custo dos detectores) é só diagnóstico e pode ser desligado se o orçamento apertar.

## 9. Preservação

- Specs 0.1.0/0.2.0 chamam o backend exatamente como antes. Goldens, registros históricos e GLBs não mudaram, e o `xfail` estrito do CL-B03 nas specs 0.2.0 continua.
- Specs 0.3.0 com perfil `none` mantêm a geometria (teste de neutralidade).
- Com o perfil v1, os corpos fixados `cl-b05` (h 0,18 e 0,24) têm 16 → 0 pares na boca e `body_body` = 0 em spec 0.3.0 (testes positivos), com o corpo inalterado.
- Morfologia não neutra continua recusada até a B2.

## 10. Limitações

- Zona de reserva dos dedos com descontinuidade de ≤ 0,28 mm (§6).
- O corretivo labial r2 também atua, com valores pequenos, em corpos femininos sem defeito (`s(1−h)·w_old`). É consequência da continuidade (decisão 1), como já ocorre nos masculinos.
- As grades cobrem o domínio adulto da spec; corpos fora dele não foram testados.
- Os corretivos são deltas de repouso. Expressões e poses (CL-B06, rig) não estão cobertas.
- Os dados derivados herdam a licença **inferida** dos tensores NAVER ([LICENSING.md](LICENSING.md)). Não há autorização comercial.
