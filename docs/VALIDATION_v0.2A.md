# Validação — Character Lab v0.2A (Anthropometry Engine, A2B)

Todos os números abaixo saem de execuções registradas: `artifacts/v0.2A/fits/*/*/<id>.fit.json`, `artifacts/v0.2A/analysis/a2b_foundation.json` e os relatórios do Khronos ao lado de cada GLB. Ambiente: Windows 11 x86_64, Python 3.12.9, anny 0.6.2, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1. Matemática: [A2B_MATH.md](A2B_MATH.md).

## Resumo

| | Resultado |
|---|---|
| Ida e volta (6 corpos v0.1B, 26 medidas cada) | 6/6 `within_tolerance`; controles recuperados com erro máximo de 1,5e-5 |
| Autorados (3) | 3/3 `within_tolerance` |
| Negativo (1) | `converged_outside_tolerance`, sem GLB, com diagnóstico (comportamento esperado) |
| Orçamento de avaliações | nunca excedido, inclusive com multi-início e diferenças finitas (testado com limites de 1 a 75) |
| Reprodutibilidade | os 10 objetivos reajustados com o código final: GLB, spec e relatório canônico idênticos byte a byte |
| Khronos glTF-Validator 2.0.0-dev.3.10 | 9 GLBs, 0 erros, 0 avisos, 1 info (`UNUSED_OBJECT` `TEXCOORD_0`, a mesma da v0.1B) |
| Blender 5.3.0 | 10 folhas de contato e 3 folhas de coleção em `artifacts/v0.2A/blender` |
| QC anatômico (consultivo) | 6 dos 9 corpos exportados com achados conhecidos: CL-B04 em 5, CL-B03 em 1 |
| Testes | ver §6 |

## 1. Ida e volta

Os objetivos `cl-rt-*` (gerados por `tools/build_roundtrip_goals.py`) pedem as 26 medidas B2A dos registros v0.1B (diagnóstico r2), com idade e sexo fixos e partida em 0,5.

| Personagem | Avaliações | Início escolhido | Erro máx. (tolerâncias) | Erro máx. dos controles × v0.1B |
|---|---|---|---|---|
| cl-rt-b01-m22-lean-tall | 37 | initial | 0,0002 | 5e-6 |
| cl-rt-b02-f26-average | 53 | initial | 0,001 | 1,5e-5 |
| cl-rt-b03-m47-heavy | 53 | initial | 0,0002 | 3e-6 |
| cl-rt-b04-f36-athletic | 56 | initial | 0,0005 | 3e-6 |
| cl-rt-b05-m79-short-slight | 103 | subbox_centre_1 | 0,0005 | 7e-6 |
| cl-rt-b06-f71-heavy | 117 | subbox_centre_5 | 0,0005 | 6e-6 |

Em `b05` e `b06`, a resolução a partir de 0,5 parou fora da tolerância, e o multi-início encontrou a bacia correta. Os `geometry_sha256` diferem dos da v0.1B porque os controles ajustados diferem em até 1,5e-5. São assets novos, com goldens próprios.

## 2. Autorados e negativo

| Objetivo | Alvos | Livres | Avaliações | Estado | Observação |
|---|---|---|---|---|---|
| cl-c01-m34-measured | 4 (estatura, cintura, quadril, ombros) | 4 | 36 | within_tolerance | sem achados anatômicos prejudiciais |
| cl-c02-f52-measured | 3 | 4 | 222 | within_tolerance | CL-B04 |
| cl-c03-x41-measured | 3 | 3 | 110 | within_tolerance (subbox_centre_6) | CL-B04 |
| cl-n01-f52-thigh-not-found | 4 | 4 | 1113 de 1200 | converged_outside_tolerance | 17 resoluções locais; quadril 1029,3 contra 1020 mm e coxa 530,1 contra 560 mm; `muscle` e `proportions` no limite inferior; sem GLB |

O negativo mostra o comportamento exigido: o relatório diz que o solver não encontrou um corpo, não que o corpo não exista, e o GLB não é escrito (`export: not_exported`; o CLI sai com 1).

## 3. Sondagem de fundamento e tolerâncias finais

`tools/probes/a2b_foundation.py` foi refeita com o código final (217 avaliações, 12,3 s, 21,5 ms por avaliação). Os campos que dependem só da geometria (microrrugosidade, curvatura, verificação do passo, sensibilidade ao nível das seções, pares redundantes) são idênticos aos da execução anterior. Mudaram apenas os campos escalados pela tolerância, porque as circunferências passaram de 2 para 5 mm.

- **Resolução**: a relação tolerância/microrrugosidade é ≥ 1953 em todas as medidas (pior caso: `hip_joint_breadth`). As tolerâncias finais ficam três ordens de grandeza acima do ruído do operador.
- **Passo das diferenças finitas**: 1e-3 confirmado (ver [A2B_MATH.md](A2B_MATH.md)).
- **Nível das seções**: a sensibilidade da circunferência à altura do plano de corte chega a 2,2 m/m nos seis corpos. Um deslocamento de ±1 mm do plano muda a cintura em até cerca de 2,2 mm, abaixo da tolerância de 5 mm das circunferências.
- Nos 9 objetivos atingidos, o erro final máximo foi de 0,001 tolerância. As tolerâncias não limitam a precisão do solver; definem o que "atingir" significa.

## 4. Custo

Medido nos relatórios: 21,5–32,5 ms por avaliação depois da primeira. A primeira avaliação de um processo frio inclui a importação e a carga do modelo (13,6 s em `cl-rt-b01`). Ajustes completos (`fit_total_in_process`, que inclui a geração final, o QC e o GLB): 3,7–5,6 s em `rt-b02` a `rt-b06`, 19,2 s em `rt-b01` (o primeiro do processo, com carga fria), 13,1–24,7 s nos autorados (cada grupo rodou num processo próprio) e 61,8 s no negativo (1113 avaliações). Nenhum benchmark extenso foi executado.

## 5. Inspeção

- Khronos: um relatório `<id>.khronos-validator.json` ao lado de cada GLB.
- Blender (`tools/blender/run_fit_inspection.py`): vistas de corpo e rosto e uma tabela de medidas pedidas e obtidas, lida do relatório. Todas as linhas dos 9 corpos exportados aparecem como "yes"; no negativo, 2 de 4.
- QC anatômico: inalterado em relação à v0.1B. CL-B04 (4º/5º dedos dos pés) aparece nos corpos femininos ou mistos `c02`, `c03`, `rt-b02`, `rt-b04` e `rt-b06`; CL-B03 (comissuras labiais) em `rt-b05`, o mesmo corpo da regressão negativa permanente. O A2B não corrige a malha, e o `xfail` estrito do CL-B03 continua.

## 6. Testes

`uv run pytest` (suíte completa, 2026-11-30): **175 aprovados, 1 xfail** em 92,4 s. O xfail é o estrito do CL-B03 (`test_future_fix_removes_mouth_intersection_without_changing_the_body`), mantido de propósito. Novos nesta etapa: `tests/test_anthropometry_goal.py` (contrato), `tests/test_a2b.py` (solver, limites, determinismo, CLI) e `tests/test_v02a_fits.py` (artefatos contra goldens e um reajuste completo).

## 7. Licenciamento

Sem mudança: o A2B usa o mesmo backend (`anny` 0.6.2, rig e topologia `anny`) e não acrescenta dados nem dependências de modelo; SciPy 1.18.1 (BSD-3-Clause) já estava fixado. A confirmação das licenças dos arquivos NAVER (`cached/anny.pth`, `shape_calibration/*.pth`, `keypoints/coco.pth`) continua **pendente**; ver [LICENSING.md](LICENSING.md).

## Reprodução

```powershell
uv run agi-forge character fit specs/goals/v0.2A/roundtrip --out out/v02a/roundtrip
```

```powershell
uv run pytest tests/test_a2b.py tests/test_v02a_fits.py tests/test_anthropometry_goal.py
```
