# Handoff — Character Lab v0.2A (Anthropometry Engine, A2B)

Estado: **v0.2A concluída localmente** (sem push nem tag). A v0.2B não foi iniciada e a AGI Engine não foi alterada.

## Entregue

- **Contrato de objetivo** `agi-forge.character-lab.anthropometry-goal` 0.1.0 ([schema](../schemas/anthropometry-goal-0.1.0.schema.json), `character_lab/anthropometry_goal.py`). Idade e `sex_morph` são fixos. Também define a referência, os controles livres e travados, os limites, os alvos com unidade, tolerância e peso, a regularização e o orçamento de avaliações.
- **Solver A2B** `agi-forge.a2b.v1` (`character_lab/a2b.py`): mínimos quadrados regularizados com limites (SciPy `trf`), Jacobiano por diferenças progressivas (passo 1e-3), multi-início determinístico `subbox_centres.v1` e orçamento global de avaliações. A matemática está em [A2B_MATH.md](A2B_MATH.md).
- **Ajuste ponta a ponta** (`character_lab/fit.py`, CLI `agi-forge character fit`): spec 0.2.0 resolvida, geração final pelo mesmo `generate()`, B2A, QC anatômico consultivo, GLB somente quando os critérios de exportação são atendidos e relatório `<id>.fit.json`.
- **Dez objetivos** em `specs/goals/v0.2A`: seis de ida e volta (dos registros v0.1B), três autorados e um negativo. Os artefatos estão em `artifacts/v0.2A` ([README](../artifacts/v0.2A/README.md)) e os goldens no bloco `v0.2A-fits` de `tests/golden.json`. Os goldens anteriores não mudaram.
- **Validação**: [VALIDATION_v0.2A.md](VALIDATION_v0.2A.md).

## Como inspecionar

```powershell
uv run agi-forge character fit specs/goals/v0.2A/roundtrip --out out/v02a/roundtrip
```

```powershell
uv run python tools/blender/run_fit_inspection.py artifacts/v0.2A/fits/roundtrip out/v02a-blender/roundtrip
```

```powershell
uv run python tools/probes/a2b_foundation.py out/analysis
```

Códigos de saída de `fit`: 0 quando todos os objetivos ficam dentro da tolerância com GLB escrito, 1 quando algum fica fora da tolerância, atinge o limite de avaliações ou não exporta, e 2 para erro de entrada.

## Commits desta etapa

`bf81d20` (checkpoint: solver, CLI e objetivos), `e48ec33` e `19bd3de` (testes do A2B e do orçamento), `335d470` (artefatos, goldens, Khronos e Blender), `0bcfd7e` (sondagem refeita), `5adf3ab` e o commit seguinte (documentação). Suíte completa: 175 aprovados e 1 xfail estrito (CL-B03).

## Pendências e decisões para o responsável

1. **Licenças NAVER** (inalterado desde a v0.1B): `cached/anny.pth`, `shape_calibration/*.pth` e `keypoints/coco.pth` continuam com Apache-2.0 **inferida**. O A2B usa o mesmo backend e não acrescenta dados. Sem autorização comercial definitiva até a confirmação.
2. **Limitações anatômicas conhecidas** (inalteradas): o A2B escolhe controles e não corrige a malha. Seis dos nove corpos exportados mantêm achados consultivos `harmful_findings`: CL-B04 (dedos dos pés) em cinco e CL-B03 (comissuras labiais) em `cl-rt-b05`. O `xfail` estrito do CL-B03 (`tests/test_v01b_b05_variant.py`) continua em vigor.
3. **Medidas não são ISO 7250-1**: os alvos são medidas B2A do modelo em pose A de repouso. Não há calibração contra antropometria de pessoas.
4. **Idade e sexo fixos**: o solver não os ajusta nesta versão. Se a v0.2B precisar disso, o schema tem de subir de versão.
5. **Unicidade**: o relatório traz a identificabilidade local (valores singulares). Com poucos alvos, a regularização escolhe entre várias soluções; isso está documentado e não é um defeito.

## Riscos conhecidos

- O objetivo não é convexo, e o multi-início por centros de sub-caixas é heurístico. `converged_outside_tolerance` não prova que o alvo seja inalcançável.
- Determinismo garantido apenas no ambiente declarado (Windows x86_64, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1).
- O campo `output_dir` dos relatórios em `artifacts/v0.2A` aponta para `out/v02a`, onde foram gerados.

## Próximos passos sugeridos (aguardando aprovação)

- v0.2B (não iniciada): decidir o escopo com o responsável no Knowlogy (`CHARACTER_LAB.md`).
