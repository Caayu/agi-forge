# Artefatos v0.2A — Anthropometry Engine (A2B)

Ajustes A2B dos dez objetivos em `specs/goals/v0.2A` (seis de ida e volta a partir dos registros v0.1B, três autorados e um negativo).

- `fits/<grupo>/<id>/`: saída de `agi-forge character fit`, com `<id>.fit.json` (relatório do ajuste), `<id>.spec.json` (spec 0.2.0 resolvida), `<id>.record.json` (registro da geração final), `<id>.glb` (somente quando os critérios de exportação foram atendidos) e `<id>.khronos-validator.json` (glTF-Validator 2.0.0-dev.3.10).
- `blender/<grupo>/`: folhas de inspeção de `tools/blender/run_fit_inspection.py` (Blender 5.3.0, Workbench). Ficam `fit_contact_sheet.jpg` e `blender_inspection.json` por personagem e `fit_collection_sheet.png` por grupo. As renderizações individuais em PNG não são mantidas, como na v0.1B.

Gerados em 2026-11-30 em `out/v02a` (o campo `output_dir` dos relatórios ainda aponta para esse diretório) e copiados sem alteração. Antes do commit, os dez objetivos foram reajustados com o código final; GLB, spec e relatório canônico saíram idênticos byte a byte. Os hashes estão em `tests/golden.json`, bloco `v0.2A-fits`, e são verificados por `tests/test_v02a_fits.py`.

Validação Khronos: os nove GLBs têm 0 erros, 0 avisos e 1 informação (`UNUSED_OBJECT` em `TEXCOORD_0`, a mesma da v0.1B: UV sem textura). O negativo `cl-n01` não exporta GLB (`converged_outside_tolerance`).

`numeric: within_tolerance` não equivale a aprovação anatômica. Seis dos nove corpos exportados mantêm achados `harmful_findings` já conhecidos, que o QC trata como consultivos: cinco têm os 4º/5º dedos dos pés se interpenetrando (CL-B04, todos os corpos de sexo feminino ou misto) e um tem as comissuras labiais (CL-B03, `cl-rt-b05`, o mesmo corpo da v0.1B). Veja `docs/VALIDATION_v0.2A.md`.
