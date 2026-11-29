# Handoff — Character Lab v0.1A

Data: 29/11/2026. Estado: **concluída localmente**, sem push. A v0.1B **não** foi iniciada.

## Entregue
- Ambiente reproduzível (`pyproject.toml` + `uv.lock`, Python 3.12, torch 2.15.0+cpu, anny 0.6.2).
- Pacote `agi_forge` com Character Lab: spec v0.1.0 + JSON Schema, adaptador Anny isolado com allowlist de licença, exportador GLB determinístico, QC geométrico/GLB, preview por software, CLI `agi-forge character generate|validate|preview|compare`.
- Primeiro humano real: [`artifacts/v0.1A/cl-adult-neutral-0001/`](../artifacts/v0.1A/cl-adult-neutral-0001/) (GLB, registro, preview, relatório Khronos).
- Proveniência: [`provenance/anny-0.6.2.manifest.json`](../provenance/anny-0.6.2.manifest.json) (1 559 arquivos com sha256; 1 134 lidos na geração).
- 40 testes (`uv run pytest`, ≈10 s), incluindo duas gerações reais e golden hashes.
- Pesquisa original preservada em `docs/research/sources/` (SHA-256 conferido).

## Como retomar
```powershell
uv sync --extra preview
```
```powershell
uv run pytest
```
```powershell
uv run agi-forge character generate specs/characters/cl-adult-neutral-0001.json --out out/check --preview
```
O `geometry_sha256` deve ser `9e4b4e95…5180b1fe` neste ambiente declarado (ver `tests/golden.json`).

## Pendências e riscos conhecidos
- **Blender não estava instalado** nesta máquina. A inspeção visual foi feita com o preview por software (matplotlib, lendo o GLB do disco), com o Khronos glTF-Validator e com a releitura pelo trimesh. Falta uma inspeção manual no Blender (File › Import › glTF 2.0).
- Licença de `anny/data/cached/anny.pth` e `shape_calibration/*.pth`: Apache-2.0 **inferida** do wheel. Confirmar.
- Os controles `muscle`, `weight`, `height` e `proportions` não têm calibração antropométrica. O adulto default mede 1,90 m.
- O GLB é estático: sem UVs, sem skin/joints, sem morph targets. Os olhos são malhas simples, sem material próprio.

## Próximos passos sugeridos (v0.1B, aguardando aprovação)
1. Variações determinísticas: um pequeno conjunto de specs (sexo, idade, peso, altura) com previews lado a lado e golden hashes.
2. UVs no GLB (o Anny fornece 21 334 coordenadas com seams; exige dividir vértices) e decisão sobre exportar o rig de 104 ossos.
3. Medidas básicas no registro (altura, cintura, volume, massa estimada pelo `anny.Anthropometry`), marcadas como medidas do modelo, não da população.
4. Inspeção no Blender e, se aprovado, um script `bpy` headless de turntable.
