# Handoff — Character Lab v0.1B (Human Parametrization)

Data: 29/11/2026. Estado: **concluída localmente**, commits locais sobre `497d5a0`, **sem push, sem tag**. A v0.2 **não** foi iniciada. A AGI Engine não foi tocada.

## Entregue

| Item | Onde |
|---|---|
| Seis personagens adultos reais (GLB com UV + GLB quadriculado de diagnóstico, registros, relatórios Khronos, previews, inspeção Blender neutra e UV) | [`artifacts/v0.1B/characters/`](../artifacts/v0.1B/characters/) |
| Specs | [`specs/characters/v0.1B/`](../specs/characters/v0.1B/) (spec 0.2.0, [schema](../schemas/character-spec-0.2.0.schema.json)) |
| Folhas de contato da coleção (enquadramento e luz idênticos) | [`collection_contact_sheet.png`](../artifacts/v0.1B/collection_contact_sheet.png), [`collection_uv_checker_sheet.png`](../artifacts/v0.1B/collection_uv_checker_sheet.png) |
| Medidas B2A com método, unidade e limitações | campo `anthropometry` de cada registro; [VALIDATION §3](VALIDATION_v0.1B.md#3-medidas-antropométricas-iniciais-b2a) |
| QC anatômico (auto-interseção, dobras) e close-ups | campo `anatomy_qc`; [`artifacts/v0.1B/qc/`](../artifacts/v0.1B/qc/) |
| Varredura dos controles e demonstração da seed | [`artifacts/v0.1B/analysis/parameter_sweep.*`](../artifacts/v0.1B/analysis/) |
| Viabilidade dos local changes faciais | [`artifacts/v0.1B/analysis/local_changes_feasibility.*`](../artifacts/v0.1B/analysis/) |
| Geração em lote | `agi-forge character batch`, `generate_batch`, `batch.record.json` |
| Proveniência atualizada (v0.1A + seis specs) | [`provenance/anny-0.6.2.manifest.json`](../provenance/anny-0.6.2.manifest.json) |
| Relatório de validação | [VALIDATION_v0.1B.md](VALIDATION_v0.1B.md) |
| Variante de regressão `cl-b05` com `height` 0,24 | [`specs/characters/v0.1B/variants/`](../specs/characters/v0.1B/variants/), [`artifacts/v0.1B/variants/`](../artifacts/v0.1B/variants/) |
| Backlog classificado | [BACKLOG_CHARACTER_LAB.md](BACKLOG_CHARACTER_LAB.md) |
| Registros atuais (diagnóstico r2) e histórico (r1) | [`artifacts/v0.1B/records/`](../artifacts/v0.1B/records/) |

Contratos novos versionados: spec 0.2.0 (0.1.0 continua aceita, com os mesmos bytes), registro 0.2.0, `agi-forge.texcoord-hash.v1`, perfil de exportação `static-uv-v1`, `agi-forge.b2a.v1`, stream `body.variation.uniform_jitter.v1`. `geometry_sha256` (v1) e o GLB da v0.1A não mudaram.

## Como inspecionar

1. Abra a [folha da coleção](../artifacts/v0.1B/collection_contact_sheet.png) e as folhas por personagem em `artifacts/v0.1B/characters/<id>/blender/blender_contact_sheet.jpg` (corpo em 4 vistas + rosto em 4 vistas).
2. Abra um GLB no Blender (File › Import › glTF 2.0) ou em qualquer visualizador glTF. Para checar UVs, use `<id>.uv-checker.glb` em modo de textura: células quadradas e contínuas indicam baixa distorção; o marcador escuro fica sempre no canto superior esquerdo da célula se não houver espelhamento.
3. Veja os achados anatômicos em `artifacts/v0.1B/qc/<id>.intersections.png` (vermelho = triângulos que se interpenetram), inclusive `cl-b05-m79-short-slight-h024.intersections.png`.
4. Leia as medidas e o diagnóstico nos registros atuais `artifacts/v0.1B/records/diagnosis-r2/<id>.record.json` → `anthropometry.measurements` (cada valor com `method` e `unit`), `not_measured` e `anatomy_qc.findings[].diagnosis`. Os `.record.json` ao lado dos GLBs são o histórico r1.
5. Regenere e compare:

```powershell
uv sync --extra preview
```
```powershell
uv run agi-forge character batch specs/characters/v0.1B --out out/v01b --preview --uv-checker
```
```powershell
uv run agi-forge character compare out/v01b/cl-b03-m47-heavy/cl-b03-m47-heavy.record.json artifacts/v0.1B/records/diagnosis-r2/cl-b03-m47-heavy.record.json
```
```powershell
node tools/gltf-validator/validate.mjs out/v01b/cl-b03-m47-heavy/cl-b03-m47-heavy.glb
```
```powershell
uv run python tools/blender/run_inspection.py --collection out/v01b out/v01b-blender
```
```powershell
uv run pytest
```

`compare` deve devolver `same_geometry`, `same_glb_bytes` e `same_canonical_record` verdadeiros neste ambiente.

## Pendências e decisões para o responsável

1. **Revisão artística humana** das seis folhas de contato. Nada aqui declara aprovação.
2. **Licenças NAVER**: `cached/anny.pth`, `shape_calibration/{boys,girls}.pth` (calibração descrita pelo Anny como baseada em dados da OMS) e `keypoints/coco.pth` continuam com Apache-2.0 apenas **inferida**. Sem autorização comercial definitiva até confirmação.
3. **Resolvido no checkpoint final**: o `cl-b05-m79-short-slight` (`height` 0,18) fica como caso permanente de regressão anatômica, sem alteração. A variante separada `cl-b05-m79-short-slight-h024` **não** elimina a interseção nos cantos da boca (16 pares, iguais ao original): a causa é a interação idade avançada × altura baixa, não só a altura. Altura não é correção aceita ([backlog CL-B03](BACKLOG_CHARACTER_LAB.md)).
4. **Backlog classificado** em [BACKLOG_CHARACTER_LAB.md](BACKLOG_CHARACTER_LAB.md): CL-B01 diversidade facial e CL-B02 envelhecimento estrutural (limitações de capacidade); CL-B03 interseções labiais e CL-B04 dedos dos pés (defeitos geométricos prejudiciais); CL-B05 olho × órbita × pálpebra (em investigação, candidato a sobreposição intencional; precisa demonstrar os quatro critérios). Ficam proibidas suavização global e mudanças arbitrárias de proporção para mascarar defeitos.
4a. **Resolvido**: o diagnóstico anatômico foi revisado (r2, registro 0.2.1) e passou a separar causa investigada, condições observadas e hipótese não generalizada. Os registros r1 continuam preservados como histórico; os atuais estão em `artifacts/v0.1B/records/diagnosis-r2/`. Specs, geometrias, GLBs e hashes não mudaram. `test_mouth_diagnosis_does_not_state_a_universal_height_rule` impede a volta da regra incorreta.
4b. **Regressões negativas permanentes**: `cl-b05-m79-short-slight` e `cl-b05-m79-short-slight-h024` ficam com idade, altura e proporções fixadas por teste. Um `xfail` estrito exige que a futura Morphology Engine elimine a interseção labial sem alterar esses corpos.
5. **Diversidade facial**: os fenótipos quase não mudam o rosto. A sondagem mostra que os local changes faciais funcionam sem mudar a licença; integrá-los é trabalho da Morphology Engine (não iniciada).
6. Os arquivos `artifacts/v0.1A/**/blender_inspection.json`, já publicados, contêm o caminho absoluto local do GLB. A ferramenta agora grava só o nome do arquivo, e os relatórios da v0.1B já saem assim. Não reescrevi os da v0.1A para não alterar artefatos publicados.
7. A versão do pacote continua `0.1.0`: ela entra na string `generator` do GLB e mudá-la alteraria os bytes do GLB golden da v0.1A.

## Riscos conhecidos

- Determinismo garantido só no ambiente declarado; entre plataformas não foi testado.
- O QC anatômico usa a malha em repouso; poses e expressões (fora do escopo) criarão interseções novas.
- B2A mede o modelo em A-pose com keypoints de juntas: não substitui medição ISO 7250-1 nem landmarks de pele.
- O cache do Anny ocupa 828 MB (configuração usada) e mais 615 MB se a sondagem de local changes for executada.

## Próximos passos sugeridos (v0.2, aguardando aprovação)

1. A2B: otimização inversa dos controles para medidas-alvo, usando o B2A desta versão como operador direto.
2. Morphology Engine mínima com os local changes faciais avaliados (sem alterar a licença).
3. Decisão sobre o rig (104 ossos) e sobre a ordem dos itens do backlog (CL-B03 e CL-B04 são defeitos; CL-B05 pede investigação).
4. Materiais reais sobre `TEXCOORD_0` (Appearance Lab).
