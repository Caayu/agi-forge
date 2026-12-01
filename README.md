# AGI Forge

Ferramenta offline de autoria matemática de assets do ecossistema AGI. Gera assets para o RPG de mundo aberto da AGI Engine (C++20/D3D12) sem depender da engine.

Primeiro laboratório: **Character Lab** — gerador de seres humanos 3D a partir de especificações JSON versionadas, determinísticas e com proveniência registrada.

Estado: **v0.2A concluída localmente** (sem push). A Anthropometry Engine ganhou o A2B: dado um objetivo com medidas B2A, idade e sexo, o `character fit` encontra os controles do corpo por mínimos quadrados regularizados com limites e gera o GLB. Ida e volta dos seis corpos v0.1B (26 medidas cada), três objetivos autorados e um negativo honesto; resultados em [docs/VALIDATION_v0.2A.md](docs/VALIDATION_v0.2A.md) e matemática em [docs/A2B_MATH.md](docs/A2B_MATH.md).

**NPC-01C — Character Pipeline (branch `feat/forge-character-pipeline`, aguardando avaliação)**: o NPC-01 Ulfar (vestido, texturizado, rigado e animado) é gerado por um pipeline reutilizável — contrato de build, etapas com entradas e saídas explícitas, cache incremental por conteúdo, perfis `preview` e `final`:

```powershell
uv run agi-forge character plan specs/npc/npc-01/npc-01.build.json --profile final
```

```powershell
uv run agi-forge character build specs/npc/npc-01/npc-01.build.json --profile preview --render
```

Detalhes, medições e limites em [docs/NPC-01C_CHARACTER_PIPELINE.md](docs/NPC-01C_CHARACTER_PIPELINE.md). O NPC-01 não está apto para distribuição comercial (licença NAVER pendente).

v0.2B (Morphology Engine): **investigação concluída, implementação aguardando revisão**. Capacidade dos controles do Anny, diagnóstico e correção local prototipada de CL-B03 e CL-B04, arquitetura, critérios de aceitação e etapas em [docs/INVESTIGATION_v0.2B_MORPHOLOGY.md](docs/INVESTIGATION_v0.2B_MORPHOLOGY.md). Nenhum asset, spec ou golden mudou.

v0.2B etapa **B2 (Morphology Engine) concluída localmente, aguardando revisão independente e aprovação visual**: catálogo v1 congelado, 51 controles semânticos validados e 14 recusados explicitamente, deformação com normalização de escala e assimetria, integridade em execução, personagens contrastantes renderizados no Blender. Detalhes em [docs/MORPHOLOGY_ENGINE_v0.2B_B2.md](docs/MORPHOLOGY_ENGINE_v0.2B_B2.md) e [handoff](docs/HANDOFF_v0.2B_B2.md).

v0.2B etapa **B1 (corretivos anatômicos CL-B03/CL-B04) concluída e revisada (aprovação regional; dívida de continuidade aceita provisoriamente)**: perfil `agi-forge.correctives.v1` em spec 0.3.0 com morfologia neutra, aprovação regional numa amostra independente; pendência de continuidade da reserva dos dedos. Detalhes em [docs/CORRECTIVES_v0.2B_B1.md](docs/CORRECTIVES_v0.2B_B1.md) e [handoff](docs/HANDOFF_v0.2B_B1.md).

v0.2B etapa **B0 (contratos) concluída e revisada**: spec 0.3.0 com `correctives` obrigatório e bloco `morphology` opcional, catálogo semântico neutro (rascunho), assimetria bilateral, normalização de escala, conjuntos de compensação, precedência, contratos dos corretivos, migração explícita (`agi-forge character migrate`) e adaptador-rascunho do Anny. Na B0, pedidos não neutros e corretivos eram recusados; desde a B1 os corretivos são realizáveis, e a morfologia não neutra continua recusada até a B2. Detalhes em [docs/MORPHOLOGY_CONTRACT.md](docs/MORPHOLOGY_CONTRACT.md).

Na v0.1B: seis humanos adultos contrastantes gerados com o Anny em CPU num único processo, com UVs exportadas, medidas B2A verificáveis, QC geométrico, de UV e anatômico, folhas de contato no Blender e golden hashes. Resultados e números medidos em [docs/VALIDATION_v0.1B.md](docs/VALIDATION_v0.1B.md); a v0.1A continua reproduzível byte a byte ([docs/VALIDATION_v0.1A.md](docs/VALIDATION_v0.1A.md)).

![v0.1B collection](artifacts/v0.1B/collection_contact_sheet.png)

## Requisitos

- Windows/Linux/macOS x86_64, [uv](https://docs.astral.sh/uv/) ≥ 0.13. O uv instala o Python 3.12.
- Sem GPU: PyTorch CPU (índice `download.pytorch.org/whl/cpu`), sem CUDA/ROCm.
- Opcional: Node.js ≥ 20 para o Khronos glTF-Validator; Blender ≥ 4.2 para inspeção manual.
- ~1,5 GB de disco para o ambiente; 828 MB de cache do Anny em `./.cache/anny` para a configuração usada (medido: três arquivos safetensors). A sondagem de local changes acrescenta 615 MB. O valor de ~120 MB citado na v0.1A estava errado.

Após a instalação, nenhuma etapa da geração acessa rede (o download não comercial do Anny é bloqueado pelo adaptador).

## Uso

```powershell
uv sync --extra preview
```

```powershell
uv run agi-forge character generate specs/characters/cl-adult-neutral-0001.json --out out/run1 --preview
```

Saídas em `out/run1/`: `cl-adult-neutral-0001.glb`, `.record.json` (registro de geração: spec, parâmetros efetivos do Anny, ambiente, hashes, medidas B2A, QC, tempos) e `.preview.png`.

Coleção da v0.1B num único processo (modelo carregado uma vez), com o GLB quadriculado de diagnóstico de UV:

```powershell
uv run agi-forge character batch specs/characters/v0.1B --out out/v01b --preview --uv-checker
```

Cada personagem vai para `out/v01b/<id>/`; o resumo do lote fica em `out/v01b/batch.record.json`.

Ajuste A2B a partir de objetivos antropométricos ([schema](schemas/anthropometry-goal-0.1.0.schema.json)); aceita arquivos ou diretórios:

```powershell
uv run agi-forge character fit specs/goals/v0.2A/authored --out out/v02a/authored
```

Cada objetivo grava `<id>.fit.json` (medidas pedidas e obtidas, convergência, identificabilidade e estados numérico, anatômico e de exportação, separados), a spec resolvida, o registro e o GLB, este só quando as medidas ficam dentro da tolerância e o QC geométrico e de GLB passa. Saída 0 quando todos ficam dentro da tolerância e 1 quando algum não fica. Folhas do Blender com a tabela de medidas:

```powershell
uv run python tools/blender/run_fit_inspection.py out/v02a/authored out/v02a-blender/authored
```

Migração explícita de uma spec 0.1.0/0.2.0 para 0.3.0 (relatório no stderr; o arquivo de origem nunca é sobrescrito). Sem `--corrective-profile`, a geometria gerada é a mesma:

```powershell
uv run agi-forge character migrate specs/characters/v0.1B/cl-b02-f26-average.json --out out/specs/cl-b02-f26-average.030.json
```

```powershell
uv run agi-forge character validate out/run1/cl-adult-neutral-0001.glb
```

```powershell
uv run agi-forge character compare out/run1/cl-adult-neutral-0001.record.json out/run2/cl-adult-neutral-0001.record.json
```

Validador oficial Khronos (opcional):

```powershell
npm install --prefix tools/gltf-validator; node tools/gltf-validator/validate.mjs out/run1/cl-adult-neutral-0001.glb
```

Inspeção headless no Blender (importador glTF oficial + renders Workbench de corpo e rosto; encontra o Blender por `--blender`, `$BLENDER`, PATH ou pela pasta padrão do Windows):

```powershell
uv run python tools/blender/run_inspection.py out/run1/cl-adult-neutral-0001.glb out/run1/blender
```

Folha de contato da coleção, com enquadramento e luz idênticos (`--texture` usa os GLBs quadriculados):

```powershell
uv run python tools/blender/run_inspection.py --collection out/v01b out/v01b-blender
```

Testes (≈90 s; incluem gerações reais com o Anny, os seis personagens, ajustes A2B e o validador Khronos se instalado):

```powershell
uv run pytest
```

A primeira execução constrói o cache do Anny (~60–80 s). Defina `AGI_FORGE_CACHE_DIR` para mudar o local.

## Convenções

- **Coordenadas** (iguais ao glTF): +Y para cima, personagem olhando para +Z, destro, metros, pés em Y = 0, plano sagital em X = 0.
- **Seeds**: uint64 como string decimal canônica (`"11400714819323198485"`), nunca número JSON.
- **Spec**: [`0.3.0`](schemas/character-spec-0.3.0.schema.json) (atual; `correctives` e `morphology`, ver [contrato](docs/MORPHOLOGY_CONTRACT.md)), [`0.2.0`](schemas/character-spec-0.2.0.schema.json) e [`0.1.0`](schemas/character-spec-0.1.0.schema.json) (aceitas sem mudança de bytes nem de hash; migração só explícita). `age_years` em anos; os demais controles são normalizados do backend em [0, 1] e **não** são medidas antropométricas. As medidas ficam no registro (`anthropometry`), com método e unidade.
- **UVs**: `TEXCOORD_0` na convenção glTF (origem no canto superior esquerdo); vértices duplicados só nas costuras UV.
- **Licenças**: só configurações liberadas para uso comercial (rig e topologia `anny`). Veja [docs/LICENSING.md](docs/LICENSING.md) e o manifesto [`provenance/anny-0.6.2.manifest.json`](provenance/anny-0.6.2.manifest.json).

## Documentação

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — módulos, fluxo, pontos de extensão.
- [docs/VALIDATION_v0.2A.md](docs/VALIDATION_v0.2A.md) — A2B: ida e volta, autorados, negativo, orçamento, tolerâncias, Khronos, Blender.
- [docs/A2B_MATH.md](docs/A2B_MATH.md) — formulação, método, multi-início, orçamento de avaliações, identificabilidade.
- [docs/HANDOFF_v0.2A.md](docs/HANDOFF_v0.2A.md) — estado, como inspecionar, pendências.
- [docs/INVESTIGATION_v0.2B_MORPHOLOGY.md](docs/INVESTIGATION_v0.2B_MORPHOLOGY.md) — v0.2B: capacidade do modelo, CL-B03/CL-B04, proposta da Morphology Engine, critérios e decisões (aprovadas, ver contrato).
- [docs/MORPHOLOGY_CONTRACT.md](docs/MORPHOLOGY_CONTRACT.md) — v0.2B B0: spec 0.3.0, catálogo, camadas, assimetria, normalização, compensação, precedência, corretivos, critérios, migração.
- [docs/HANDOFF_v0.2B_B0.md](docs/HANDOFF_v0.2B_B0.md) — handoff da B0 e escopo proposto da B1.
- [docs/MORPHOLOGY_ENGINE_v0.2B_B2.md](docs/MORPHOLOGY_ENGINE_v0.2B_B2.md) — v0.2B B2: vínculos validados, controles prioritários, políticas, corretivos sob morfologia, evidências do Blender, performance.
- [docs/HANDOFF_v0.2B_B2.md](docs/HANDOFF_v0.2B_B2.md) — handoff da B2.
- [docs/CORRECTIVES_v0.2B_B1.md](docs/CORRECTIVES_v0.2B_B1.md) — v0.2B B1: corretivos CL-B03/CL-B04, dados, rodadas de validação, continuidade, evidências, performance.
- [docs/HANDOFF_v0.2B_B1.md](docs/HANDOFF_v0.2B_B1.md) — handoff da B1 e escopo sugerido da B2.
- [docs/PROPOSAL_NPC-01.md](docs/PROPOSAL_NPC-01.md) — proposta do vertical slice NPC-01 (primeiro NPC de referência completo) e dependências reais.
- [docs/VALIDATION_v0.1B.md](docs/VALIDATION_v0.1B.md) — parametrização, lote, B2A, UVs, QC visual e anatômico, licenças.
- [docs/HANDOFF_v0.1B.md](docs/HANDOFF_v0.1B.md) — estado, como inspecionar, pendências e decisões.
- [docs/BACKLOG_CHARACTER_LAB.md](docs/BACKLOG_CHARACTER_LAB.md) — problemas encontrados, classificados (sobreposição intencional × defeito × limitação), casos de regressão.
- [docs/VALIDATION_v0.1A.md](docs/VALIDATION_v0.1A.md) — resultados, tempos medidos, divergências da pesquisa, limitações.
- [docs/LICENSING.md](docs/LICENSING.md) — componentes, licenças e obrigações.
- [docs/HANDOFF_v0.1A.md](docs/HANDOFF_v0.1A.md) — estado, como retomar, próximos passos.
- [docs/research/sources/](docs/research/sources/) — pesquisa original preservada.
- [AGENTS.md](AGENTS.md) — regras para agentes neste repositório.
