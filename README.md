# AGI Forge

Ferramenta offline de autoria matemática de assets do ecossistema AGI. Gera assets para o RPG de mundo aberto da AGI Engine (C++20/D3D12) sem depender da engine.

Primeiro laboratório: **Character Lab** — gerador de seres humanos 3D a partir de especificações JSON versionadas, determinísticas e com proveniência registrada.

Estado: **v0.1A concluída** — um humano adulto real gerado com o Anny em CPU, exportado em GLB, validado (QC próprio + Khronos glTF-Validator) e inspecionado visualmente (preview por software e Blender 5.3.0). Detalhes e números medidos em [docs/VALIDATION_v0.1A.md](docs/VALIDATION_v0.1A.md).

![cl-adult-neutral-0001](artifacts/v0.1A/cl-adult-neutral-0001/cl-adult-neutral-0001.preview.png)

## Requisitos

- Windows/Linux/macOS x86_64, [uv](https://docs.astral.sh/uv/) ≥ 0.13. O uv instala o Python 3.12.
- Sem GPU: PyTorch CPU (índice `download.pytorch.org/whl/cpu`), sem CUDA/ROCm.
- Opcional: Node.js ≥ 20 para o Khronos glTF-Validator; Blender ≥ 4.2 para inspeção manual.
- ~1,5 GB de disco para o ambiente; ~120 MB de cache do Anny em `./.cache/anny`.

Após a instalação, nenhuma etapa da geração acessa rede (o download não comercial do Anny é bloqueado pelo adaptador).

## Uso

```powershell
uv sync --extra preview
```

```powershell
uv run agi-forge character generate specs/characters/cl-adult-neutral-0001.json --out out/run1 --preview
```

Saídas em `out/run1/`: `cl-adult-neutral-0001.glb`, `.record.json` (registro de geração: spec, parâmetros efetivos do Anny, ambiente, hashes, QC, tempos) e `.preview.png`.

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

Inspeção headless no Blender (importador glTF oficial + renders Workbench; encontra o Blender por `--blender`, `$BLENDER`, PATH ou pela pasta padrão do Windows):

```powershell
uv run python tools/blender/run_inspection.py out/run1/cl-adult-neutral-0001.glb out/run1/blender
```

Testes (≈10 s; incluem duas gerações reais com o Anny):

```powershell
uv run pytest
```

A primeira execução constrói o cache do Anny (~60–80 s). Defina `AGI_FORGE_CACHE_DIR` para mudar o local.

## Convenções

- **Coordenadas** (iguais ao glTF): +Y para cima, personagem olhando para +Z, destro, metros, pés em Y = 0, plano sagital em X = 0.
- **Seeds**: uint64 como string decimal canônica (`"11400714819323198485"`), nunca número JSON.
- **Spec**: [`schemas/character-spec-0.1.0.schema.json`](schemas/character-spec-0.1.0.schema.json). `age_years` em anos; os demais controles são normalizados do backend em [0, 1], sem unidade antropométrica na v0.1A.
- **Licenças**: só configurações liberadas para uso comercial (rig e topologia `anny`). Veja [docs/LICENSING.md](docs/LICENSING.md) e o manifesto [`provenance/anny-0.6.2.manifest.json`](provenance/anny-0.6.2.manifest.json).

## Documentação

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — módulos, fluxo, pontos de extensão.
- [docs/VALIDATION_v0.1A.md](docs/VALIDATION_v0.1A.md) — resultados, tempos medidos, divergências da pesquisa, limitações.
- [docs/LICENSING.md](docs/LICENSING.md) — componentes, licenças e obrigações.
- [docs/HANDOFF_v0.1A.md](docs/HANDOFF_v0.1A.md) — estado, como retomar, próximos passos.
- [docs/research/sources/](docs/research/sources/) — pesquisa original preservada.
- [AGENTS.md](AGENTS.md) — regras para agentes neste repositório.
