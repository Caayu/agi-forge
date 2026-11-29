# AGENTS.md — AGI Forge

Regras concretas deste repositório. A visão transversal e as decisões de produto ficam no Knowlogy (`Caayu/agi-knowlogy`, `knowledge/roadmaps/FORGE.md` e `CHARACTER_LAB.md`). Não altere outros repositórios nem a AGI Engine por iniciativa própria.

## Ambiente
- Use `uv sync --extra preview` e `uv run ...`. Python 3.12, PyTorch **CPU**. Não adicione dependência de CUDA/ROCm nem de serviços pagos ou remotos na geração.
- Dependências novas: fixe a versão em `pyproject.toml` e commite o `uv.lock`.

## Licença (bloqueante)
- Só `anny` 0.6.2 com rig `anny` e topologia `anny` (allowlist em `backends/anny_backend.py`). **Nunca** habilite `smpl`/`smplx`, `anny[smpl]` ou o `noncommercial.zip`.
- Nova versão do Anny ou novo backend: atualize `SUPPORTED_VERSION` e a allowlist, rode `tools/build_provenance_manifest.py`, revise as licenças em `docs/LICENSING.md` e atualize `tests/golden.json`, tudo no mesmo commit.
- Não copie código GPL (Blender, MPFB2) para `src/`.

## Domínio e backend
- Só `character_lab/backends/<nome>_backend.py` importa a biblioteca do modelo paramétrico. O domínio troca apenas `Body`/`HumanMesh`.
- `HumanMesh` usa a convenção glTF: +Y para cima, frente em +Z, metros, pés em Y = 0.
- Seeds são uint64 em **string decimal** no JSON. Streams aleatórios: `seeds.stream_rng(root, "nome.do.stream")`. Não use `random`/`np.random` global.
- Mudou a forma ou o significado da spec? Suba `SCHEMA_VERSION`, crie um schema novo em `schemas/` e mantenha o anterior.

## Honestidade de resultados
- Não substitua uma geração real por geometria fictícia para fazer um teste ou uma entrega passar. Fixtures sintéticas (tetraedro) só testam o exportador e o QC.
- Tempos e números citados na documentação vêm de execuções registradas (`record.json`, logs). Estimativa deve vir marcada como estimativa.
- Uma mudança de `geometry_sha256` ou `glb_sha256` é uma mudança de asset: explique a causa no commit ao atualizar `tests/golden.json` e `artifacts/`.

## Fluxo
- Commits locais pequenos, com checkpoint por unidade. **Sem push, tag ou publicação** sem pedido explícito.
- Documentação em português, identificadores em inglês.
- Antes de concluir: `uv run pytest` verde e, se o GLB mudou, `node tools/gltf-validator/validate.mjs` sem erros.
