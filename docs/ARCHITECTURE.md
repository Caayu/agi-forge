# Arquitetura — AGI Forge / Character Lab (v0.1A)

## Fluxo

```
spec JSON ──parse/validate──▶ CharacterSpec
                                  │  backend.name
                                  ▼
                     backends.get_backend("anny")
                                  │  Body (domínio) → phenotype_kwargs (Anny)
                                  ▼
                       AnnyBackend.generate()  ── único módulo que importa `anny`
                                  │  rest_vertices (Z-up, −Y frente) → glTF (Y-up, +Z frente), aterrado
                                  ▼
                             HumanMesh (float32 / uint32, hash canônico)
                                  │
                     qc.geometry_checks ──falha──▶ registro com QC, sem GLB
                                  │
                       export_glb.write_glb ──▶ .glb (bytes determinísticos)
                                  │
                       qc.glb_checks (releitura do disco + trimesh)
                                  │
                       .record.json  (+ preview.render_glb → .png)
```

## Módulos (`src/agi_forge/`)

| Módulo | Responsabilidade |
|---|---|
| `seeds.py` | Seeds uint64 como string; derivação versionada de streams nomeados (SHA-256 → PCG64). Não usado pela geração v0.1A, que não consome aleatoriedade. |
| `character_lab/spec.py` | Spec v0.1.0: parsing estrito (chaves desconhecidas, NaN, faixas), JSON canônico e hash. |
| `character_lab/backends/__init__.py` | Protocolo `BodyBackend` e registro por nome. |
| `character_lab/backends/anny_backend.py` | Adaptador Anny: allowlist de licença, conversão idade→Anny, conversão de eixos, bloqueio do download não comercial. |
| `character_lab/mesh.py` | `HumanMesh`, normais por área, hash de geometria `agi-forge.geometry-hash.v1`. |
| `character_lab/export_glb.py` | GLB estático: POSITION, NORMAL, índices uint32, um material PBR neutro. |
| `character_lab/qc.py` | Checks de integridade, escala, orientação e validade GLB. |
| `character_lab/generate.py` | Orquestração, registro de geração, comparação de reprodutibilidade. |
| `character_lab/preview.py` | Render por software (matplotlib) lendo o GLB do disco. |
| `cli.py` | `agi-forge character generate|validate|preview|compare`. |

## Isolamento do backend

O domínio (`spec.Body`) fala em `age_years`, `sex_morph`, `muscle`, `weight`, `height`, `proportions`. Só o adaptador conhece `phenotype_kwargs`, os anchors de idade do Anny, seu sistema de eixos e suas topologias. Um novo modelo paramétrico (MHR, GNM etc.) entra como outro módulo em `backends/` que devolve `HumanMesh` na convenção glTF e registra seus parâmetros efetivos em `resolved_parameters`. A spec fixa `backend.name` e `backend.version`, e o adaptador recusa versões não validadas.

## Onde entram os módulos futuros

Nenhum deles existe ainda. Não há pacotes vazios.

| Módulo previsto | Ponto de entrada provável |
|---|---|
| Population Model | Produz `Body` (e depois overrides locais) a partir de seed + parâmetros populacionais, usando `seeds.stream_rng`. Fica antes de `generate`. |
| Anthropometry Engine | Medidas ↔ controles (A2B/B2A). Precisa de landmarks sobre a topologia e de um medidor no backend (o Anny já expõe `Anthropometry`). |
| Morphology Engine | Local changes / morphs autorais além dos fenótipos. Estende `Body` e o adaptador. |
| Geometry & Rig | Exportar skin/joints (104 ossos do rig `anny` existem, mas não são exportados), UVs, LODs. Estende `HumanMesh` e `export_glb`. |
| Appearance Lab | Materiais/texturas. Exige UVs (Anny fornece 21 334 coordenadas UV com seams). |
| Quality Control | Cresce a partir de `qc.py` (auto-interseção, medidas, revisão humana). |
| Asset Compiler | Pós-processamento (meshopt, KTX2, LOD) a partir do GLB validado. |

## Registro de geração

`<id>.record.json` (`agi-forge.character-lab.generation-record` v0.1.0) contém a spec canônica, os parâmetros efetivos do Anny (incluindo o valor de idade convertido e o hash do arquivo de calibração), as versões do ambiente, a contagem de vértices e triângulos, `geometry_sha256`, `glb.sha256`, o QC e os tempos. A reprodutibilidade é verificada pela comparação do registro sem os campos voláteis (`generated_at_utc`, `timings_s`, `output_dir`).
