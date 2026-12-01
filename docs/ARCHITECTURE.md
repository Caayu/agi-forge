# Arquitetura — AGI Forge / Character Lab (v0.2A + v0.2B B0/B1/B2)

## Fluxo

```
spec JSON (0.1.0 | 0.2.0 | 0.3.0) ──parse/validate──▶ CharacterSpec   (0.3.0: + correctives, + morphology opcional)
                                  │  0.3.0: backends.get_morphology_adapter(...).plan() ANTES de gravar ou gerar;
                                  │         não realizável ⇒ MorphologyNotRealizable, sem arquivos (B0: só neutro + "none")
                                  │  body_variation (0.2.0): stream "body.variation.<método>" da seed
                                  ▼
                       variation.apply_variation ──▶ Body efetivo (registrado)
                                  │  backend.name
                                  ▼
                     backends.get_backend("anny")   (modelo e regressor cacheados no processo)
                                  │  Body (domínio) → phenotype_kwargs (Anny)
                                  ▼
                       AnnyBackend.generate()  ── único módulo que importa `anny`
                                  │  vértices de repouso → glTF; UVs por canto (t = 1 − v); landmarks B2A
                                  ▼
                                  │  spec 0.3.0 + morfologia (B2): plano do adaptador (dados de vínculo validados) →
                                  │  deltas MPFB2 (hash verificado) × D(corpo)/D(ref) → re-aterramento
                                  │  spec 0.3.0 + correctives.profile v1: D(b) = Σ g_k(b)·C_k (dados verificados por hash,
                                  │  topologia e modelo de origem) → detectores regionais → reserva por corpo se preciso
                                  │  → limite de 1 mm (campo + reserva); falha ⇒ registro sem GLB
                                  │  morfologia: morphology_qc (pares novos, pálpebra/globo, dobras, agulhas, área); falha ⇒ sem GLB
                                  ▼
                 HumanMesh (geometria soldada + UVs por canto, hash de geometria inalterado)
                                  │
            anthropometry.measure (B2A) · anatomy_qc.analyze (consultivo) · qc.geometry_checks
                                  │                                         └─falha─▶ registro, sem GLB
                                  ▼
     export_glb: perfil static-v1 (spec 0.1.0, bytes da v0.1A)
                 perfil static-uv-v1 (export.texcoords): split_for_export → vértices duplicados nas costuras
                                  │
           qc.glb_checks + qc.uv_checks (releitura do disco, solda por posição exata)
                                  │
              .record.json v0.2.0 (+ .uv-checker.glb diagnóstico, + preview.png)

generate_batch(specs) = o mesmo `generate` em laço num único processo + batch.record.json
```

### Ajuste A2B (v0.2A)

```
objetivo JSON (anthropometry-goal 0.1.0) ──parse/validate──▶ AnthropometryGoal
        │  fixed (idade, sexo) · reference · free/locked · bounds · targets (valor, unidade, tol., peso)
        ▼
a2b.solve ── MeasurementEvaluator: backend.generate + anthropometry.measure_values
        │      (modelo carregado uma vez, topologia em cache, sem exportação/QC; orçamento global)
        │  least_squares trf + diferenças finitas 1e-3 + multi-início subbox_centres.v1
        ▼
fit.fit ── spec 0.2.0 resolvida (variação 0) ──▶ generate() (o mesmo caminho da v0.1B)
        │  B2A final = medidas relatadas · QC anatômico consultivo · GLB só se os critérios de exportação valem
        ▼
<id>.fit.json + <id>.spec.json + <id>.record.json (+ <id>.glb)
```

Os estados numérico, anatômico, de exportação e de revisão artística são independentes. A matemática está em [A2B_MATH.md](A2B_MATH.md).

## Módulos (`src/agi_forge/`)

| Módulo | Responsabilidade |
|---|---|
| `seeds.py` | Seeds uint64 como string; derivação versionada de streams nomeados (SHA-256 → PCG64). |
| `character_lab/spec.py` | Specs 0.1.0, 0.2.0 e 0.3.0: parsing estrito, JSON canônico e hash; `migrate_spec` (0.1.0/0.2.0 → 0.3.0, explícita). A 0.1.0 serializa exatamente como na v0.1A. |
| `character_lab/morphology.py` | Contrato de morfologia (B0): catálogo semântico neutro, camadas `frame`/`soft_tissue`/`identity`, assimetria bilateral, normalização, conjuntos de compensação, precedência, perfis de corretivos, critérios, protocolo `MorphologyAdapter` e seção `morphology` do registro 0.3.0. Não importa backend. |
| `character_lab/morphology_qc.py` | Integridade da morfologia (B2): pares novos na malha final, contato pálpebra/globo por profundidade, qualidade da malha na morfologia antes dos corretivos. |
| `character_lab/data/morphology/anny-bindings.v1.json` | Vínculos validados Forge → Anny: status e motivo por controle, extremos por sentido, escala de região, arquivos-alvo por lado e SHA-256 de cada alvo (gerado por `tools/morphology/validate_bindings.py`). |
| `character_lab/correctives.py` | Corretivos anatômicos (B1): formato `agi-forge.corrective-field` 1 e manifesto (recusa por hash, backend, topologia ou modelo de origem), aplicação dos campos, detectores regionais com profundidade, pares novos exatos, reserva `agi-forge.harmonic-separation.v1`, limite acumulado e status. Não importa backend. |
| `character_lab/data/correctives/agi-forge.correctives.v1/` | Dados r2 do perfil: `toes.lateral_separation.json`, `lips.commissure_separation.json`, `manifest.json` (gerados por `tools/correctives/build_correctives.py`). |
| `character_lab/backends/anny_morphology.py` | Adaptador-rascunho Forge → Anny: tabela de vínculos (rótulos `local_change` e alvos de assimetria) e `translate` puro. Não importa `anny`; recusa pedidos não neutros até a B2. |
| `character_lab/variation.py` | Variação determinística dos controles (`uniform_jitter.v1`, stream `body.variation.uniform_jitter.v1`). Amplitude 0 não consome stream. |
| `character_lab/backends/__init__.py` | Protocolo `BodyBackend`, `BackendResult` (inclui `landmarks`) e registro por nome. |
| `character_lab/backends/anny_backend.py` | Adaptador Anny: allowlist de licença, conversão idade→Anny independente de sexo (verifica `boys.pth` = `girls.pth`), eixos, UVs, keypoints COCO e laço da cintura. |
| `character_lab/mesh.py` | `HumanMesh` (geometria + UVs por canto), normais por área, `geometry_sha256` (v1, sem UVs) e `texcoord_sha256`. |
| `character_lab/anthropometry.py` | B2A `agi-forge.b2a.v1`: estatura, volume, área, seções horizontais (contorno e "fita"), laços de vértices, comprimentos entre juntas. |
| `character_lab/anatomy_qc.py` | Auto-interseção exata (broad phase em grade), dobras, triângulos-agulha; achados com área e causa conhecida. Consultivo. |
| `character_lab/export_glb.py` | Perfis `static-v1` e `static-uv-v1`; divisão de costuras; textura quadriculada de diagnóstico (PNG determinístico). |
| `character_lab/qc.py` | Checks de integridade, escala, orientação, GLB e UV (identidade por solda, normais nas costuras, UVs por canto). |
| `character_lab/generate.py` | Orquestração, registro 0.2.0, lote (`generate_batch`), comparação de reprodutibilidade. |
| `character_lab/preview.py` | Render por software (matplotlib) lendo o GLB do disco. |
| `character_lab/anthropometry_goal.py` | Objetivo antropométrico 0.1.0: parsing estrito, unidades, tolerâncias e pesos padrão, alvos quase duplicados. |
| `character_lab/a2b.py` | Solver A2B `agi-forge.a2b.v1`: avaliador contado e memorizado, mínimos quadrados com limites, multi-início, identificabilidade local, estados. |
| `character_lab/fit.py` | Ajuste ponta a ponta: spec resolvida, geração final, relatório `fit` e comparação canônica. |
| `cli.py` | `agi-forge character generate|batch|validate|preview|compare|fit`. |
| `tools/blender/` | Inspeção headless no Blender (fora do pacote): vistas de corpo e rosto, enquadramento fixo, folha de coleção; `run_fit_inspection.py` acrescenta a tabela de medidas pedidas e obtidas. |
| `tools/morphology/` | B2: geometria e marcos de validação, investigação dos controles prioritários, validação dos vínculos, corretivos sob morfologia, personagens, atlas e folhas do Blender, performance. |
| `tools/correctives/` | Amostras fixadas (`samples.py`), gerador determinístico, validação nas grades, evidências visuais, GLBs representativos e performance da B1. |
| `tools/probes/` | Sondagens reproduzíveis: varredura de controles, close-ups de interseção, viabilidade de local changes, fundamento do A2B (`a2b_foundation.py`). |

## Isolamento do backend

O domínio (`spec.Body`) fala em `age_years`, `sex_morph`, `muscle`, `weight`, `height`, `proportions`. Só o adaptador conhece `phenotype_kwargs`, os anchors de idade do Anny, seu sistema de eixos e suas topologias. Um novo modelo paramétrico (MHR, GNM etc.) entra como outro módulo em `backends/` que devolve `HumanMesh` na convenção glTF e registra seus parâmetros efetivos em `resolved_parameters`. A spec fixa `backend.name` e `backend.version`, e o adaptador recusa versões não validadas.

## Onde entram os módulos futuros

Nenhum deles existe ainda. Não há pacotes vazios.

| Módulo previsto | Ponto de entrada provável |
|---|---|
| Population Model | Produz `Body` (e depois overrides locais) a partir de seed + parâmetros populacionais, usando `seeds.stream_rng`. Fica antes de `generate`. |
| Anthropometry Engine | B2A (`anthropometry.py`) e A2B (`a2b.py`, `fit.py`, v0.2A) existem. Faltam ajuste de idade e sexo, landmarks de pele, pose de medição e calibração contra antropometria de pessoas. |
| Morphology Engine | Contratos da B0 implementados ([MORPHOLOGY_CONTRACT.md](MORPHOLOGY_CONTRACT.md)): spec 0.3.0, catálogo, adaptador-rascunho. Faltam corretivos (B1), vínculos validados e deformação (B2), A2B estendido (B3), diversidade e assimetria semeadas (B4). Proposta em [INVESTIGATION_v0.2B_MORPHOLOGY.md](INVESTIGATION_v0.2B_MORPHOLOGY.md) §4. |
| Geometry & Rig | UVs feitas (`static-uv-v1`). Faltam skin/joints (104 ossos não exportados) e LODs. |
| Appearance Lab | Materiais/texturas sobre `TEXCOORD_0` (já exportado). Só existe a textura de diagnóstico. |
| Quality Control | `qc.py` + `anatomy_qc.py`. Falta revisão humana registrada e expressões/poses. |
| Asset Compiler | Pós-processamento (meshopt, KTX2, LOD) a partir do GLB validado. |

## Registro de geração

`<id>.record.json` (`agi-forge.character-lab.generation-record` v0.2.1; v0.3.0 para specs 0.3.0, que acrescenta a seção `morphology`) contém a spec canônica, `seed_usage` (streams consumidos, sorteios e corpo efetivo), os parâmetros efetivos do Anny (idade convertida e hashes de calibração), o ambiente, a malha (contagens, `geometry_sha256`, bloco `export` com perfil, contagem de vértices exportados, `texcoord_sha256`, hash do mapa exportado→geométrico e relatório de UV), `anthropometry` (B2A com método e unidade por medida, `not_measured` e limitações), `anatomy_qc` (achados com diagnóstico estruturado e `diagnostic_revision`), o QC por grupo (`geometry`, `glb`, `uv`, `uv_checker_glb`), os hashes dos GLBs e os tempos. A reprodutibilidade é verificada pela comparação do registro sem os campos voláteis (`generated_at_utc`, `timings_s`, `output_dir`).

Um lote grava também `batch.record.json` (`agi-forge.character-lab.batch-record` v0.1.0) com o resumo por personagem e os custos de importação, carga e forward.

## Contratos versionados

| Contrato | v0.1A | v0.1B |
|---|---|---|
| Spec | 0.1.0 (ainda aceita, mesmos bytes e hash) | 0.2.0 (`body_variation`, `export`) |
| Registro | 0.1.0 | 0.2.0 (histórico, diagnóstico r1) → 0.2.1 (diagnóstico anatômico r2) |
| Hash de geometria | `agi-forge.geometry-hash.v1` | inalterado; UVs em `agi-forge.texcoord-hash.v1` |
| Exportação GLB | `static-v1` | `static-v1` para spec 0.1.0; `static-uv-v1` com `export.texcoords` |
| B2A | — | `agi-forge.b2a.v1` |
| Diagnóstico anatômico | — | `agi-forge.anatomy-diagnosis.r2` (r1 só em registros históricos) |
| Stream de variação | — | `body.variation.uniform_jitter.v1` (derivação `agi-forge.seed-stream.v1`) |

Novos na v0.2B B2: catálogo `agi-forge.morphology-catalog.v1` (congelado), bloco de morfologia 0.2.0, dados `agi-forge.morphology-bindings` 1, adaptador `agi-forge.anny-morphology` 1.0.0, validação `agi-forge.binding-validation.v1`, integridade `agi-forge.morphology-integrity.v1` e seção `morphology.realization` no registro 0.3.0.

Novos na v0.2B B1: dados `agi-forge.corrective-field` 1 + `agi-forge.corrective-manifest` (perfil `agi-forge.correctives.v1`, dados r2), gerador `agi-forge.corrective-generator.v2`, detector `agi-forge.regional-detector.v1`, reserva `agi-forge.harmonic-separation.v1`, hash `agi-forge.topology-hash.v1` e QC `corrective_regional_verification` no registro 0.3.0. Specs 0.1.0/0.2.0 e seus registros não mudaram.

Novos na v0.2B B0 (nenhum contrato anterior mudou): spec 0.3.0 ([schema](../schemas/character-spec-0.3.0.schema.json)), bloco `agi-forge.character-lab.morphology` 0.1.0, catálogo `agi-forge.morphology-catalog.v1-draft.1`, perfis de corretivos `none` e `agi-forge.correctives.v1` (só contrato), migração `agi-forge.spec-migration.v1`, adaptador `agi-forge.anny-morphology` 0.1.0-draft e registro de geração 0.3.0 (apenas para specs 0.3.0; as demais continuam 0.2.1).

Novos na v0.2A (nenhum contrato anterior mudou): objetivo `agi-forge.character-lab.anthropometry-goal` 0.1.0, solver `agi-forge.a2b.v1`, multi-início `subbox_centres.v1` e o relatório `<id>.fit.json`. A spec resolvida de um ajuste é uma spec 0.2.0 comum, e o registro de geração continua 0.2.1.
