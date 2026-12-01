# NPC-01C — Character Pipeline Consolidation

Branch `feat/forge-character-pipeline`, criada de `feat/forge-npc-01` em `94502a9` (Ulfar com visual aprovado em 01/12/2026). Worktree: `C:\Users\kaio-\workspace\agi-forge-character-pipeline`. Sem merge na main, sem tag. Planejamento de origem: Knowlogy `knowledge/roadmaps/CHARACTER_LAB.md` (§ NPC-01C).

Estado: **entregue para avaliação do responsável**. O Ulfar é gerado por um pipeline reutilizável, configurado por arquivo, com cache incremental por conteúdo, perfis `preview` e `final` e uma CLI. Nenhum algoritmo artístico mudou.

## 1. Preservação do Ulfar

- **Cópia somente leitura** da entrega aprovada (290 arquivos, 444 MB, conferidos por SHA-256): `C:\Users\kaio-\workspace\agi-forge-references\npc-01-ulfar-approved-94502a9\`, lista de hashes ao lado (`npc-01-ulfar-approved-94502a9.sha256`). A worktree original (`agi-forge/.claude/worktrees/forge-npc-01`) e a branch `feat/forge-npc-01` não foram tocadas.
- **Referência por conteúdo** versionada: [`artifacts/npc-01/ulfar-approved.reference.json`](../artifacts/npc-01/ulfar-approved.reference.json) — specs e seed, versões das ferramentas, registro do build aprovado (hash da geometria, tempos, tamanhos), e digests do conteúdo decodificado: lista de peças, materiais, landmarks, esqueleto, cada array de cada peça (posições, faces, UVs, normais, pesos de construção e de skin), pixels de cada textura (autoria 4096 e exportação 2048) e, por GLB, atributos de cada primitiva, índices, skin e inverse binds, nós/TRS, materiais, pixels das imagens embutidas, canais de animação e `asset.extras`.
- **Comparação do Ulfar reconstruído pelo pipeline (perfil final, cache vazio) com o aprovado** (`tools/pipeline/ulfar_reference.py compare`, relatório em [`artifacts/npc-01c/compare-ulfar-final.json`](../artifacts/npc-01c/compare-ulfar-final.json); o mesmo resultado em duas reconstruções independentes):

  | Conteúdo | Resultado |
  |---|---|
  | Geometria do corpo (`geometry_sha256` `d099184c…`, UVs `21b7222c…`), landmarks, esqueleto (53 ossos: nomes, pais, cabeças, caudas, rolls), pesos MPFB2 do corpo | **idênticos** |
  | 25 peças: posições, faces, UVs, normais | **idênticas** (bit a bit) |
  | Pesos de skin de 23 das 25 peças | **idênticos** |
  | Pesos de skin da camisa e da calça; pesos de construção das 3 shells (camisa, calça, botas) | **diferem em 1 ulp de float32** (≤ 6e-8) — achado NPC01C-F04, §11 |
  | 43 texturas de autoria (pele 4096, roupas, atlas, olhos) e 43 cópias de exportação (2048), pixels decodificados | **idênticas** |
  | Materiais (24), lista e ordem das peças | **idênticos** |
  | GLB estático | **idêntico byte a byte** (`37663b72…`) |
  | GLBs engine e PBR: atributos de todas as primitivas, índices, skin e inverse binds, nós/TRS, materiais, imagens, 7 animações, `asset.extras` | **idênticos, exceto `WEIGHTS_0` da camisa (103 vértices) e da calça (15 vértices)**, 1 ulp; `JOINTS_0` idênticos; mesmo tamanho em bytes |
  | Khronos (engine/PBR/estático) | 0 erros; 25 / 34 / 9 avisos, **os mesmos do aprovado** |
  | QC de poses (10 quadros por clipe) | **igual à tabela do NPC-01 §6** (Idle barba 7,9 %, Walk avental 6,1 %, Jog saia 11,9 %, Sprint cinto 14,9 %, Roll cinto 23,1 %, Sword barba 18,8 %) |
  | Bind pose reconstruída | 4,0e-7 m (igual) |

  **Renders e animação** (pedido de revisão do responsável): 9 vistas finais (40 amostras, mesmas câmeras dos renders aprovados) do Ulfar reconstruído diferem do aprovado em 0,005–0,011 % dos pixels, no máximo 1 nível em 255 ([`render-compare-final.json`](../artifacts/npc-01c/render-compare-final.json), `tools/pipeline/render_compare.py`); renderizar de novo o bundle **aprovado** dá a mesma ordem (0,008 %, 1 nível): é ruído do Cycles/denoiser entre execuções, e os renders em repouso não usam pesos de skin. Skinning dos dois GLBs engine em todos os 276 quadros dos 7 clipes: deslocamento máximo **0,14 µm**, só camisa e calça ([`pose-diff-engine.json`](../artifacts/npc-01c/pose-diff-engine.json), `tools/pipeline/pose_diff.py`).

  Conclusão: anatomia, aparência, cabelo, barba, roupas e identidade preservados. A única mudança efetiva é numérica (1 ulp em 118 vértices), consequência da remoção da mutação in-place dos pesos, e está **submetida à sua avaliação**. Os bytes aprovados continuam na cópia preservada; se você preferir mantê-los como saída do pipeline, a dupla normalização pode virar uma opção explícita do preset (não implementada).

## 2. Arquitetura

```
specs/npc/<id>/<id>.build.json ──load_build──▶ CharacterBuild (id, anatomia, aparência, seed, presets, rig, variantes)
                                                      │  + Profile (preview | final)
                                                      ▼
                                        graph.build_graph ──▶ etapas (StageDef: deps, params efetivos, entradas,
                                                      │                código, ferramentas)
                                                      ▼
                         runner.Builder ── para cada etapa: chave → fingerprint → Store.lookup
                                │                 hit: reutiliza (arquivos verificados por SHA-256)
                                │                 miss: executa em diretório privado → publica atomicamente
                                ▼
           out/characters/<id>/<perfil>/  (visão: bundle/, glb/, renders/, build-manifest.json, build.log)
```

| Módulo (`src/agi_forge/character_lab/pipeline/`) | Papel |
|---|---|
| `build_spec.py` | contrato `character-build` 0.1.0; presets implementados; auditoria dos campos da aparência |
| `profiles.py` | perfis `preview` e `final` |
| `graph.py` | grafo de etapas: dependências, parâmetros efetivos, arquivos lidos, código e ferramentas de cada etapa |
| `steps/*.py` | uma família de etapas por módulo (`body`, `eyes`, `skin`, `hair`, `garments`, `weights`, `assemble`, `blender`, `qc`); algoritmos movidos de `tools/npc01/build_ulfar.py` sem alteração |
| `store.py` | cache por conteúdo: npz determinístico, publicação atômica, verificação, quarentena, trava da saída |
| `runner.py` | plano, execução, motivos, logs, visão de saída e `build-manifest.json` |
| `sources.py` | identidade do código (fecho de imports por AST) e das ferramentas |
| `finalize.py` | finalização e checagens do GLB (movida de `tools/npc01/finalize_glb.py`, mesmas regras) |
| `reference.py` | digests de conteúdo de bundle e GLB |

Os algoritmos artísticos continuam em `character_lab/appearance/` (pele, olhos, cabelo, roupas, bake) e no backend; as únicas mudanças neles são um parâmetro opcional `progress` em `bake_skin`/`bake_cloth` (relata blocos concluídos; o resultado depende do tamanho do bloco, que não mudou, e não do número de processos).

Wrappers mantidos: `tools/npc01/build_ulfar.py` (roda o pipeline e liga o bundle no layout antigo), `tools/npc01/finalize_glb.py` (mesma CLI), `tools/npc01/blender_ulfar.py` e `qc_poses.py` (inalterados, chamados pelo pipeline).

### Grafo de etapas

```
body ──┬── eyes ──── hair ──┬── weights ──┐
       ├── garments ────────┘             │
       │      └── garment_texture.<peça> ─┤   (8 peças texturizadas, um bake cada)
       └── skin ──────────────────────────┴── assemble ──┬── export.<variante> ── qc.<variante>
                                                          └── render.<vistas>   (sob pedido)
```

| Etapa | Lê (dependências) | Parâmetros efetivos | Produz |
|---|---|---|---|
| `body` | — | spec de anatomia (conteúdo), rig | `body.npz` (malha, UVs, rig, pesos MPFB2, índices dos helpers), `parts/body.npz` (sem os helpers dos olhos), relatório (hash da geometria, landmarks, integridade) |
| `eyes` | `body.npz` | seed, preset, `eyes.clearance_mm`, tamanho da textura | globos ajustados (`parts/eye_*.npz`), `eye_albedo/roughness.png`, ajuste |
| `hair` | `body.npz`, landmarks, ajuste dos olhos | seed, groom | 6 peças de cards, 3 atlas + cópias da engine, materiais, ponto da amarra |
| `garments` | `body.npz`, landmarks | seed, outfit | 16 peças, lista de peças |
| `garment_texture.<peça>` | a peça, juntas do corpo | seed, material, tamanho, **só a cor que o material lê** | albedo PBR/engine, normal, rugosidade |
| `skin` | `body.npz`, landmarks | seed, preset, tamanho | albedo PBR/engine, normal, rugosidade, cavidade |
| `weights` | geometria de todas as peças, ponto da amarra | rig | `weights/<peça>.npz` |
| `assemble` | tudo acima | id, cores (materiais), limite de exportação | bundle autocontido |
| `export.<v>` | bundle de exportação, hash da geometria | variante, id, seed, hashes das specs, conjunto de animações (SHA-256) | GLB, checagens, retarget, proveniência |
| `qc.<v>` | GLB | quadros do QC de poses | relatórios Khronos (erros e avisos separados) e de poses |
| `render.<vistas>` | bundle de autoria | vistas, amostras | PNGs |

**Mutação entre etapas — corrigida no contrato, não contornada:**

| Antes (`build_ulfar.py`) | Agora |
|---|---|
| `garment_textures` reescrevia `parts_garments.json` (materiais `tex_*`) | as texturas não escrevem nada fora da própria entrada; `assemble` deriva os materiais `tex_*` da lista de peças |
| `assemble` recriava `parts/body.npz` e os olhos (apagando `skin_weights` já gravados) | `parts/body.npz` é saída do `body`, os olhos do `eyes`; `assemble` grava **novos** arquivos (geometria + `skin_weights`) |
| `weights` adicionava `skin_weights` nos NPZ existentes | `weights/<peça>.npz` próprios |
| `assemble` coletava `parts_*.json` por glob (qualquer arquivo no diretório entrava) | cada etapa lê arquivos nomeados das entradas das dependências; nada lê o diretório de saída |
| cópias 2k recriadas só se `mtime` da fonte fosse maior | cópias feitas do conteúdo, dentro da entrada da montagem |
| `build.json` acumulava registros por etapa com tempos | chave sem dados voláteis; tempos só em `manifest.metrics` e no `build-manifest.json` |

## 3. Contrato de build (`schemas/character-build-0.1.0.schema.json`)

```json
{"schema": "agi-forge.character-lab.character-build", "schema_version": "0.1.0",
 "character_id": "npc-01-ulfar", "anatomy_spec": "npc-01.anatomy.json", "appearance_spec": "npc-01.appearance.json",
 "seed": null,
 "presets": {"skin": "ulfar-skin.v1", "eyes": "ulfar-eyes.v1", "groom": "ulfar.v1", "outfit": "ulfar.v1"},
 "rig_profile": "mpfb2.game_engine",
 "export": {"variants": ["engine", "pbr", "static"], "animation_set": "ual-standard.v1"}}
```

Perfil e diretório de saída são escolhidos na execução. As specs históricas (anatomia 0.4.0, aparência 0.1.0) não mudaram de forma nem de significado. Valores não implementados são recusados (`preset de groom 'long-braids.v1' is not implemented (available: ulfar.v1)`). `seed` no build substitui a seed da aparência (streams `appearance.*`); a anatomia mantém a própria.

**Campos de `npc-01.appearance.json`** (`agi-forge character plan` imprime esta tabela):

| Classe | Campos | Efeito |
|---|---|---|
| consumido | `seed`; `skin.texture_size` (tamanho da pele no perfil final; preview usa min(1024, valor)); `eyes.clearance_mm`; `garments.{shirt,trousers,apron,boots,belt}.colour_srgb` | muda o asset |
| verificado | `schema`, `schema_version`, `anatomy_spec` (tem de apontar a mesma anatomia do build) | só validação |
| **ignorado** | `skin.engine_texture_size` (o limite de exportação é do perfil), `eyes.iris`, `hair.colour_srgb`, `hair.grey_fraction_*`, `hair.scalp_length_m`, `hair.beard_length_m`, `hair.moustache_length_m` | **nenhum**: os presets `ulfar-eyes.v1` e `ulfar.v1` fixam esses valores no código |
| descritivo | `character_id`, `concept`, `skin.model`, `hair.style`, `garments.*.material`, `sleeves`, `length`, `height`, `buckle` | nenhum |

Antes desta unidade só `seed` e as cinco cores eram lidos; `skin.texture_size` e `eyes.clearance_mm` coincidiam com constantes do código (4096 e 0,25 mm) e passaram a ser lidos de fato (mesmo valor ⇒ mesmo resultado). O Forge **não** controla por JSON cor do cabelo, grisalho, comprimento da barba, cor dos olhos nem pele; há teste que prova que editar esses campos não altera nenhuma etapa.

## 4. Cache incremental

**Chave de uma etapa** (JSON canônico; fingerprint = SHA-256): versão do pipeline e do contrato da etapa; SHA-256 de cada arquivo de código que a etapa pode executar (fecho dos imports `agi_forge` a partir do módulo da etapa, inclusive imports dentro de funções; scripts Blender/validador); dados (`character_lab/data/**`, manifesto de proveniência do Anny, para o corpo); versões de Python, numpy, scipy, Pillow (e torch/anny no corpo, pygltflib/Blender na exportação, Node/glTF-Validator no QC); parâmetros efetivos; SHA-256 de cada arquivo de dependência que a etapa lê. Fora da chave: horário, duração, máquina, número de processos, caminhos.

**Corte antecipado**: a chave usa o conteúdo da saída da dependência, não a chave dela. Se o corpo for recalculado (por exemplo, código editado num comentário) e sair idêntico, a pele (448 s) é reutilizada.

**Armazenamento** (`out/.forge-cache/<etapa>/<fingerprint[:32]>/`, ou `--cache`, ou `AGI_FORGE_CACHE`): a etapa escreve em `.tmp/<etapa>-…-<pid>-…`; o manifesto (arquivos, tamanhos, SHA-256, chave, métricas) é escrito por último e o diretório é renomeado de uma vez. Um hit exige manifesto legível com o mesmo fingerprint e cada arquivo com o tamanho e o SHA-256 registrados (`--verify size` só confere tamanhos). Entrada inválida vai para quarentena e a etapa roda de novo. Os NPZ são gravados com data fixa no zip (os do `numpy.savez_compressed` mudam de bytes a cada execução), então cada saída é determinística por bytes.

**Invalidação** — exemplos medidos ou testados:

| Mudança | Reexecuta |
|---|---|
| nada | nada |
| cor da camisa | 4 bakes de linho, montagem, exportações, QC |
| cor da calça | bake da calça, montagem, exportações, QC |
| `skin.texture_size` | pele, montagem, exportações, QC |
| perfil de exportação (limite de textura) | montagem, exportações, QC |
| spec de anatomia | tudo o que depende do corpo (tudo) |
| código de `appearance/skin.py` | pele (e o que depende dela, se a saída mudar) |
| código de `steps/assemble.py` | montagem em diante; não a pele |
| campo ignorado/descritivo da aparência | nada (exportação registra o novo hash da aparência na proveniência) |

**Concorrência**: dois builds no mesmo diretório de saída são recusados (`refused: … is being built by process N`); trava de processo morto é retomada. Builds diferentes compartilham o cache com segurança: duas publicações do mesmo fingerprint mantêm uma entrada verificada.

**Retomada**: rodar o mesmo comando retoma. Etapas publicadas são reutilizadas; a etapa interrompida roda de novo; diretórios temporários de processos mortos são removidos. O `build-manifest.json` marca `running`/`failed`/`complete`.

**Isolamento**: cada personagem e perfil tem sua visão de saída (`out/characters/<id>/<perfil>`; outro id ou perfil no mesmo diretório é recusado). Entradas do cache são compartilhadas só quando a chave é idêntica, isto é, quando o resultado seria o mesmo: corpo, cabelo, roupas e pesos não dependem do perfil e servem aos dois; pele, olhos, bakes de roupa, montagem e exportações têm o tamanho na chave e nunca se misturam.

## 5. Perfis

| | preview | final |
|---|---|---|
| pele | min(1024, `skin.texture_size`) | `skin.texture_size` (4096) |
| olhos | 512 | 1024 |
| roupas (camisa, calça, botas / saia, avental / punhos, cinto) | 1024 / 512 / 256 | 4096 / 2048 / 1024 |
| atlas de cabelo | iguais (etapa independente do perfil) | iguais |
| exportação | só `engine`, texturas ≤ 1024 | `engine`, `pbr`, `static`, texturas ≤ 2048 |
| QC | Khronos | Khronos + QC de poses (10 quadros por clipe) |
| render (`--render`) | 3 vistas de rosto + 2 de corpo, 16 amostras, resolução menor | 22 vistas, 40 amostras |

O preview usa os mesmos algoritmos, seed e parâmetros artísticos; a pele faz o mesmo bake com o detalhe fino limitado pelo tamanho do texel (os poros somem abaixo de ~0,3 mm/texel, por construção do algoritmo aprovado). Não há paridade estética prometida entre resoluções. Comparação do rosto (render final aprovado, 40 amostras, pele 4096 × render preview, 16 amostras, pele 1024): [`artifacts/npc-01c/approved_final_vs_new_preview_face.jpg`](../artifacts/npc-01c/approved_final_vs_new_preview_face.jpg) — mesma identidade; o preview perde as rugas finas da testa.

## 6. CLI

```powershell
uv run agi-forge character plan specs/npc/npc-01/npc-01.build.json --profile final
```

```powershell
uv run agi-forge character build specs/npc/npc-01/npc-01.build.json --profile preview --render
```

```powershell
uv run agi-forge character build specs/npc/npc-01/npc-01.build.json --profile final
```

```powershell
uv run agi-forge character build --spec specs/npc/npc-01/npc-01.anatomy.json --appearance specs/npc/npc-01/npc-01.appearance.json --profile preview --out out/character
```

Opções: `--out DIR`, `--cache DIR`, `--force ETAPA` (nome ou prefixo, repetível: `--force skin`, `--force garment_texture`), `--until ETAPA` (para depois dela), `--render [VISTAS]`, `--workers N` (padrão: núcleos − 2, máx. 14), `--verify hash|size`, `--normal-priority` (por padrão o build roda com prioridade abaixo do normal para o desktop continuar responsivo). Códigos de saída: 0 ok, 1 falha de etapa, 2 entrada inválida, 3 saída ocupada por outro build.

Saída: `bundle/` (o que o Blender lê), `glb/<id>-<variante>.glb` + `.check.json`, `.retarget.json`, `.provenance.json`, `.khronos.json/.txt`, `.qc_poses.json`; `renders/<vistas>/`; `build-manifest.json` (estado, etapas, motivo, fingerprint, tempos por tipo, chaves); `build.log`.

## 7. Observabilidade

Cada etapa imprime uma linha `HIT`/`RUN`/`DONE`/`FAIL` com fingerprint, motivo (o que mudou desde o último build desta saída: parâmetro antigo → novo, entrada, código, ferramenta; ou o artefato ausente/corrompido), duração, arquivos e MB produzidos. Progresso só quando é real: blocos do bake (`chunks 12/53`), peças dos pesos (`parts 25/25`), clipes retargetados e arquivo exportado (linhas do Blender), no máximo uma linha a cada 10 s. O log completo do Blender fica em `logs/` da entrada. No fim, um resumo por etapa e o total separado em geração, montagem, exportação, QC, render e verificação do cache.

## 8. Variante técnica

`npc-01-variant-indigo` ([build](../specs/npc/npc-01-variant-indigo/npc-01-variant-indigo.build.json), [aparência](../specs/npc/npc-01-variant-indigo/npc-01-variant-indigo.appearance.json)): o Ulfar com a camisa de linho tingida de azul (`garments.shirt.colour_srgb` `[0.70, 0.64, 0.52]` → `[0.24, 0.31, 0.45]`, um campo já consumido). Identificador, specs e diretório de saída próprios; a anatomia é a do NPC-01 (referenciada, não copiada); proveniência em `glb/*.provenance.json` e `build-manifest.json`. Nenhuma linha de orquestração nova: o mesmo comando com outro arquivo de build. Não é estudo de diversidade (B4).

- **Plano antes do build** ([`artifacts/npc-01c/plan-variant-final.txt`](../artifacts/npc-01c/plan-variant-final.txt)): corpo, olhos, cabelo, roupas, pesos, pele e os bakes de calça, botas, avental e cinto **vêm do cache do Ulfar**; rodam só os 4 bakes de linho (camisa, saia, punhos), a montagem, as 3 exportações e os QCs.
- **Diferença de conteúdo** ([`artifacts/npc-01c/variant-vs-ulfar.json`](../artifacts/npc-01c/variant-vs-ulfar.json)): nos GLBs, só os pixels dos albedos de linho (4 imagens por GLB); normal e rugosidade do linho, geometria, UVs, pesos, esqueleto e animações idênticos. No bundle, além disso, o id e a cor base dos materiais de linho. Khronos 0 erros (25/34/9 avisos, como o Ulfar); QC de poses igual.
- Visual: [`artifacts/npc-01c/ulfar_vs_variant_preview.jpg`](../artifacts/npc-01c/ulfar_vs_variant_preview.jpg) (preview, Cycles 16 amostras).

![Ulfar e variante, preview](../artifacts/npc-01c/ulfar_vs_variant_preview.jpg)

## 9. Medições

Ryzen 7 5800X (16 threads), 14 processos nos bakes, prioridade abaixo do normal, uma execução de cada (registros com carga da CPU e processos antes/depois em [`artifacts/npc-01c/bench/`](../artifacts/npc-01c/bench/), gravados por `tools/pipeline/bench.py`). Cache do modelo Anny já presente (NPC01C-F03). Segundos por etapa; "hit" = reutilizada (verificação incluída no total).

| Etapa | **A** frio final | **B** repetição | **C** variante final | **D** frio preview | **D2** preview após final | **D3** variante preview |
|---|--:|--:|--:|--:|--:|--:|
| body | 14,2 | hit | hit | 11,8 | hit | hit |
| eyes | 10,9 | hit | hit | 2,2 | 2,3 | hit |
| hair | 23,4 | hit | hit | 18,2 | hit | hit |
| garments | 10,7 | hit | hit | 8,2 | hit | hit |
| weights | 52,7 | hit | hit | 43,8 | hit | hit |
| garment_texture (8) | 181,2 | hit | 101,1 (4 de linho) | 30,8 | 31,4 | 17,2 (4) |
| skin | 397,5 | hit | hit | 26,1 | 26,1 | hit |
| assemble | 9,6 | hit | 10,4 | 1,8 | 1,8 | 1,8 |
| export (engine / pbr / static) | 16,4 / 12,9 / 4,7 | hit | 12,9 / 19,4 / 7,4 | 10,9 | 11,0 | 11,0 |
| qc (engine / pbr / static) | 27,3 / 0,4 / 0,2 | hit | 25,2 / 0,7 / 0,4 | 0,4 | 0,4 | 0,4 |
| **geração + montagem** | **700,4** | 0 | **111,6** | **143,1** | **61,6** | **19,0** |
| **exportação** | **34,0** | 0 | **39,7** | **10,9** | **11,0** | **11,0** |
| **QC** | **27,9** | 0 | **26,3** | **0,4** | **0,4** | **0,4** |
| verificação do cache | 0 | 1,3 | 0,6 | 0 | 0,3 | 0,5 |
| **total do build** | **766,2** | **1,5** | **179,7** | **156,1** | **74,5** | **31,7** |
| comando inteiro (com imports) | 767,4 | **2,1** | 180,4 | 157,3 | 75,1 | 32,3 |

- **A** (cold): pipeline inteiro sem cache, dados reais, perfil final. O NPC-01 registrava ~842 s só de geração (sem exportação). Aqui a geração levou 700 s, com os mesmos algoritmos e os mesmos tamanhos. Não atribuo a diferença a otimização: o registro anterior não guardava a carga da máquina.
- **B** (warm): mesma especificação, **1,5 s** (2,1 s com o interpretador), verificando o SHA-256 de todos os arquivos das 21 entradas (317 MB). Meta aspiracional de ~10 s atingida nesta máquina.
- **C** (alteração focal de aparência): a variante reaproveita 10 etapas do Ulfar (o corpo e a pele somam 412 s) e recalcula só o que depende da cor: **180 s** contra 766 s. Os últimos ~40 s de C coincidiram com o início de uma compilação MSVC externa (carga 79 % ao fim): `export.pbr` 19,4 s contra 12,9 s em A.
- **D** (preview a frio): **156 s**, 4,9× mais rápido que o final. Pesos (44 s), cabelo (18 s) e corpo (12 s) não dependem do perfil e dominam o preview a frio. **D2**: logo depois de um final, o preview reaproveita essas etapas: **75 s**. **D3**: a variante em preview depois do Ulfar em preview: **32 s**.
- **Render** (sob pedido, `--render`): preview Cycles com 5 vistas e 16 amostras, **148 s** (26–35 s por vista); o render final (22 vistas, 40 amostras, ~90 s por vista no NPC-01) não foi executado nesta unidade.
- **E** (mudança de código, corte antecipado): depois de editar `steps/eyes.py` e `steps/hair.py`, o build final recalculou olhos, cabelo e montagem e **reutilizou as 3 exportações e os QCs**, porque o bundle saiu idêntico (45 s; a máquina saía de uma compilação externa, tempos não comparáveis).
- **Descartados**: uma primeira execução de D e de D2 coincidiu com uma compilação MSVC externa (`cl.exe` em ~12 núcleos, carga 59–99 %); os registros ficam marcados `CONTAMINATED-msvc-build` e não entram na tabela. Também não entram os builds de desenvolvimento antes do código final.
- Disco: o cache do final mais a variante ocupa 547 MB (entradas e saídas compartilham arquivos por link físico); o cache do preview, 43 MB.

## 10. Validação

- **Suíte**: `uv run pytest` → **411 aprovados, 1 xfail estrito histórico (CL-B03), 0 skip** (base relatada: 357 + 1 xfail; +54 testes novos), 370 s. Nenhum teste, tolerância ou critério anatômico existente foi afrouxado; nenhum golden mudou (`tests/golden.json` intacto). O único teste antigo alterado é o fixture de `test_npc01_appearance.py`, que agora obtém corpo e olhos pelas etapas do pipeline (mesmas asserções).
- **Novos testes**:
  - `test_pipeline_cache.py` (17, grafo sintético): sem cache, cache válido, alteração de entrada, dependência indireta e corte antecipado, plano sem execução, artefato ausente, artefato corrompido (mesmo tamanho), mudança de versão de algoritmo, etapa interrompida nunca concluída e retomada, restos de processo morto, reconstrução forçada com checagem de determinismo, publicação concorrente, trava da saída (viva e órfã), recusa de outro personagem/perfil na mesma saída, visão de saída sem arquivos antigos, NPZ determinístico, dados voláteis fora da chave.
  - `test_pipeline_contracts.py` (36): contrato de build, recusas, schema JSON, auditoria dos campos da aparência (ignorados não mudam nenhuma etapa; a cor da camisa só muda os 4 bakes de linho e a montagem), perfis (o final reproduz as resoluções aprovadas registradas na referência), compartilhamento só das etapas independentes de perfil, variante, fecho de código por etapa (a pele não depende da montagem nem da mecânica do cache), cada material de tecido lê só a cor declarada.
  - `test_pipeline_real.py` (1, Anny): build real em resolução reduzida a frio, repetição (15/15 do cache, mesmos fingerprints) e recomputação forçada de 8 etapas com bytes idênticos; corpo com o `geometry_sha256` e o `texcoord_sha256` aprovados.
- **Equivalência a frio × reutilizado**: B reutiliza as 21 entradas de A (mesmos fingerprints e arquivos); E mostra corte antecipado com bundle idêntico; o teste real recomputa etapas e compara bytes.
- **GLBs**: o finalizador do NPC-01 (MASK 0,45, dupla face, checagens M5) roda em toda exportação animada: 1 skin, ≤ 4 influências, soma dos pesos − 1 ≤ 1,4e-7, **bind pose reconstruída a 4,0e-7 m**, samplers LINEAR. Khronos glTF Validator 2.0.0-dev.3.10 em todo GLB gerado (Ulfar e variante, final e preview): **0 erros**; avisos separados: engine 25, PBR 34, estático 9 (os mesmos do aprovado).
- **Compatibilidade**: os dados do GLB engine são os do aprovado (salvo NPC01C-F04), que passou pelos testes do AGI Motion M5 no NPC-01; **não** reexecutei a engine nem declaro M6/M7.

## 11. Achados

| Id | Achado | Tratamento |
|---|---|---|
| **NPC01C-F01** | Os GLBs aprovados **não contêm** `asset.extras.agi_forge` (id, hashes das specs e da geometria, seed, status de licença), ao contrário do que diziam NPC-01_ULFAR §5 e LICENSING: `pygltflib.GLTF2.save(fname, asset=Asset())` substitui o objeto `asset` e descarta os extras definidos antes | **Mantido idêntico ao aprovado, aguardando sua decisão.** A proveniência segue ao lado de cada GLB em `<id>-<variante>.provenance.json` (`embedded_in_glb: false`). Correção proposta: `gl.save(out, asset=gl.asset)`, que muda só o JSON do GLB (não geometria, pesos nem imagens). Documentos corrigidos |
| **NPC01C-F04** | Os pesos de construção (`weights`) das peças shell aprovadas (camisa, calça, botas) não são os gerados pela construção: a etapa `weights` da versão `4d06fd1` gravava os pesos de skin **por cima** do array `weights` do NPZ (mutação in-place); as execuções seguintes reaplicaram as regras sobre pesos já normalizados. O pipeline novo, sem mutação, calcula uma vez a partir da construção | É a **única diferença de conteúdo** do Ulfar reconstruído (§1): 1 ulp de float32 (≤ 6e-8) num peso de 103 vértices da camisa e 15 da calça nos GLBs engine e PBR; índices de ossos idênticos; deslocamento resultante ≤ ~0,1 µm. **Submetida à sua avaliação**; não reproduzi o defeito |
| NPC01C-F02 | O `build.json` do NPC-01 registrava em `skin.maps` os hashes de todos os PNG presentes no diretório (inclusive atlas de cabelo de uma execução anterior, diferentes dos finais) | Resolvido: cada entrada registra só os próprios arquivos; o `build.json` antigo fica como registro histórico |
| NPC01C-F03 | O cache do modelo Anny (896 MB) fica em `.cache/anny` relativo ao diretório de trabalho; a primeira geração do corpo numa worktree nova levou 143 s (depois, 14–17 s) | Registrado; backend não alterado. `AGI_FORGE_CACHE_DIR` compartilha o cache |

## 12. Limitações e riscos

- **Presets únicos.** Só existem os presets do Ulfar (`ulfar-skin.v1`, `ulfar-eyes.v1`, groom e outfit `ulfar.v1`). O contrato está pronto para outros, mas cada preset novo é algoritmo novo, com código e testes (v0.4/B4). Cor do cabelo, grisalho, comprimentos, íris e pele não são controláveis por JSON (NPC01C-B02).
- **Blender por variante.** Cada exportação abre o Blender e refaz o retarget dos 7 clipes. A lista de vistas de render vive no mesmo script da exportação: editá-la invalida as exportações (conservador; NPC01C-B01).
- **Identidade do código é conservadora.** Qualquer edição num arquivo do fecho de imports de uma etapa (inclusive comentário) a invalida; o corte antecipado evita a cascata quando a saída não muda. Bibliotecas são identificadas pela versão, não pelo conteúdo instalado.
- **Cache local sem limpeza automática.** Entradas antigas ficam em `out/.forge-cache`. Remover o diretório é seguro: o próximo build recria.
- **Concorrência.** Builds na mesma saída são recusados; builds diferentes podem calcular a mesma etapa ao mesmo tempo (trabalho duplicado, resultado único e verificado). Sem trava distribuída, por decisão.
- **Links físicos.** A saída e o bundle compartilham arquivos com o cache; editar um arquivo da saída no lugar corromperia a entrada — detectado pelo SHA-256 no próximo uso e recalculado.
- **Preview não é o final.** Mesmos algoritmos e identidade, resolução menor: poros e micro-relevo somem na pele 1024 (por construção do algoritmo aprovado), texturas de exportação a 1024. Sem promessa de paridade estética.
- **Pendências do NPC-01 intactas** (NPC01-B01..B09): roupa atravessada pelas coxas em trote/corrida/rolamento/ataque, barba no pescoço, custo de cabelo/barba e ausência de LOD, recorte alfa do cabelo na engine, sem rig facial, dentes e expressões, retarget só por direção, dobras da ancestralidade e CL-B05, licença NAVER. Esta unidade não corrigiu nenhuma.
- **Compatibilidade.** Demonstrada só com o AGI Motion M5 (NPC-01); o GLB engine reconstruído tem os mesmos dados do aprovado, exceto o ulp de NPC01C-F04. Não testei M6/M7 nem rodei a engine nesta unidade.
- **Licença.** Corpo derivado dos tensores NAVER (Apache-2.0 inferido, confirmação pendente): o Ulfar e a variante **não estão aptos para distribuição comercial**.

## 13. Reprodução

Requisitos: `uv sync --extra preview`, `npm ci` em `tools/gltf-validator`, Blender 5.3 (`AGI_FORGE_BLENDER` para outro caminho), UAL Standard em `agi-art-sources/ual/` (`AGI_ART_SOURCES` para outro caminho; SHA-256 conferido a cada exportação).

```powershell
uv run agi-forge character plan specs/npc/npc-01/npc-01.build.json --profile final
```

```powershell
uv run agi-forge character build specs/npc/npc-01/npc-01.build.json --profile final
```

```powershell
uv run python tools/pipeline/ulfar_reference.py compare artifacts/npc-01/ulfar-approved.reference.json out/characters/npc-01-ulfar/final --approved-dir C:/Users/kaio-/workspace/agi-forge-references/npc-01-ulfar-approved-94502a9
```

```powershell
uv run agi-forge character build specs/npc/npc-01-variant-indigo/npc-01-variant-indigo.build.json --profile final
```

```powershell
uv run agi-forge character build specs/npc/npc-01/npc-01.build.json --profile preview --render
```

Comandos antigos (`tools/npc01/build_ulfar.py --stages ...`, `blender_ulfar.py`, `finalize_glb.py`, `qc_poses.py`) continuam funcionando; `build_ulfar.py` roda o pipeline e liga o bundle no layout antigo. Para a engine, o §7 do NPC-01 vale com o GLB de `out/characters/npc-01-ulfar/final/glb/`.
