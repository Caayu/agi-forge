# Licenças e proveniência — v0.1B

Revisão técnica preliminar (v0.1A em 29/11/2026, atualizada na v0.1B) a partir dos arquivos instalados. **Não é parecer jurídico.** Separa licença de **código**, de **dados/modelos** e de **saídas geradas**.

## Componentes que entram na geometria exportada

| Componente | Versão | Origem | Licença | Evidência |
|---|---|---|---|---|
| Anny (código) | 0.6.2 | PyPI `anny-0.6.2-py3-none-any.whl`, sha256 `bad70bdc…27b8d2` | Apache-2.0 (NAVER Corp.) | `anny-0.6.2.dist-info/licenses/LICENSE`, README |
| `anny/data/mpfb2/**` (base.obj, 1 077 targets, rig/pesos `default`) | do wheel 0.6.2 | MakeHuman / MPFB2, adaptado pela NAVER | CC0-1.0 | `data/mpfb2/LICENSE.md`, README |
| `anny/data/faceunits01/**` (52 targets lidos, ações faciais desativadas) | do wheel 0.6.2 | Face Units asset pack (Mika Suominen) | CC0-1.0 | README do Anny (a pasta não tem arquivo de licença próprio) |
| `anny/data/cached/anny.pth` | do wheel 0.6.2 | NAVER (tensores pré-computados) | Apache-2.0 *(inferido)* | O README não lista a pasta; distribuída no wheel Apache-2.0. **Pendente de confirmação pela NAVER.** |
| `anny/data/shape_calibration/boys.pth` **e `girls.pth`** (v0.1B lê os dois) | do wheel 0.6.2 | NAVER. Só o tensor `morphological_age_mapping` é usado (idêntico nos dois arquivos) | Apache-2.0 *(inferido)* | O README não lista a pasta. O docstring de `anny.shape_distribution` descreve o mapeamento como "handcrafted" e as distribuições como calibradas com dados de altura por idade da OMS; os termos dos dados de origem para parâmetros derivados não estão declarados. **Pendente de confirmação pela NAVER.** |
| `anny/data/keypoints/coco.pth` (novo na v0.1B, usado só para medidas B2A, não entra na geometria) | do wheel 0.6.2 | NAVER (pesos de regressão de juntas no padrão COCO) | Apache-2.0 *(inferido)* | Origem não documentada. **Pendente de confirmação pela NAVER.** |

A lista exata de arquivos lidos ao gerar a spec da v0.1A e os seis personagens da v0.1B (construção a frio no primeiro): 1 136 de 1 559 arquivos (dois a mais que na v0.1A: `girls.pth` e `keypoints/coco.pth`), com sha256, licença, status (`declared` ou `inferred_pending_naver_confirmation`) e quais specs leram cada arquivo, está em [`provenance/anny-0.6.2.manifest.json`](../provenance/anny-0.6.2.manifest.json), gerado por `tools/build_provenance_manifest.py` (audit hook do Python; leituras feitas por código nativo não aparecem). `data/soma/**` (Apache-2.0, SOMA-X) **não** é lido na configuração usada.

Arquivos lidos apenas por testes ou sondagens, fora da geração: `data/segmentation/body_parts_segmentation.png` e `.yaml` (teste de orientação UV) e, na sondagem de local changes, alvos de `data/mpfb2/targets/` (CC0) já cobertos pela licença declarada. As sondagens da v0.2B (`tools/probes/defect_correctives.py`, `morphology_capacity.py`) leem também os 62 alvos `data/mpfb2/targets/asym/` (CC0, mesmo `LICENSE.md` da pasta `mpfb2`; não são carregados pelo Anny), quatro ações faciais de `data/faceunits01` (CC0 segundo o README do Anny; a pasta não tem licença própria), `face_segmentation` com o mapa de segmentação e os alvos macro `race` (CC0) com `phenotypes="all"`. Nada disso entra em geração ou asset. Os corretivos prototipados derivam da geometria do Anny e, se adotados, herdam o status *inferido* de `cached/anny.pth`.

## Dados derivados: corretivos anatômicos (v0.2B B1)

| Item | Origem | Status |
|---|---|---|
| `src/agi_forge/character_lab/data/correctives/agi-forge.correctives.v1/` (`toes.lateral_separation.json`, `lips.commissure_separation.json`, `manifest.json`) | Gerados por `tools/correctives/build_correctives.py` (código do AGI Forge, sem código GPL) a partir da geometria de repouso do Anny 0.6.2: alvos MakeHuman/MPFB2 (CC0), combinados pelos tensores NAVER de `data/cached/anny.pth`; a região da boca vem do suporte dos alvos `mpfb2/targets/mouth/*` (CC0) | **Herda a licença inferida** de `cached/anny.pth`. O manifesto registra os hashes dos arquivos de origem, do modelo de origem e da topologia, e o status `inherits_inferred_license` |

As ações faciais (`faceunits01`, CC0 segundo o README) e o modelo de sondagem com todos os local changes são usados só na geração dos dados e na validação (`jawOpen`), não na geometria exportada. Os corretivos **não** mudam o status comercial: continuam sem autorização comercial definitiva enquanto a licença dos tensores NAVER for inferida.

## Morfologia (v0.2B B2)

Os deltas da morfologia são os alvos MakeHuman/MPFB2 (`anny/data/mpfb2/targets/**`, **CC0-1.0**) já presentes no wheel, lidos diretamente; o SHA-256 de cada um dos 202 arquivos usados está em `data/morphology/anny-bindings.v1.json` e é conferido em execução e, por teste, contra o manifesto de proveniência. Os vínculos, faixas e decisões são dados do AGI Forge. Os personagens gerados continuam derivados dos tensores NAVER (licença inferida): **sem autorização comercial**.

## NPC-01 Ulfar (vestido, texturizado, rigado, animado)

| Componente | Origem | Licença | Observação |
|---|---|---|---|
| Corpo | Anny 0.6.2 + corretivos v1 + morfologia B2 + `body.ancestry` (spec 0.4.0, experimental) | herda o status acima | Derivado dos tensores NAVER: **sem autorização comercial** |
| Esqueleto `game_engine` (53 ossos) e pesos do corpo | `anny/data/mpfb2/rigs/standard/rig.game_engine.json` e `weights.game_engine.json` (MPFB2, no wheel do Anny); juntas posicionadas pelas juntas de repouso do próprio Anny | CC0-1.0 (dados MPFB2); posições derivadas dos tensores NAVER | SHA-256 dos arquivos em `build.json` (`body.rig.source_files_sha256`). Nenhum código do MPFB2/Blender (GPL) copiado: o rig é lido como dado |
| Pele, olhos, cabelo, barba, sobrancelhas, cílios, roupas, cinto e fivela | Gerados por código do AGI Forge (`character_lab/appearance/`), seed e paleta em `specs/npc/npc-01/npc-01.appearance.json` | Próprios do projeto | Nenhuma textura, cabelo ou roupa de terceiros. A geração procedural **não** remove as obrigações dos dados de base (corpo NAVER) |
| Clipes `Idle_Loop`, `Walk_Loop`, `Jog_Fwd_Loop`, `Sprint_Loop`, `Roll`, `Sword_Attack`, `Spell_Simple_Shoot` | Universal Animation Library [Standard] (Quaternius), `Godot/AnimationLibrary_Godot_Standard.glb`, sha256 `1b7bf678…01eee5c`, cópia local em `agi-art-sources/ual/` (mesma usada pelo AGI Motion M5) | CC0-1.0 (`License.txt` do pacote) | Retargetados offline (`tools/npc01/blender_ulfar.py`) para o `game_engine`; o manequim da UAL não é distribuído |
| Blender 5.3 | ferramenta externa (render, retarget, exportador glTF) | GPL-3.0-or-later | Chamado como processo; os scripts em `tools/npc01/` rodam dentro dele e não são linkados ao pacote |

O NPC-01 **não está liberado para distribuição comercial** enquanto a confirmação da NAVER estiver pendente. Correção (NPC-01C, achado NPC01C-F01): esse status **não** está embutido nos GLBs aprovados — o `pygltflib` descarta `asset.extras` ao salvar. Ele acompanha cada GLB em `<id>-<variante>.provenance.json` (e no `build-manifest.json`) até o responsável decidir sobre embuti-lo, o que mudaria o JSON dos GLBs aprovados.

A variante técnica `npc-01-variant-indigo` (NPC-01C) usa o mesmo corpo e a mesma aparência procedural com outra cor de camisa: mesmas obrigações e o mesmo bloqueio comercial.

## Excluídos

| Componente | Motivo | Controle |
|---|---|---|
| `noncommercial.zip` do Anny (anny2smpl/anny2smplx; topologias `smpl`, `smplx`) | Licença não comercial | Nunca baixado. O adaptador substitui `anny.paths.download_noncommercial_data` por uma função que falha, e a allowlist aceita só rig `anny` e topologia `anny`. Ambos têm teste. |
| Extra `anny[smpl]` (smplx, chumpy) | Família SMPL, não comercial | Não instalado |
| Extra `anny[examples]` | Desnecessário (gradio, py-soma-x) | Não instalado |
| SMPL-X, SMPL, FLAME, Meshcapade | Não comerciais ou pagos | Fora do projeto |

## Ferramentas (não entram no asset)

| Ferramenta | Versão | Licença |
|---|---|---|
| PyTorch (CPU) | 2.15.0+cpu | BSD-3-Clause e componentes (Apache-2.0, MIT etc.) |
| NumPy | 2.5.5 | BSD-3-Clause e componentes |
| roma | 1.8.0 | BSD-3-Clause |
| warp-lang (dependência obrigatória do Anny; o wheel embute NVRTC) | 1.19.0 | Apache-2.0 (Warp); componentes CUDA sob termos da NVIDIA |
| trimesh | 5.2.2 | MIT |
| pygltflib | 1.16.5 | MIT |
| matplotlib (preview) | 3.11.2 | PSF-based (matplotlib) |
| Khronos glTF-Validator (npm) | 2.0.0-dev.3.10 | Apache-2.0 |
| Blender (inspeção externa, chamado como processo) | 5.3.0 | GPL-3.0-or-later. Os scripts em `tools/blender/` rodam dentro do Blender e não são linkados ao pacote `agi_forge` |
| pytest, jsonschema | 9.2.0, 4.26.0 | MIT |

Versões exatas e hashes de todas as dependências Python estão em `uv.lock`.

## Status comercial

**Não há autorização comercial definitiva.** O código do Anny (Apache-2.0) e os assets MakeHuman/MPFB2 e Face Units (CC0) têm licença declarada. Os tensores NAVER que entram na geração (`cached/anny.pth`, `shape_calibration/*.pth`), e os dados de corretivos derivados deles (v0.2B B1), e os pesos de keypoints usados nas medidas (`keypoints/coco.pth`) têm licença apenas **inferida** do wheel. A confirmação por escrito da NAVER, incluindo a situação dos dados da OMS por trás da calibração, continua pendente e bloqueia a declaração de uso comercial em produção.

## Obrigações práticas

1. **Assets gerados (GLB)**: a geometria deriva de dados CC0 (sem obrigação) e de `cached/anny.pth` (Apache-2.0 inferido). Por prudência, os créditos do jogo devem atribuir o Anny (NAVER Corp., Apache-2.0) e o MakeHuman/MPFB2 (CC0), e o projeto deve guardar uma cópia da licença Apache-2.0. O campo `asset.copyright` do GLB já carrega essa atribuição.
2. **Redistribuir o código ou os dados do Anny** (por exemplo, empacotar o ambiente): manter LICENSE e avisos (Apache-2.0 §4). O Anny 0.6.2 não traz arquivo NOTICE.
3. **Blender/MPFB2 (código GPL)**: uso apenas como ferramenta externa de inspeção. Não incorporar código GPL ao produto fechado.
4. Ao atualizar o Anny, regenerar o manifesto e revisar o README/LICENSE da nova versão. O adaptador recusa versões não validadas.
