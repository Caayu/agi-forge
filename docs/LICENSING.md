# Licenças e proveniência — v0.1A

Revisão técnica preliminar feita em 29/11/2026 a partir dos arquivos instalados. **Não é parecer jurídico.** Separa licença de **código**, de **dados/modelos** e de **saídas geradas**.

## Componentes que entram na geometria exportada

| Componente | Versão | Origem | Licença | Evidência |
|---|---|---|---|---|
| Anny (código) | 0.6.2 | PyPI `anny-0.6.2-py3-none-any.whl`, sha256 `bad70bdc…27b8d2` | Apache-2.0 (NAVER Corp.) | `anny-0.6.2.dist-info/licenses/LICENSE`, README |
| `anny/data/mpfb2/**` (base.obj, 1 077 targets, rig/pesos `default`) | do wheel 0.6.2 | MakeHuman / MPFB2, adaptado pela NAVER | CC0-1.0 | `data/mpfb2/LICENSE.md`, README |
| `anny/data/faceunits01/**` (52 targets lidos, ações faciais desativadas) | do wheel 0.6.2 | Face Units asset pack (Mika Suominen) | CC0-1.0 | README do Anny (a pasta não tem arquivo de licença próprio) |
| `anny/data/cached/anny.pth`, `anny/data/shape_calibration/boys.pth` | do wheel 0.6.2 | NAVER (dados derivados/calibração) | Apache-2.0 *(inferido)* | O README não lista estas pastas; distribuídas no wheel Apache-2.0. **Confirmar com a NAVER antes de uso comercial em produção.** |

A lista exata de arquivos lidos numa construção a frio (1 134 de 1 559), com sha256 por arquivo, está em [`provenance/anny-0.6.2.manifest.json`](../provenance/anny-0.6.2.manifest.json), gerado por `tools/build_provenance_manifest.py` (audit hook do Python; leituras feitas por código nativo não aparecem). `data/soma/**` (Apache-2.0, SOMA-X) **não** é lido na configuração usada.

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

## Obrigações práticas

1. **Assets gerados (GLB)**: a geometria deriva de dados CC0 (sem obrigação) e de `cached/anny.pth` (Apache-2.0 inferido). Por prudência, os créditos do jogo devem atribuir o Anny (NAVER Corp., Apache-2.0) e o MakeHuman/MPFB2 (CC0), e o projeto deve guardar uma cópia da licença Apache-2.0. O campo `asset.copyright` do GLB já carrega essa atribuição.
2. **Redistribuir o código ou os dados do Anny** (por exemplo, empacotar o ambiente): manter LICENSE e avisos (Apache-2.0 §4). O Anny 0.6.2 não traz arquivo NOTICE.
3. **Blender/MPFB2 (código GPL)**: uso apenas como ferramenta externa de inspeção. Não incorporar código GPL ao produto fechado.
4. Ao atualizar o Anny, regenerar o manifesto e revisar o README/LICENSE da nova versão. O adaptador recusa versões não validadas.
