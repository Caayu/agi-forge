# Validação — Character Lab v0.1A

Execuções reais em 29/11/2026. Máquina: Windows 11 Pro 10.0.26300, CPU AMD64 Family 25 Model 33 (Zen 3, 16 threads lógicas), sem GPU em uso. Ambiente: Python 3.12.9, anny 0.6.2, torch 2.15.0+cpu, numpy 2.5.5, warp-lang 1.19.0, pygltflib 1.16.5, trimesh 5.2.2.

## Resultado

**Critério de conclusão atendido.** `cl-adult-neutral-0001` é um humano adulto gerado pelo Anny (sem proxy), exportado em GLB, validado e inspecionado visualmente no preview por software e no Blender 5.3.0. Spec, registro, proveniência e instruções de reprodução estão versionados.

| Item | Valor medido |
|---|---|
| Spec | [`specs/characters/cl-adult-neutral-0001.json`](../specs/characters/cl-adult-neutral-0001.json): 30 anos, `sex_morph` 0 (morph masculino), demais controles 0,5, pose `rest` |
| Parâmetros efetivos do Anny | `gender` 0, `age` 0,785652… (convertido de 30 anos), `muscle`/`weight`/`height`/`proportions` 0,5; rig `anny`, topologia `anny`, `local_changes` none, `facial_actions` none, float64 |
| Malha | 13 718 vértices, 27 420 triângulos, 4 componentes fechados (corpo, 2 olhos, língua); rig com 104 ossos (não exportado) |
| Dimensões (glTF, m) | altura 1,8975; X ±0,6165 (A-pose); Z −0,1087…0,3982 |
| Volume fechado | 0,08345 m³ (igual ao `anny.Anthropometry`) |
| GLB | 659 968 bytes, sha256 `1db994b7…ade25e605` |
| Geometria | `geometry_sha256` `9e4b4e95…5180b1fe` |
| QC próprio | 13/13 checks de geometria e 9/9 de GLB aprovados (no [registro](../artifacts/v0.1A/cl-adult-neutral-0001/cl-adult-neutral-0001.record.json)) |
| Khronos glTF-Validator 2.0.0-dev.3.10 | 0 erros, 0 warnings, 0 infos, 0 hints ([relatório](../artifacts/v0.1A/cl-adult-neutral-0001/cl-adult-neutral-0001.khronos-validator.json)) |
| Leitor independente (trimesh) | 13 718 vértices e 27 420 faces relidos |

### Checks cobertos
Malha não vazia; valores finitos; índices dentro do intervalo; nenhum triângulo com índice repetido ou área zero; nenhum vértice órfão; winding externo (volume assinado > 0); altura adulta em metros [1,40; 2,20]; pés em Y = 0; Y é o maior eixo; plano sagital em X = 0; centróide volumétrico em 0,5726 × altura (cabeça para cima); razão de alcance dedos/calcanhar de 3,39 (frente em +Z). No GLB: cabeçalho e chunks, modo TRIANGLES, min/max do accessor, normais unitárias e round-trip bit a bit contra a malha gerada.

## Reprodutibilidade

| Comparação | Geometria | Bytes GLB | Registro canônico |
|---|---|---|---|
| Duas execuções da CLI em processos separados (cache aquecido) | idêntica | idênticos | idêntico |
| Construção a frio (cache vazio, `tools/build_provenance_manifest.py`) × cache aquecido | idêntica | idênticos | — |
| Teste `test_reproducible_and_matches_golden` (2 gerações no processo + golden) | idêntica | idênticos | idêntico |
| `torch.set_num_threads(1)` × 8 (sondagem) | diferença máxima 0,0 | — | — |

A garantia vale para o ambiente declarado. A equivalência bit a bit entre plataformas e versões de torch/numpy não foi testada.

## Tempos reais (não são benchmarks; uma ou duas execuções cada)

| Etapa | Tempo |
|---|---|
| `uv sync` inicial (com downloads) | 29 s |
| Primeira construção do modelo Anny (cache vazio) | 76,5 s (sondagem); 62,7 s e 66,6 s na geração a frio completa |
| CLI `generate --preview` com cache aquecido (parede) | ≈12 s |
| ├ import anny/torch/warp + checagens | 6,8 – 11,3 s |
| ├ carga do modelo do cache | 0,007 – 0,012 s |
| ├ forward (fenótipos → vértices de repouso) | 0,023 – 0,063 s |
| ├ export GLB | 0,010 – 0,017 s |
| ├ QC do GLB (inclui trimesh) | 0,86 – 1,42 s |
| └ preview PNG | 1,6 – 2,5 s |
| Forward com skinning LBS do Warp na primeira chamada (compila o kernel) | 2,1 s |
| `pytest` (40 testes) | 9,2 s |

O custo dominante é a importação das bibliotecas. A geração da malha é desprezível.

## Inspeção visual

![preview](../artifacts/v0.1A/cl-adult-neutral-0001/cl-adult-neutral-0001.preview.png)

Render por software (`agi_forge.character_lab.preview`), lido do **GLB exportado**: vistas ortográficas frontal, três-quartos, lateral esquerda e posterior, mais um zoom do rosto. É uma captura real do arquivo, não uma ilustração. O sombreamento é flat por face, então o facetado é do preview; o GLB carrega normais suaves. Inspeção feita: proporções humanas plausíveis, A-pose simétrica, pés no chão, frente em +Z, orelhas, mãos e pés sem artefatos visíveis. As faixas na altura da cabeça vistas no primeiro preview em baixa resolução foram checadas com zoom e são as orelhas.

### Blender 5.3.0 (importador glTF oficial, headless)

![blender](../artifacts/v0.1A/cl-adult-neutral-0001/blender/blender_contact_sheet.png)

`tools/blender/run_inspection.py` executa `blender -b --factory-startup` com `tools/blender/inspect_glb.py`, que importa o GLB pelo importador glTF embutido no Blender e renderiza vistas ortográficas no Workbench. Resultado em [`blender_inspection.json`](../artifacts/v0.1A/cl-adult-neutral-0001/blender/blender_inspection.json):

| Verificação no Blender | Valor |
|---|---|
| Objetos / material | 1 malha, material `neutral_preview` |
| Vértices / triângulos | 13 718 / 27 420 (iguais à exportação) |
| Altura (Z) | 1,89752 m; pés em Z = 0 |
| Orientação | frente em −Y (convenção do Blender após a conversão do importador); alcance dos dedos 0,2315 m contra 0,0682 m do calcanhar |
| Tempos | import 0,45–1,97 s; render 0,06 s por vista (3 s na primeira, que inicializa o Workbench); execução completa 3–10 s |

Inspeção visual: superfície contínua com normais suaves, sem buracos, faces invertidas ou artefatos de sombreamento. Há um vinco na dobra interna dos cotovelos. Verifiquei que ele não é uma costura: não há vértices coincidentes (13 718 posições únicas) nem arestas de borda. É geometria da malha base do MakeHuman em A-pose. O material aparece cinza porque o Workbench usa a cor de viewport, não o `baseColorFactor`.

## Divergências entre a pesquisa e a versão instalada

| Afirmação da pesquisa | Verificado no anny 0.6.2 | Consequência |
|---|---|---|
| "Mais de 13 000 vértices" na topologia Anny; hm08 com 13 380 de corpo e 19 158 no total | Topologia `anny`: **13 718** vértices / **27 420** triângulos, incluindo olhos e língua, sem vértices órfãos | Contagens vêm do modelo instalado, não da pesquisa |
| "564 blendshapes interpretáveis" | Configuração completa (`phenotypes/local_changes/facial_actions="all"`, `original`): **1 188** blendshapes empilhados; controles: 11 fenótipos, 256 local changes, 52 ações faciais. A configuração default compacta usa 136 | O número da pesquisa não corresponde à versão instalada |
| Rig anny com 104 ossos | **104** ✔ | — |
| Rig SOMA de 77 juntas, Kimodo | Não verificado (rig `soma` não usado; Kimodo fora do escopo) | — |
| Fenótipos em [0, 1] (idade linear implícita) | `age` é **não linear**: anchors newborn −1/3, baby 0, child 1/3, young 2/3, old 1. A calibração do próprio Anny mapeia 0,77 → 18 anos e 0,83 → 64 anos; o **default 0,5 ≈ 13 anos** | A spec usa `age_years`; o adaptador converte com a calibração do Anny e registra anchors e hash |
| `master_seed: 948271630441928371` como número JSON (§9) | Em JavaScript, `JSON.parse` devolve **948271630441928300** (verificado com Node 24) | Seeds são strings decimais (schema e testes) |
| Calibração com dados da OMS | Existem `shape_calibration/boys.pth` e `girls.pth` com mapeamento de idade; a origem dos dados não foi verificada | Tratado como calibração do Anny, não como antropometria validada |
| Orientação "compatível com Blender" | Nativo Z-up, frente −Y, metros (convenção Blender) | Convertido para glTF: (x, y, z) → (x, z, −y), det +1 |

Hipóteses de desempenho, orçamentos de memória e cronogramas da pesquisa **não** foram medidos e não são tratados como resultados.

## Limitações conhecidas

- GLB estático: sem UVs (o Anny tem 21 334 UVs com seams, não exportados), sem skin/joints, sem morph targets, um material PBR neutro só para preview. Olhos sem material próprio.
- Pose `rest` = A-pose do MakeHuman (saída `rest_vertices`, sem skinning). `forward()` com pose identidade devolve a mesma forma re-enraizada na pélvis, por isso a v0.1A usa os vértices de repouso.
- Topologia `anny` aplica as "nudity edits" do próprio Anny. O corpo é nu, sem roupa nem cabelo.
- `muscle`, `weight`, `height` e `proportions` são valores normalizados do backend, sem calibração A2B. Altura 0,5 deu 1,90 m para este adulto, o que **não** representa média populacional.
- A seed é registrada e validada, mas não é consumida: a v0.1A não tem amostragem.
- O rastreamento de arquivos lidos não vê leituras feitas por código nativo.
- O Warp (dependência obrigatória do Anny) grava cache de kernels em `%LOCALAPPDATA%\NVIDIA\warp\Cache` fora do repositório.
