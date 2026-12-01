# NPC-01 — Ulfar, ferreiro nórdico (47 anos)

Branch `feat/forge-npc-01`, a partir da main `bf18a0d`. Não integrado à main. **Visual aprovado pelo responsável em 01/12/2026** (aprovação do visual desta entrega; as limitações do §8 continuam abertas e a licença comercial continua pendente). Proposta original: [PROPOSAL_NPC-01](PROPOSAL_NPC-01.md).

Desde o NPC-01C o Ulfar é gerado pelo pipeline de personagens (`agi-forge character build specs/npc/npc-01/npc-01.build.json`), com o mesmo conteúdo do aprovado (geometria, UVs, texturas, materiais, esqueleto, animações), exceto 1 ulp de float32 em pesos de 118 vértices da camisa e da calça (achado NPC01C-F04, aguardando avaliação): ver [NPC-01C_CHARACTER_PIPELINE](NPC-01C_CHARACTER_PIPELINE.md). Os comandos do §1 continuam válidos via wrappers.

Estado desta entrega: personagem **vestido, texturizado, rigado e animado**, exportado em três GLBs e executado no **executável real da AGI Engine** (cópia isolada do checkpoint M5 `a7efffb`, sem alteração de código da engine). As avaliações técnicas abaixo são do implementador; a aprovação visual é do responsável.

## 1. Como reproduzir

Requisitos: `uv sync --extra preview`, Blender 5.3 em `C:\Program Files\Blender Foundation\Blender 5.3`, a UAL Standard (CC0) em `agi-art-sources/ual/AnimationLibrary_Godot_Standard.glb` (sha256 `1b7bf678…01eee5c`).

```powershell
uv run python tools/npc01/build_ulfar.py --stages body,skin,hair,garments,garment_textures,assemble,weights
$BL = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
$UAL = 'C:\Users\kaio-\workspace\agi-art-sources\ual\AnimationLibrary_Godot_Standard.glb'
& $BL -b --factory-startup --python tools/npc01/blender_ulfar.py -- out/npc01/ulfar export out/npc01/ulfar/glb/npc-01-ulfar-engine.raw.glb $UAL out/npc01/ulfar/poses engine
& $BL -b --factory-startup --python tools/npc01/blender_ulfar.py -- out/npc01/ulfar export out/npc01/ulfar/glb/npc-01-ulfar-pbr.raw.glb $UAL - pbr
& $BL -b --factory-startup --python tools/npc01/blender_ulfar.py -- out/npc01/ulfar export out/npc01/ulfar/glb/npc-01-ulfar-static.glb $UAL - static
uv run python tools/npc01/finalize_glb.py out/npc01/ulfar/glb/npc-01-ulfar-engine.raw.glb out/npc01/ulfar/glb/npc-01-ulfar-engine.glb out/npc01/ulfar/build.json
uv run python tools/npc01/qc_poses.py out/npc01/ulfar/glb/npc-01-ulfar-engine.glb --frames 10
& $BL -b --factory-startup --python tools/npc01/blender_ulfar.py -- out/npc01/ulfar render out/npc01/ulfar/renders/final final 40
```

Tempos registrados (Ryzen 7 5800X, CPU, `build.json`): corpo 14 s, pele 4096 px 448 s, cabelo 22 s, roupas 14 s, texturas das roupas 254 s, pesos ~90 s; exportação Blender ~1–2 min por variante; render Cycles 40 amostras ~90 s por vista.

Demonstração na engine (cópia isolada `C:\Users\kaio-\workspace\agi-engine-npc01-check`, commit `a7efffb`, preset `dev`):

```powershell
cd C:\Users\kaio-\workspace\agi-engine-npc01-check
.\build\dev\sandbox\agi_village.exe --third-person --character C:\Users\kaio-\workspace\agi-forge\.claude\worktrees\forge-npc-01\out\npc01\ulfar\glb\npc-01-ulfar-engine.glb
```

## 2. Checkpoint técnico

- **Skip anterior**: era `test_uv_export.py::...khronos` — a worktree não tinha `tools/gltf-validator/node_modules`. `jsonschema` está instalado e os testes da spec 0.4.0 rodam (não pulavam). Com o validador instalado na worktree, a suíte não tem skip.
- **Rig `game_engine` (53 ossos)** — `tests/test_npc01_rig.py` (15 testes): hierarquia e raiz única; posições anatômicas (ordem vertical, espelho L/R ≤ 3 mm, juntas envoltas pela pele); ossos ≥ 1 cm e quadros ortonormais; rolls espelhados; inverse binds × mundo = I (1e-9) e TRS locais recompõem o mundo; pesos finitos, normalizados, top-4 (massa descartada ≤ 0,2); reconstrução da bind pose (≤ 1e-6 m em float32); **sete poses articuladas** definidas por eixos do mundo (cotovelos 90°, quadris 60° + joelhos 90°, braços para cima e para baixo, passada, torção de coluna/pescoço/cabeça, punho fechado): estiramento de arestas, partes rígidas rígidas, volume do cotovelo ≥ 55 %.
- **Orientação/rolls conferidos no Blender 5.3**: armadura construída das mesmas cabeças/caudas/rolls, erro máximo 4,8e-6 (rotação) e 1,8e-7 m. A convenção é a do exportador glTF do Blender (C·M·Cᵀ): no glTF o osso corre ao longo do −Z local. O teste antigo que esperava +Y estava errado, não o código; a convenção está documentada em `rig.py`.
- **Achados corrigidos**: os pesos MPFB2 davam a 11 vértices um traço (≤ 0,0051) de ossos da perna oposta — removidos fora de uma faixa de 3 cm da linha média e renormalizados. **Limite registrado**: a 60° de flexão de quadril as arestas de 3,5 mm do períneo esticam 6,2× (LBS; sob a calça).
- Uma bind pose correta não foi tomada como prova: a deformação foi medida em poses e nos clipes (§6).

## 3. Revisão anatômica focal (ancestry)

A spec 0.4.0 (`body.ancestry`) continua experimental e isolada; nada foi ampliado na taxonomia e os pesos internos do Anny não são tratados como medidas antropológicas. Sonda contra a ancestralidade padrão (mesmos controles):

| caucasian | pálpebra/globo (mm) | pares pálp./globo novos | dobras novas | onde |
|--:|--:|--:|--:|:--|
| 0,92 (antes) | +1,22 | 316 | 9 | orelhas, asas do nariz, **dorso do nariz** |
| 0,80 | +1,04 | 294 | 6 | orelhas, asas do nariz |
| **0,75 (escolhido)** | **+0,73** | 264 | 6 | orelhas, asas do nariz |
| 0,60 | +0,37 | 190 | 6 | orelhas, asas do nariz |

Escolha: 0,75 remove a dobra do dorso do nariz (a única no centro do rosto) e reduz a penetração, preservando o rosto mais largo. As 6 dobras restantes (orelhas, asas nasais) ficam registradas, não escondidas.

**Olhos (CL-B05)**: o helper de globo do Anny (raio 16,4 mm, 72 vértices) penetra **3,17 mm** nas pálpebras por construção. Foi **substituído** por um globo autoral (raio 12,99 mm, centro do helper) cujo raio é a menor distância pele/órbita menos 0,25 mm: nenhum vértice da órbita dentro do olho (testado). O CL-B05 continua aberto para o corpo base.

Integridade da morfologia (B2) no corpo final: 0 pares novos pele/outros, pálpebra +0,07 mm, 0 dobras, 0 agulhas (`build.json` → `body.morphology_integrity`). Morfologia observada, não defeito: queixo retraído no perfil.

## 4. Aparência (bake UV de campos procedurais em 3D)

Todos os campos são funções do ponto 3D de repouso de cada texel (`appearance/bake.py`), logo contínuos através das costuras de UV; aleatoriedade só por `seeds.stream_rng(seed, "appearance.*")`. Seed `1846210377` (`specs/npc/npc-01/npc-01.appearance.json`).

- **Pele** (`skin.py`, 4096², 0,21 mm/texel no rosto): tom coberto × curtido (rosto, pescoço, antebraços e mãos de quem trabalha com as mangas enroladas), rubor (bochechas, nariz, orelhas, nós dos dedos), capilares, lentigos agrupados, pintas (uma na bochecha esquerda), olheira, pálpebras, lábios, veias de antebraço e mão, folículos da barba e do couro cabeludo; relevo: poros (maiores no nariz/bochechas), micro-relevo celular, rugas autorais posicionadas nos marcos medidos (testa interrompida, glabela, pés de galinha, sulcos sob os olhos, nasolabiais, pescoço, vincos dos dedos), **cicatriz antiga atravessando a sobrancelha esquerda** (a sobrancelha tem falha ali) e **queimaduras de forja** nos antebraços. Mapas: albedo PBR, albedo da engine (com cavidade), normal, rugosidade.
- **Olhos** (`eyes.py`): íris cinza-azulada de aço com colarete avelã, anel limbal, esclera levemente amarelada com vasos nos cantos; esfera polar UV.
- **Cabelo e barba** (`hair.py`, `groom_ulfar.py`): cards com recorte alfa e atlas de fios desenhados proceduralmente (tom individual, fios grisalhos, raiz escura, pontas afinadas). Cabelo penteado para trás e preso na nuca (1 452 cards + 90 no rabo + amarra de couro), têmporas mais grisalhas; barba cheia aparada (1 963 cards com bigode), grisalha no queixo; sobrancelhas 340, cílios 30. Camadas densas ficam no interior; só fios finos e esparsos chegam às bordas (sem "capacete" nem linha dura); normais dos cards = normal da pele (volume, não planos).
- **Roupas** (`garments.py`, `outfit_ulfar.py`, `cloth.py`): camisa/túnica de linho com mangas enroladas abaixo do cotovelo e saia evasê até o meio da coxa, calça de lã sarjada enfiada nas botas, avental de couro até o joelho com alça de pescoço, cinto com fivela de ferro forjado e ponta pendente, botas de couro com faixas de tira. Três construções (shell sobre o corpo, tubo por envoltória convexa com caimento e pregas, lâmina frontal rígida) e bordas com espessura nas aberturas. Materiais com trama/slubs e costuras (ombro, laterais, mangas, entreperna), suor na gola e axilas, fuligem, queimaduras de faísca, desgaste no joelho, poeira nas botas e barra, grão, vincos, arranhões e pesponto no avental.

## 5. Rig, retarget e GLBs

- Esqueleto `game_engine` do MPFB2 nas juntas de repouso do próprio Anny (`AnnyBackend.game_engine_rig`), pesos do corpo do MPFB2; peças: shells herdam os pesos do corpo, saia/avental = ponto mais próximo (pelve, coluna, coxas, panturrilhas) suavizado ao longo da peça e ancorado na pelve na cintura (cobrem as duas pernas por construção, logo a mistura das coxas é mantida), cinto por ponto mais próximo (pelve/coluna), barba abaixo da mandíbula mistura `neck_01`, rabo de cavalo `head → neck_01 → spine_03`, olhos/cabelo/sobrancelhas/cílios na cabeça. Influência cruzada removida fora da faixa de 3 cm (exceto saia/avental).
- Retarget offline da UAL (Rigify `DEF-*` → `game_engine`), mesmo método do M5 (rotação no mundo entre referências alinhadas por direção dos ossos; só a pelve translada, × razão das alturas do quadril 1,057; ajuste vertical do dedo apoiado por clipe, exceto `Roll`), 30 quadros/s LINEAR: `Idle_Loop`, `Walk_Loop`, `Jog_Fwd_Loop`, `Sprint_Loop`, `Roll`, `Sword_Attack`, `Spell_Simple_Shoot`.

| GLB | Uso | Tamanho | Vértices / triângulos | Materiais / imagens | Khronos |
|:--|:--|--:|--:|--:|:--|
| `npc-01-ulfar-engine.glb` | AGI Engine hoje: só cor base (albedo da engine com cavidade), cabelo `MASK` 0,45 com alfa preparado para o teste fixo de 0,5 | 25,6 MB | 141 324 / 180 744 | 17 / 13 | 0 erros, 25 avisos |
| `npc-01-ulfar-pbr.glb` | pipeline futuro: albedo PBR, normal, rugosidade (2048 px) | 41,3 MB | idem | 17 / 31 | 0 erros, 34 avisos |
| `npc-01-ulfar-static.glb` | estático, sem pele | 37,6 MB | idem | 17 | 0 erros, 9 avisos |

Avisos: malha com pele sob o nó da armadura (padrão do exportador do Blender, igual ao villager do M5), `TEXCOORD_0` sem textura em materiais de cor sólida, tangentes geradas em tempo de execução (estático). Checagens próprias (`finalize_glb.py`): 1 pele, toda malha com pele, ≤ 4 influências, soma dos pesos − 1 ≤ 1,4e-7, índices válidos, inverse binds finitos e inversíveis, sem morph, samplers LINEAR com tempos crescentes, **bind pose reconstruída a 4,0e-7 m**. `asset.extras.agi_forge` registra hashes das specs, seed, hash da geometria e o status de licença. **Correção (NPC-01C, achado NPC01C-F01): os GLBs aprovados não contêm esses `asset.extras` — o `pygltflib` os descarta ao salvar; ver [NPC-01C](NPC-01C_CHARACTER_PIPELINE.md).**

## 6. Deformação nos clipes (roupas e cabelo × corpo)

`tools/npc01/qc_poses.py`: skinning LBS do próprio GLB, 10 quadros por clipe; fração de vértices a mais de 3 mm dentro do corpo / profundidade máxima (mm, limitada a 50 pela vizinhança de busca).

| clipe | camisa | saia | calça | avental | botas | cinto | barba |
|:--|--:|--:|--:|--:|--:|--:|--:|
| repouso | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % |
| Idle | 0,7 % / 13 | 2,4 % / 30 | 0,5 % / 8 | 0 % / 1 | 0 % / 3 | 0 % | 7,9 % / 15 |
| Walk | 1,0 % / 20 | 5,3 % / 49 | 0,9 % / 9 | 6,1 % / 46 | 0 % / 4 | 0 % | 5,5 % / 12 |
| Jog | 0,9 % / 20 | 11,9 % | 1,5 % / 11 | 11,3 % | 0 % / 5 | 11,3 % | 0,1 % / 5 |
| Sprint | 1,2 % / 19 | 12,0 % | 1,7 % / 19 | 13,4 % | 0 % / 6 | 14,9 % | 0 % |
| Roll | 1,3 % / 21 | 14,4 % | 1,8 % / 20 | 20,7 % | 0,1 % / 5 | 23,1 % | 22,0 % |
| Sword_Attack | 0,6 % / 19 | 7,4 % | 0,4 % / 11 | 12,2 % | 0 % / 5 | 10,6 % | 18,8 % |

Leitura: camisa, calça e botas acompanham o corpo (≤ 2 %, shells com os pesos do próprio corpo). Saia, avental e cinto são atravessados pelas coxas quando o joelho sobe muito (trote e corrida estilizados da UAL, rolamento, ataque): sem simulação de pano, é a limitação principal do traje animado. A barba entra no pescoço/peito quando a cabeça desce muito (rolamento, ataque). Rabo de cavalo: 0 % nos clipes de locomoção.

## 7. AGI Engine (executável real, cópia isolada)

Cópia: `git clone` local de `ag-engine` em `C:\Users\kaio-\workspace\agi-engine-npc01-check`, checkout `a7efffb` (M5), remote removido, build `dev` (MSVC 19.44, Ninja). Nenhum arquivo da engine alterado; a main, o Motion M6 e o Living Village não foram tocados.

- `agi_motion_character_tests --character …\npc-01-ulfar-engine.glb`: **all passed** (o relatório imprime `npc-01-ulfar-engine.glb: 53 joints, 141324 vertices` — exercita o GLB do NPC-01, não o villager). Andaduras medidas no Ulfar: caminhada 1,11 m/s (passada 1,47 m), trote 6,14 m/s, sprint 9,26 m/s; frente concordante (0,99–1,00); pior deslize mediano/velocidade 0,046; passo máximo de junta 0,30 m/quadro (sprint sozinho 0,24); 0 alocações em 200 updates.
- `agi_village --character …` com o roteiro `locomocao.txt` do M5, 480 quadros, 1280×720: `VILLAGE SMOKE OK`; carga **514–848 ms** (quatro execuções); **CPU 145 MB, GPU 140 MB compartilhados + 6,7 MB por personagem** (o villager: 24 MB / 23 MB + 1,4 MB). O jogador e a vitrine (quatro habitantes) usam o Ulfar.
- `agi_motion_skinning_bench --character … --frames 300 --counts 1,8,32` (uma execução, CPU ociosa; indicativo, não baseline), caminho **GPU**, mediana µs por quadro:

  | personagens | skinning GPU | passe de sombra | passe de cor | `renderScene` CPU | animação CPU |
  |--:|--:|--:|--:|--:|--:|
  | 1 Ulfar / villager | 18,8 / 6,3 | 53,9 / 25,6 | 63,7 / 20,7 | 19,6 / 12,3 | 27 / 28 |
  | 8 | 144 / 27,5 | 231 / 111 | 295 / 133 | 134 / 54 | 239 / 181 |
  | 32 | 523 / 104 | 875 / 414 | 961 / 439 | 559 / 331 | 1 112 / 1 263 |

  0 alocações por quadro no caminho GPU. **Caminho CPU (`--cpu-skinning`)**: 6,8 MB de upload por Ulfar por quadro; com 32 personagens a `FrameUploadArena` de 64 MB **estoura** (erros no log, quadros incompletos). Saídas brutas: `engine/bench_ulfar.txt`, `engine/bench_villager.txt`.
- Evidências: `out/npc01/ulfar/engine/` (quadros 60/110/230/345/400/440, recorte do quadro 345, folha, `ulfar_agi_village_locomocao_1280x720.mp4`, logs).
- O que a engine mostra hoje: só cor base, recorte alfa fixo em 0,5, sem normal map nem rugosidade. As renderizações do Blender **não** representam o jogo; `renders/engine_approx/` é uma aproximação (cor base + sol + ambiente) e as capturas reais estão em `engine/`.

## 8. Limitações e pendências

1. **Custo**: 141 k vértices (cabelo e barba ≈ 80 k) e 25 submalhas — ~4,6× o villager. Aceitável para um herói; inviável para população sem LOD de cards. No bench (§7) o custo de GPU é 3–5× o do villager e o caminho de skinning na CPU estoura a arena de upload com 32 Ulfars.
2. **Roupa animada sem simulação**: saia/avental/cinto atravessados pelas coxas em trote, corrida, rolamento e ataque (§6); pé roçando a ponta da bota em passadas fortes. Caminhos: pesos por cluster + correção de pose, ou bake de simulação; remover a pele oculta dentro das botas.
3. **Cabelo na engine**: recorte alfa binário deixa o cabelo "listrado" de perto; sem ordenação nem alpha-to-coverage. Atlas da engine já compensa o limiar 0,5.
4. **Rosto**: sem rig facial (piscar, fala, expressões — v0.6, CL-B06); boca fechada sem dentes (o Anny não tem dentes); íris sem paralaxe/córnea na engine.
5. **Anatomia**: 6 dobras da ancestralidade (orelhas, asas nasais) e o CL-B05 do corpo base continuam registrados; queixo retraído.
6. **Retarget**: só direção dos ossos (torção da UAL), trote/sprint estilizados com passadas longas (como no M5).
7. **Visual (revisão do implementador)**: pele ainda lisa e rosada demais sob luz de estúdio (poros só aparecem em close); iluminação "overcast" superexposta; borda superior da barba com degraus no perfil; bigode ralo; pequenas pontas na biqueira das botas nas vistas de corpo inteiro; a veia do antebraço lê como um sulco contínuo.
8. **Licença**: o corpo deriva dos tensores NAVER (Apache-2.0 **inferido**, confirmação pendente): **o NPC-01 não está apto para distribuição comercial.** UAL e MPFB2 são CC0; a aparência é procedural própria. Ver [LICENSING](LICENSING.md).

## 9. Artefatos

SHA-256 dos GLBs desta entrega: engine `bd051d4c…db584bd`, PBR `b6f86566…b636090bdd`, estático `37663b72…3e420e` (variam com o serializador do Blender; a identidade do corpo é o `geometry_sha256` `d099184c…a906b23` em `build.json`).

Raiz: `C:\Users\kaio-\workspace\agi-forge\.claude\worktrees\forge-npc-01\out\npc01\ulfar\` (ignorado pelo git; reproduzível pelos comandos do §1).

- `glb\npc-01-ulfar-engine.glb`, `glb\npc-01-ulfar-pbr.glb`, `glb\npc-01-ulfar-static.glb` (+ `*.check.json`, `*.khronos.txt`, `qc_poses.json`, `*.retarget.json`)
- `renders\final\` (rosto em 8 vistas e 4 iluminações, corpo inteiro em 6 vistas, 8 detalhes), `renders\engine_approx\`, `poses\` (quadros de cada clipe retargetado)
- `engine\` (capturas e gravação da AGI Engine)
- `textures\` (4096) e `textures\2k\` (exportação), `parts\`, `bundle.json`, `build.json` (registro: hashes, seeds, tempos, relatórios)
