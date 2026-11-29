# Validação — Character Lab v0.1B (Human Parametrization)

Execuções reais em 29/11/2026 na mesma máquina e no mesmo ambiente da v0.1A: Windows 11 Pro 10.0.26300, CPU AMD64 Zen 3 (16 threads lógicas), sem GPU; Python 3.12.9, anny 0.6.2, torch 2.15.0+cpu, numpy 2.5.5, warp-lang 1.19.0, pygltflib 1.16.5, trimesh 5.2.2, Blender 5.3.0, Khronos glTF-Validator 2.0.0-dev.3.10. Todo número abaixo vem de um registro (`*.record.json`, `batch.record.json`, `artifacts/v0.1B/analysis/*.json`) ou de uma saída de comando desta milestone. Estimativas estão marcadas.

**Aprovação artística humana: não declarada.** As folhas de contato abaixo aguardam a revisão do responsável.

## Resumo

| Item | Resultado |
|---|---|
| Personagens | 6 adultos reais do Anny (22–79 anos, morph masculino e feminino, músculo 0,2–0,9, peso 0,25–0,95, estatura do modelo 1,524–1,844 m), specs 0.2.0 |
| Arquivos | `artifacts/v0.1B/characters/<id>/`: GLB com UV, GLB quadriculado de diagnóstico, registro, relatórios Khronos, preview, inspeção Blender (neutra e UV) |
| Khronos | 12 GLBs: 0 erros, 0 warnings. Os 6 GLBs neutros têm 1 info (`UNUSED_OBJECT` em `TEXCOORD_0`: o material neutro ainda não usa textura) |
| QC próprio | 13 checks de geometria, 9 de GLB, 9 de UV e 9 do GLB quadriculado aprovados nos 6 |
| Reprodutibilidade | Lote completo regenerado em teste: `geometry_sha256`, bytes dos dois GLBs e registro canônico idênticos aos versionados |
| v0.1A preservada | Spec 0.1.0 com o mesmo hash (`e85d2cb8…`); `geometry_sha256` `9e4b4e95…` e GLB `1db994b7…` inalterados |
| Testes | 97 aprovados + 1 `xfail` estrito (correção futura do CL-B03) (`uv run pytest`) |

![coleção](../artifacts/v0.1B/collection_contact_sheet.png)

## 1. Parametrização

### Controles

Varredura real com 75 gerações num único processo (37,6 s): [`tools/probes/parameter_sweep.py`](../tools/probes/parameter_sweep.py) → [`parameter_sweep.json`](../artifacts/v0.1B/analysis/parameter_sweep.json). Um controle varia de 0 a 1; os demais ficam em 0,5 e a idade em 30 anos. Os valores são medidas da **geometria do modelo** em A-pose (B2A, seção 3), não calibração antropométrica.

![varredura](../artifacts/v0.1B/analysis/parameter_sweep.png)

| Controle (0 → 1) | Morph masculino | Morph feminino | Leitura |
|---|---|---|---|
| `height` | estatura 1,353 → 2,442 m; volume 40,2 → 149,0 L | 1,219 → 2,309 m; 27,9 → 114,5 L | Único controle de estatura, ≈1,09 m por unidade, linear. Em 0 e 1 sai da faixa adulta do QC (1,40–2,20 m). **0,5 dá 1,898 m (masc.) e 1,764 m (fem.)**: não é uma média populacional |
| `weight` | volume 76,0 → 90,1 L; cintura (fita) 0,809 → 0,954 m | 54,2 → 69,5 L; 0,701 → 0,829 m | Estatura constante. Faixa de massa corporal visual moderada |
| `muscle` | volume 90,7 → 79,1 L; cintura 0,996 → 0,869 → 0,883 m | 68,3 → 61,1 L; 0,834 → 0,709 m | Volume **cai** com `muscle`: no MakeHuman é tônus/definição, não massa. A cintura masculina não é monotônica |
| `proportions` | ombros (juntas) 0,413 → 0,321 m; cintura 0,843 → 0,895 m | 0,332 → 0,309 m; estatura 1,772 → 1,756 m | Redistribui ombro/cintura; não é um controle de "proporção" antropométrica definido |
| `age_years` 18 → 90 | estatura 1,899 → 1,885 m; deslocamento máx. de vértice 3,1 cm | 1,765 → 1,759 m; 3,6 cm | Efeito adulto pequeno: 18–90 anos cobre só 0,770–0,926 do eixo `age` do Anny (o âncora "old" = 1,0 corresponde a 110 anos) |
| `sex_morph` | estatura 1,898 → 1,764 m (ao mesmo `height` 0,5) | — | Contínuo; `height` é relativo ao morph |

### Limiar `sex_morph = 0,5` na conversão de idade

A v0.1A escolhia `boys.pth` se `sex_morph < 0,5` e `girls.pth` caso contrário. Verificação:

- Os tensores `morphological_age_mapping` dos dois arquivos são **idênticos** (`torch.equal` em `anny_age_anchors` [0, 0,05, 0,215, 0,415, 0,67, 0,77, 0,83, 1] e `morphological_age_anchors` [0, 1, 4, 11, 16, 18, 64, 110]). O próprio `SimpleShapeDistribution` do Anny faz `assert` dessa igualdade. Os arquivos diferem (sha256 `92768aea…` e `fe69f5b7…`) apenas nas distribuições condicionais, que não usamos.
- Logo **não havia descontinuidade numérica**: a idade convertida já era a mesma dos dois lados. A troca de arquivo mudava só os metadados registrados (arquivo e hash).
- Geometria: passo máximo de vértice de 2,4 × 10⁻⁷ m entre `sex_morph` 0,5 − 10⁻⁶, 0,5 e 0,5 + 10⁻⁶ ([varredura](../artifacts/v0.1B/analysis/parameter_sweep.json), `sex_morph.age_30`).
- Correção: o adaptador carrega os dois arquivos, exige igualdade e falha se uma versão futura do Anny os diferenciar. O registro passa a trazer `sex_independent: true` e o hash dos dois. Testes: `test_age_conversion_has_no_sex_threshold`, `test_geometry_is_continuous_across_sex_morph_half`.

### Seis personagens

| Personagem | Idade | sex_morph | muscle | weight | height | proportions | Intenção |
|---|---|---|---|---|---|---|---|
| `cl-b01-m22-lean-tall` | 22 | 0 | 0,70 | 0,25 | 0,45 | 0,60 | jovem, magro, alto |
| `cl-b02-f26-average` | 26 | 1 | 0,50 | 0,40 | 0,38 | 0,50 | jovem, mediano |
| `cl-b03-m47-heavy` | 47 | 0 | 0,35 | 0,95 | 0,32 | 0,40 | meia-idade, pesado |
| `cl-b04-f36-athletic` | 36 | 1 | 0,90 | 0,55 | 0,45 | 0,65 | atlética |
| `cl-b05-m79-short-slight` | 79 | 0 | 0,20 | 0,30 | 0,18 | 0,30 | idoso, baixo, franzino |
| `cl-b06-f71-heavy` | 71 | 1 | 0,25 | 0,85 | 0,28 | 0,35 | idosa, pesada |

`height` foi escolhido pela varredura para estaturas do modelo entre 1,52 e 1,84 m. Os rótulos de intenção descrevem a escolha dos controles, não uma classificação antropométrica.

### Seed

As seis specs usam `body_variation.amplitude = 0`: são curadas e não consomem stream (o registro diz `streams_consumed: []`). A influência da seed foi demonstrada com o mesmo corpo pedido e `uniform_jitter.v1` com amplitude 0,05 ([varredura](../artifacts/v0.1B/analysis/parameter_sweep.json), `seed_influence`):

| Seed | Corpo efetivo (muscle / weight / height / proportions) | Estatura | `geometry_sha256` |
|---|---|---|---|
| 1 | 0,4811 / 0,3516 / 0,3526 / 0,5271 | 1,603 m | `b846fe2b…` |
| 2 | 0,5494 / 0,4176 / 0,3899 / 0,5468 | 1,643 m | `d4b687b3…` |
| 3 | 0,4941 / 0,3901 / 0,4099 / 0,4561 | 1,667 m | `77bca888…` |
| 1 (de novo) | idêntico à primeira linha | 1,603 m | `b846fe2b…` |

Stream: `body.variation.uniform_jitter.v1`, derivado pela regra versionada `agi-forge.seed-stream.v1` (SHA-256 → PCG64). Idade e `sex_morph` nunca são perturbados. Testes: `test_seed_changes_geometry_only_through_variation` (mesma seed → mesmo hash; seed diferente → hash diferente; amplitude 0 → a seed não altera nada).

### Viabilidade dos controles locais (faciais) do Anny

Avaliação sem implementar a Morphology Engine: [`tools/probes/local_changes_feasibility.py`](../tools/probes/local_changes_feasibility.py) → [`local_changes_feasibility.json`](../artifacts/v0.1B/analysis/local_changes_feasibility.json) e figura abaixo. Configuração `local_changes="all"` com o mesmo rig e a mesma topologia `anny` (allowlist inalterada; os alvos vêm de `data/mpfb2/targets`, CC0).

| Pergunta | Resultado |
|---|---|
| Quantos controles? | 256 local changes (pares ±1 de alvos MakeHuman); **137 faciais** (cabeça, testa, sobrancelhas, olhos, orelhas, nariz, boca, queixo, bochechas, pescoço). Há também 20 `measure-*` (circunferências e comprimentos do MakeHuman), relevantes para o A2B |
| Neutralidade | Com todos os local changes em 0, a geometria é **bit a bit igual** à do modelo da v0.1A (diferença máxima 0,0 m) |
| Custo | Cache extra de 615 MB (`build_model_data` 390 MB + `build_compact_model_data` 225 MB). A primeira construção levou 10,9 s com o cache `load_data` da v0.1A já existente (saída da primeira execução da sondagem, não versionada); a execução versionada encontrou o cache pronto (0,004 s). Avaliar os 137 rótulos nos dois sinais, com QC e detector de interseção: 388 s |
| Validade geométrica | 0 dos 274 casos (137 × ±1) falha o QC geométrico |
| Localidade | Deslocamento máximo de 1,0 a 59,0 mm por rótulo. 119 dos 137 movem só vértices da faixa cabeça/pescoço superior (26 cm a partir do topo). Os 18 restantes saem dela: escala e translação da cabeça e do pescoço, papada e queixo, o que é esperado, e também dois rótulos labiais (`mouth-cupidsbow-incr`, `mouth-upperlip-middle-up`), o que não é esperado e merece inspeção antes do uso |
| Interseções novas | 18 rótulos acrescentam auto-interseção corpo-corpo em ±1: a maioria na boca/lábios (ex.: `mouth-scale-vert-incr`, `mouth-trans-forward`), além de escala da cabeça, volume das bochechas e `ear-wing`. 3 rótulos aumentam muito o contato olho × pálpebra (`eyebrows-trans-up`, `{l,r}-eye-height3-incr`) |

**Conclusão**: viável. Os controles faciais funcionam com a mesma licença e a mesma topologia, são locais e não alteram a geometria quando estão em zero, o que preserva todos os hashes atuais. Para a Morphology Engine, faltam: limites por rótulo (vários lábios em ±1 se interpenetram), correlação entre rótulos, simetria esquerda/direita controlada, custo de cache (+615 MB) e integração com a spec (um bloco novo, com versão nova de schema). Nada disso foi implementado.

![local changes](../artifacts/v0.1B/analysis/local_changes_feasibility.png)

## 2. Geração em lote

`generate_batch` / `agi-forge character batch` chamam o mesmo `generate` num laço. O backend mantém o modelo Anny e o regressor de keypoints em cache no processo. A geração individual (`character generate`) não mudou.

Medição única (não é benchmark), mesmos seis specs, sem preview e sem GLB quadriculado: [`tools/probes/batch_timing.py`](../tools/probes/batch_timing.py) → [`batch_timing.json`](../artifacts/v0.1B/analysis/batch_timing.json).

| Modo | Parede |
|---|---|
| Seis processos `character generate` | 90,0 s no total; 10,7–22,5 s por processo (dois processos levaram 21–22 s por variação da máquina; os outros, 10,7–12,3 s) |
| Um processo `character batch` | **20,3 s** no total |
| ├ primeiro personagem | 11,1 s (8,4 s de importação de torch/Warp/Anny + checagens) |
| └ cada personagem seguinte | 1,52–1,62 s (importação 0, carga do modelo 0, forward 0,008–0,014 s) |

Custo por personagem já com o modelo carregado (registro do lote): forward ≈0,01 s, B2A 0,14–0,26 s, QC anatômico ≈1,1 s (o maior custo), escrita do GLB ≈0,01 s, QC de GLB e UV ≈0,1 s. A importação das bibliotecas continua dominando a geração individual. Lote e geração individual produzem a mesma geometria (`same_geometry_single_vs_batch: true`), e o teste `test_batch_matches_golden_and_committed_records` exige registro canônico idêntico ao versionado.

## 3. Medidas antropométricas iniciais (B2A)

Módulo [`anthropometry.py`](../src/agi_forge/character_lab/anthropometry.py) (`agi-forge.b2a.v1`), neutro em relação ao backend. O Anny fornece só os landmarks: 23 keypoints COCO regredidos linearmente dos vértices (centros de juntas, **não** landmarks de pele) e o laço ordenado de 46 vértices da cintura do `anny.Anthropometry`.

| Medida | Método | Unidade |
|---|---|---|
| `stature` | extensão vertical do componente corpo (A-pose) | m |
| `body_volume` / `total_closed_volume` | teorema da divergência no componente corpo fechado / soma com olhos e língua | m³ |
| `body_surface_area` | soma das áreas dos triângulos do corpo | m² |
| `waist_loop_length` | polilinha fechada no laço de vértices da cintura do Anny (segue a pele) | m |
| `*_circumference_tape` / `_contour` | seção horizontal do corpo no nível indicado: perímetro do fecho convexo ("fita esticada") e do contorno | m |
| níveis das seções | cintura: altura média do laço; quadril: altura dos keypoints de quadril (**não** é o nível de maior circunferência glútea); coxa: ponto médio quadril–joelho | — |
| comprimentos | distância entre keypoints (ombro–ombro, quadril–quadril, ombro–cotovelo, cotovelo–punho, quadril–joelho, joelho–tornozelo, esq. e dir.) | m |

**Não medidos** (com motivo no registro): massa, percentual de gordura, IMC (dependem de densidade/composição; o `Anthropometry.mass` do Anny multiplica o volume por 980 kg/m³ fixos, uma suposição) e circunferência do tórax (na A-pose o braço encosta no tórax e a seção horizontal não separa os dois de forma confiável). Uma seção que engloba as duas coxas é marcada indisponível em vez de reportar um valor errado.

**Verificação**:
- Sólidos analíticos (`tests/test_anthropometry.py`): caixa (perímetro 1,0 m, volume, área), prisma de 64 lados (perímetro exato do polígono, rel. 10⁻¹²), prisma em estrela côncavo (contorno > fita = perímetro do pentágono externo), plano exatamente sobre um anel de vértices (deslocado 10⁻⁷ m, valor exato), escolha do contorno pela sonda e detecção de membros encostados.
- Contra o `anny.Anthropometry` na mesma malha (`test_b2a_agrees_with_anny_anthropometry`): estatura 1,897515 m, laço da cintura 0,888286 m e volume total 0,083452 m³ coincidem (tolerância 10⁻⁶ m e 10⁻⁵ relativo). Simetria esquerda/direita dos segmentos ≤ 10⁻⁵ m.

Resultados dos seis (valores do modelo em A-pose; registro de cada personagem):

| Personagem | Estatura (m) | Volume corpo (L) | Área (m²) | Cintura fita (m) | Laço cintura (m) | Quadril fita (m) | Coxa esq. fita (m) | Ombros juntas (m) | Coxa compr. (m) |
|---|---|---|---|---|---|---|---|---|---|
| `cl-b01-m22-lean-tall` | 1,844 | 72,7 | 1,969 | 0,838 | 0,860 | 0,978 | 0,507 | 0,347 | 0,431 |
| `cl-b02-f26-average` | 1,633 | 50,6 | 1,547 | 0,707 | 0,710 | 0,938 | 0,458 | 0,304 | 0,373 |
| `cl-b03-m47-heavy` | 1,699 | 82,5 | 1,954 | 0,994 | 1,004 | 1,078 | 0,557 | 0,359 | 0,378 |
| `cl-b04-f36-athletic` | 1,713 | 59,2 | 1,721 | 0,715 | 0,719 | 0,944 | 0,508 | 0,315 | 0,398 |
| `cl-b05-m79-short-slight` | 1,540 | 48,8 | 1,459 | 0,754 | 0,768 | 0,879 | 0,438 | 0,333 | 0,339 |
| `cl-b06-f71-heavy` | 1,524 | 57,4 | 1,540 | 0,848 | 0,846 | 1,036 | 0,524 | 0,298 | 0,337 |

Custo: 0,14–0,26 s por personagem (dominado pelas seções horizontais em Python). A otimização inversa A2B fica para a v0.2.

## 4. UVs

Perfil de exportação `static-uv-v1` (spec 0.2.0 com `export.texcoords: true`). O perfil `static-v1` da v0.1A continua intacto.

| Aspecto | Decisão / resultado |
|---|---|
| Fonte | `texture_coordinates` (21 334) e `face_texture_coordinate_indices` do Anny, alinhados 1:1 com as 27 420 faces trianguladas (verificado no adaptador) |
| Topologia geométrica × exportada | `HumanMesh` mantém 13 718 vértices soldados e UVs por canto. A exportação cria um vértice por par distinto (vértice, UV): **14 898** vértices, 1 180 duplicados em **1 177** arestas de costura; usa 14 898 das 21 334 UVs |
| Identidade | `geometry_sha256` continua sendo da geometria soldada (igual ao da v0.1A para o mesmo corpo). `texcoord_sha256` `21b7222c…` e o hash do mapa exportado→geométrico `fe991991…` são iguais em todos os corpos (só dependem da topologia; golden `anny-0.6.2-uv`) |
| Normais | Calculadas na malha soldada e copiadas às duplicatas: sombreamento contínuo nas costuras (`seam_duplicates_share_normals`) |
| Escala, winding | Posições copiadas bit a bit; ordem dos cantos preservada (`welded_triangles_equal_source_winding_preserved`) |
| Orientação | glTF t = 1 − v_OBJ. Verificado com o mapa de partes do corpo em espaço UV que o Anny distribui (`data/segmentation/body_parts_segmentation.png`): topo da cabeça cai em `head` e solas em `foot.*` (>90 %); com a convenção oposta não cai. No Blender, o mínimo de v (0,009607) reproduz o da OBJ |
| Espelhamento | Os 27 420 triângulos têm a mesma orientação em UV: não há ilhas espelhadas (relevante para tangentes futuras) |
| Distorção | Escala relativa de texel por triângulo (1,0 = densidade média): p1 0,355, p5 0,490, p50 1,097, p95 1,778, p99 2,363. Cobertura do quadrado UV: 62,6 % |
| QC (relendo o GLB do disco) | 9 checks: FLOAT VEC2, UVs finitas em [0, 1], posições de origem únicas, solda por posição exata recupera os 13 718 vértices, triângulos e UVs de canto iguais à origem, divisão mínima, normais nas costuras, nenhum triângulo UV de área zero |
| Textura de diagnóstico | PNG 1024² gerado deterministicamente (encoder próprio, zlib 9): xadrez 16×16, vermelho cresce com u, verde com t, marcador escuro no canto superior esquerdo de cada célula (mostra espelhamento). Só em `<id>.uv-checker.glb`; não é aparência |

Blender 5.3.0 (importador oficial): 14 898 vértices, 13 718 posições únicas, 27 420 triângulos, camada `UVMap`, imagem `uv_checker_diagnostic` 1024² empacotada. Folha da coleção com o quadriculado:

![uv](../artifacts/v0.1B/collection_uv_checker_sheet.png)

Leitura visual: o quadriculado é contínuo dentro das ilhas; as costuras ficam na linha média do rosto, na nuca/costas, ao longo dos braços e nas mãos (layout UV do MakeHuman). Há cisalhamento diagonal nas pernas e células maiores nas mãos. O layout é o mesmo nos seis, como esperado de uma topologia comum.

## 5. Qualidade visual e anatômica

Folhas de contato no Blender Workbench com luz de estúdio padrão, cor única, cavity e enquadramento fixo para todos: corpo numa janela de 2,1 m com o chão a 5 cm da borda (alturas comparáveis) e rosto numa janela de 0,34 m centrada na cabeça. Coleção acima; folha por personagem em `artifacts/v0.1B/characters/<id>/blender/blender_contact_sheet.jpg` (4 vistas do corpo + 4 do rosto). Preview por software em `<id>.preview.png`.

### Problemas encontrados

Detector exato de auto-interseção ([`anatomy_qc.py`](../src/agi_forge/character_lab/anatomy_qc.py): grade uniforme + teste segmento/triângulo, pares sem vértice em comum), dobras e triângulos-agulha, rodado em cada personagem (≈1–3 s). Close-ups com os triângulos em vermelho: [`artifacts/v0.1B/qc/`](../artifacts/v0.1B/qc/).

| Achado | Onde | Causa verificada | Personagens | Teste |
|---|---|---|---|---|
| Globo ocular atravessa a órbita/pálpebras | olhos | Malha base do Anny 0.6.2: ocorre em **todo** corpo, inclusive no neutro da v0.1A (310 pares por olho). Nas renderizações a pálpebra cobre o contato | 6/6 (288–350 pares por olho) | `test_eyeball_socket_intersection_is_base_mesh_and_eye_only` |
| 4º e 5º dedos do pé se interpenetram | pés | Aparece com `sex_morph` > 0 (alvos femininos do pé): 28 pares em 0,25, 52–54 em 0,5–0,75, 30 em 1,0 | b02, b04, b06 (22–30 pares) | `test_toe_interpenetration_appears_with_female_morph` |
| Cantos da boca se interpenetram | comissuras labiais | **Diagnóstico r2** (condições observadas, hipótese não generalizada): aos 30 anos e no morph masculino, presente em `height` ≤ 0,22 e ausente de 0,24 a 0,30; no corpo do b05 (79 anos) presente também em 0,24 e ausente com a idade em 30. Hipótese: interação altura baixa × idade avançada, sem limiar geral. Detalhe em [BACKLOG CL-B03](BACKLOG_CHARACTER_LAB.md#diagnóstico-cl-b03-revisão-r2) | b05 e variante `height` 0,24 (16 pares cada) | `test_observed_mouth_at_age_30_present_height_022_absent_024`, `test_v01b_b05_variant.py` |
| Dobras (normais adjacentes com produto < −0,5) | orelhas, narinas, região pélvica | Estáveis em todos os controles: geometria da malha base | 6/6 (10–18 arestas) | registrados, sem limiar |
| Triângulos-agulha | — | ângulo mínimo 1,7–3,9°, nenhum < 1° | 6/6 | `count_below_1deg == 0` |
| Vinco na dobra interna do cotovelo | braços | Já visto na v0.1A; geometria da A-pose do MakeHuman | 6/6 | visual |

Outras limitações do modelo base visíveis nas folhas:
- **Rostos muito parecidos**: os seis fenótipos mal alteram a face. Diversidade facial exige local changes (avaliado acima).
- **Envelhecimento adulto discreto**: 79 e 71 anos mostram sulcos leves; não há flacidez marcada (ver o intervalo 0,77–0,93 do eixo `age`).
- **Faixa de peso limitada**: `weight` 0,95 dá barriga moderada; não alcança obesidade.
- Sem cabelo, sem material de olho e corpo nu com as "nudity edits" do Anny.

### Caso de regressão `cl-b05` e variante `height` 0,24

O `cl-b05-m79-short-slight` (`height` 0,18) foi mantido sem alteração como caso permanente de regressão anatômica. A variante [`cl-b05-m79-short-slight-h024`](../specs/characters/v0.1B/variants/cl-b05-m79-short-slight-h024.json) muda **só** `height` para 0,24: estatura do modelo 1,605 m, `geometry_sha256` `291d29b2…`, GLB `cce535d4…`, Khronos com 0 erros e 0 warnings, QC próprio aprovado. **A interseção nos cantos da boca continua, com os mesmos 16 pares** ([close-up](../artifacts/v0.1B/qc/cl-b05-m79-short-slight-h024.intersections.png), [artefatos](../artifacts/v0.1B/variants/cl-b05-m79-short-slight-h024/)). Aumentar a altura não corrige o defeito nem é uma correção aceita: o requisito é suportar baixa estatura sem deformação facial ([backlog CL-B03](BACKLOG_CHARACTER_LAB.md)).

Classificação dos problemas (sobreposição intencional × defeito prejudicial × limitação de capacidade): [BACKLOG_CHARACTER_LAB.md](BACKLOG_CHARACTER_LAB.md).

**Revisão do diagnóstico (r2):** o primeiro texto gravado nos registros (r1, registro 0.2.0) apresentava o limiar observado aos 30 anos como causa geral. Na r2 (registro 0.2.1), cada achado traz classificação, item do backlog, fatores investigados, condições observadas, hipótese e status de generalização. Os registros r1 continuam ao lado dos GLBs como histórico, preservados byte a byte. Os registros atuais estão em [`artifacts/v0.1B/records/diagnosis-r2/`](../artifacts/v0.1B/records/diagnosis-r2/). Specs, geometrias, GLBs e hashes não mudaram ([README dos registros](../artifacts/v0.1B/records/README.md)).

O QC anatômico é **consultivo** (`anatomy_qc.gating = false`): os achados são limitações do modelo base e não rejeitam o GLB, mas ficam no registro com área e causa, e as contagens dos seis estão fixadas em `tests/golden.json`. Uma mudança de contagem falha o teste e pede revisão.

## 6. Licenciamento

Manifesto regenerado com cache vazio por [`tools/build_provenance_manifest.py`](../tools/build_provenance_manifest.py) para a spec da v0.1A e as seis da v0.1B num único processo: [`provenance/anny-0.6.2.manifest.json`](../provenance/anny-0.6.2.manifest.json) (schema 0.2.0).

| Item | Resultado |
|---|---|
| Árvore de dados do Anny | 1 559 arquivos, 107,8 MB, `data_tree_sha256` `7c049d3f…`, **igual** ao da v0.1A |
| Arquivos lidos na geração | 1 136 (v0.1A: 1 134). Novos: `data/shape_calibration/girls.pth` (a conversão de idade agora lê e compara os dois arquivos) e `data/keypoints/coco.pth` (keypoints para B2A; não entram na geometria) |
| Licenças dos arquivos lidos | CC0-1.0 (declarada) e Apache-2.0. Com licença **apenas inferida**: `cached/anny.pth`, `shape_calibration/boys.pth`, `shape_calibration/girls.pth`, `keypoints/coco.pth` |
| Hashes | A construção a frio (140,4 s, incluindo B2A e QC) reproduz `geometry_sha256` e bytes de GLB da v0.1A e dos seis personagens |
| Exclusões | Inalteradas: sem `noncommercial.zip`, sem `anny[smpl]`, rig e topologia só `anny` (testes da allowlist e do bloqueio de download continuam passando) |

Rastreamento por spec: só a primeira geração abre arquivos, porque o modelo, o mapeamento de idade e o regressor de keypoints ficam em cache no processo. Por isso os arquivos aparecem atribuídos a `cl-adult-neutral-0001`. A conversão de idade lê os dois arquivos de calibração para qualquer spec.

**Pendente:** confirmação da NAVER para os quatro arquivos com licença inferida, incluindo a situação dos dados da OMS citados na calibração de forma do Anny. **Não há autorização comercial definitiva.** Detalhes em [LICENSING.md](LICENSING.md).

## Reprodução

```powershell
uv sync --extra preview
```
```powershell
uv run agi-forge character batch specs/characters/v0.1B --out out/v01b --preview --uv-checker
```
```powershell
uv run python tools/blender/run_inspection.py --collection out/v01b out/v01b-blender
```
```powershell
uv run python tools/blender/run_inspection.py --collection out/v01b out/v01b-blender-uv --texture
```
```powershell
uv run python tools/probes/parameter_sweep.py out/analysis
```
```powershell
uv run python tools/probes/anatomy_zoom.py specs/characters/v0.1B/cl-b02-f26-average.json out/qc/b02.png
```
```powershell
uv run pytest
```

Os hashes devem bater com `tests/golden.json` (`v0.1B-collection`) neste ambiente declarado. A equivalência entre plataformas não foi testada.
