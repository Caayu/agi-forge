# Handoff — Character Lab v0.2B, etapa B0 (contratos)

Estado: **B0 concluída localmente, aguardando revisão independente** (30/11/2026). A B1 não foi iniciada. Sem push, tag ou release. A AGI Engine e os outros repositórios de código não foram alterados.

## Estado do repositório no início

- `cc5ce4a` (sondagens e saídas registradas) e `f075eb1` (investigação) estavam íntegros, com árvore limpa. **Eles já estão no remoto**: o reflog local registra `origin/main` atualizado por push para `f075eb1` em 30/11/2026 16:17 (-03:00). Os commits da B0 abaixo são só locais.
- Linha de base medida antes de qualquer mudança: `uv run pytest` → 175 aprovados, 1 xfail estrito (CL-B03), 198,6 s.

## Entregue

- **Spec 0.3.0** ([schema](../schemas/character-spec-0.3.0.schema.json)): `correctives.profile` obrigatório, bloco `morphology` opcional e versionado à parte. Specs 0.1.0/0.2.0 continuam com os mesmos bytes e hashes; não são migradas ao carregar.
- **Contrato de morfologia** ([MORPHOLOGY_CONTRACT.md](MORPHOLOGY_CONTRACT.md), `character_lab/morphology.py`): catálogo semântico neutro (65 controles, rascunho), camadas `frame`/`soft_tissue`/`identity`, domínio e neutro, assimetria bilateral e antissimétrica, normalização de escala, cinco conjuntos de compensação, precedência, códigos de incompatibilidade, perfis de corretivos, critérios de diversidade e assimetria com unidades e justificativas, seção `morphology` do registro 0.3.0.
- **Adaptador-rascunho do Anny** (`backends/anny_morphology.py`): vínculos com nomes verificados, `translate` puro, recusa de tudo que não é neutro.
- **Migração explícita**: `migrate_spec` e `agi-forge character migrate`.
- **Geração**: spec 0.3.0 neutra com perfil `none` gera a mesma geometria (medido contra os goldens); o resto é recusado antes de gravar arquivos.
- **Backlog**: CL-B06 (sorriso, v0.6). **Proposta** do vertical slice: [PROPOSAL_NPC-01.md](PROPOSAL_NPC-01.md).

Nenhum GLB, golden, registro em `artifacts/`, spec existente ou geometria mudou. O `xfail` estrito do CL-B03 está intacto. Como nenhum GLB mudou, o Khronos glTF-Validator não precisou rodar.

## Testes

`uv run pytest`: **285 aprovados, 1 xfail estrito**, 151,8 s (175 anteriores + 108 contratuais sem Anny em ~1 s + 2 de neutralidade com Anny em 15,9 s).

```powershell
uv run pytest tests/test_morphology_contract.py tests/test_spec_030_neutrality.py
```

## Commits desta etapa

`3a28fcb` (contrato e spec 0.3.0), `fa7a15b` (adaptador, registro 0.3.0, CLI), `a1e2a05` (testes), `78ddc83` (documentação do contrato e backlog), `45d4847` (proposta NPC-01), `44132fc` (este handoff e README) e o commit que registra o Knowlogy.

No Knowlogy (documentação, a pedido do responsável): `c26771e`, local, com o resumo da proposta NPC-01 e o estado da v0.2B em `knowledge/roadmaps/CHARACTER_LAB.md`, a entrada `IDEA-0038` em `REGISTRY.md` e a linha de 30/11/2026 em `knowledge/history/TIMELINE.md`.

## Para a revisão independente

Pontos que pedem olhar crítico:

1. **Catálogo-rascunho**: nomes, camadas e regiões dos 65 controles; se algum deve sair ou entrar antes do congelamento na B2 (cada mudança sobe `v1-draft.N`).
2. **Vínculos-rascunho**: só a existência dos nomes foi verificada. Escolhas sem verificação semântica: `eyes.canthal_tilt` → `eye-corner2-up`, `jaw.mandible_width` → `chin-bones-incr`, `adiposity.abdominal` → `stomach-pregnant-incr` (o mesmo rótulo da sondagem), `eyes.depth` com sinal negativo.
3. **Faixas de assimetria**: 0,25 (rosto) e 0,10 (membros) em unidades normalizadas são escolhas artísticas provisórias propostas nesta etapa; a faixa numérica do índice ficou pendente da B4 por falta de proposta numérica e de fonte verificada.
4. **Camadas**: `frame` como parte da camada antropométrica e `identity` sem compensação. Isso impede que um ajuste de medidas altere o rosto.
5. **Registro 0.3.0** só para specs 0.3.0: as specs antigas continuam gerando registros 0.2.1.

## Decisões pendentes do responsável

- Faixa numérica do índice de assimetria (B4).
- Opção de paralelizar a aparência do NPC-01 com B3/B4 depois da B2 ([PROPOSAL_NPC-01.md](PROPOSAL_NPC-01.md), seção "Sequência").
- Inalteradas: licença inferida dos tensores NAVER; medidas B2A não são ISO 7250-1.

## Escopo proposto da B1 (não iniciada, aguarda autorização)

Investigação §9.1 e contrato §8: detectores regionais (dedos e boca) com profundidade; ferramenta geradora determinística e dados versionados dos corretivos CL-B04 (com altura como terceira variável) e CL-B03 (contínuo, decisão 1), com manifesto e teste de regeneração; verificação em execução e separação por corpo como reserva registrada; grade de validação da investigação §7.2 itens 3 e 4; o adaptador passa a realizar o perfil `agi-forge.correctives.v1`; testes positivos dos corpos `cl-b05` em spec 0.3.0 no lugar do teste de recusa, mantendo o `xfail` histórico das specs 0.2.0; proveniência e `LICENSING.md` com os dados derivados.

## Riscos conhecidos

- O catálogo e os vínculos podem mudar na B2: nenhum asset depende deles ainda, porque nada não neutro é realizável.
- A normalização `anatomical_dimension.v1` precisa da medida `head_height`, que o B2A v1 não tem (será um acréscimo aditivo, `b2a.v2`).
- Determinismo garantido só no ambiente declarado (Windows x86_64, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1).
