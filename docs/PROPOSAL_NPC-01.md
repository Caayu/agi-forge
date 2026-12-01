# Proposta — vertical slice NPC-01 (primeiro NPC de referência completo)

Estado: **implementada na branch `feat/forge-npc-01` (01/12/2026), visual aprovado pelo responsável em 01/12/2026 — ver [NPC-01_ULFAR](NPC-01_ULFAR.md).** Aprovada pelo responsável na revisão da B1 (30/11/2026). Após a B2 e uma validação anatômica direcionada, poderá ser congelada uma anatomia de referência e iniciadas aparência e vestuário em paralelo com B3/B4. O NPC não é implementado antes disso. Pedido do responsável na revisão da v0.2B: planejar um primeiro NPC completo — identidade facial, pele realista, cabelo, barba, vestuário, rig e animações — sem implementá-lo agora. O resumo vai para o roadmap do Knowlogy (`knowledge/roadmaps/CHARACTER_LAB.md`), que governa a ordem dos marcos; este documento guarda o detalhe técnico.

## Objetivo e limites

- **Um** personagem adulto autoral, produzido inteiramente pelo pipeline do Forge (spec + seed + versões fixadas), exportado, rigado, animado e exibido na AGI Engine. É o primeiro teste ponta a ponta do pipeline de personagem.
- Qualidade visual: meta artística de ficar no nível ou acima de Starfield, avaliada por **revisão humana registrada**, com referências externas mantidas fora do repositório. Não há benchmark medido que permita afirmar essa comparação hoje.
- Performance: o slice **mede** o custo de um NPC (vértices, ossos, materiais, memória de textura, draw calls, tempo de skinning e de shading na engine) e projeta para populações. As cifras da pesquisa Gemini (75 MB/1000 NPCs, 0,6 ms de skinning, 0,5 ms de SSS) continuam como hipóteses até essa medição.
- Fora do slice: população, famílias, variedade em massa, LODs completos, vestuário modular, envelhecimento estrutural.

## Trilhas

| Trilha | Entrega do slice | Critério de aceite (proposto) |
|---|---|---|
| **1. Anatomia** | Corpo e rosto do NPC por spec 0.3.0: macro + controles semânticos de identidade + assimetria explícita, corretivos v1 ativos | Zero interseções pele/pele em repouso (inclusive CL-B03/CL-B04); controles dentro dos limites validados; QC geométrico, GLB e Khronos sem erro; revisão humana do rosto |
| **2. Aparência** | Pele (material humano especializado do AGI Material Studio), olhos, dentes e língua, cabelo e barba | Materiais sobre o `TEXCOORD_0` atual ou um layout de UV versionado; detalhe fino (poros, rugas) em mapas, não na malha de 13 718 vértices; cabelo e barba numa técnica com custo medido (cards/shells) |
| **3. Vestuário** | Um traje completo, ajustado ao corpo do NPC | Sem interpenetração corpo/roupa em repouso e nas poses do slice; pesos de skin transferidos e verificados |
| **4. Rigging** | Esqueleto corporal exportado com skin; rig facial mínimo (mandíbula, pálpebras, olhos, lábios) | Pesos verificados no Blender e na engine; piscar sem atravessar o globo (CL-B05 classificado); expressões do slice com corretivos (CL-B06) |
| **5. Animação** | Conjunto mínimo: idle, caminhada, uma ação de interação, piscar e fala/expressão básica | Retargeting determinístico; sem interpenetração grosseira nas poses-chave; licença das fontes de movimento verificada |
| **6. Integração** | Import na AGI Engine via AGI Motion; material do Material Studio | O NPC roda na engine com as métricas de custo registradas; nenhuma alteração da engine sem pedido do responsável |

## Dependências reais e adiáveis

Marcos do roadmap do Character Lab (Knowlogy) e etapas da v0.2B ([investigação](INVESTIGATION_v0.2B_MORPHOLOGY.md) §9):

| Marco | Para o NPC-01 | Motivo |
|---|---|---|
| v0.2B **B0** contratos | ✅ concluída | spec 0.3.0, catálogo, corretivos como contrato |
| v0.2B **B1** corretivos CL-B03/CL-B04 | **dependência real — concluída (aprovação regional; pendência da reserva dos dedos)** | rosto em close-up (comissuras) e pés descalços ou visíveis; o critério de zero interseções exige |
| v0.2B **B2** vínculos validados, limites, normalização, assimetria | **dependência real** | identidade facial e assimetria explícita só existem com vínculos validados |
| v0.2B **B3** A2B estendido com compensação | adiável | um NPC autoral não precisa casar medidas-alvo com intenção morfológica; o A2B v1 basta para o corpo |
| v0.2B **B4** diversidade semeada, seleção de coleção | adiável (parcial) | é recurso de população. O NPC-01 usa assimetria explícita (B2); só o **índice de assimetria** como QC é necessário, e é pequeno |
| v0.2B **B5** validação | **parcial** | a validação dos controles e corretivos que o NPC usa; a coleção de referência pode esperar |
| v0.3 dez personagens + revisão humana | **parcial** | o protocolo de revisão humana registrada é necessário; os dez personagens não |
| v0.4 aparência e roupa inicial | **dependência real** | pele, olhos, cabelo, barba e um traje |
| v0.5 rig e animação corporal | **dependência real** | depende do suporte de skinning da engine |
| v0.6 face e expressões | **parcial** | rig facial mínimo e corretivos das expressões usadas (CL-B06, CL-B05); o conjunto completo de expressões pode esperar |
| v0.7 envelhecimento e parentesco | adiável | NPC adulto de idade única |
| v0.8 vestuário modular | adiável | um traje fixo basta |
| v0.9 LOD, compressão, lotes | adiável (medição obrigatória) | LODs completos para populações; o slice só mede o custo do LOD0 |
| v1.0 pipeline de produção | adiável | o slice alimenta o desenho dele |

Dependências externas: AGI Material Studio (material de pele e cabelo), AGI Motion (retargeting e clipes), AGI Engine (skinning, shading e import). Nenhuma delas é alterada pelo Forge por iniciativa própria.

## Sequência

**A sequência principal da v0.2B não muda** (B1 → B2 → B3 → B4 → B5). Justificativa: B1 e B2 são dependências reais do NPC-01 e já vêm primeiro; B3 e B4 não bloqueiam o NPC, mas são baratas depois da B2 e completam a Morphology Engine com o mesmo contexto técnico. Opção para o responsável decidir: depois da B2, congelar a anatomia do NPC-01 e começar a trilha de aparência (v0.4) em paralelo com B3/B4, já que elas não tocam os mesmos arquivos.

Ordem proposta do slice: anatomia (após B1 + B2 + validação parcial) → aparência e vestuário → rig corporal → rig facial mínimo e corretivos de expressão → animação → integração e medição.

## Riscos

- **Teto de detalhe**: 4 128 vértices na cabeça. Qualidade "Starfield" depende de mapas de detalhe e talvez de malha mais densa ou subdivisão; isso pede corretivos e vínculos por topologia (já previsto no contrato, não implementado).
- **Cabelo e barba**: maior risco de custo em populações; precisa de técnica e orçamento medidos antes de escolher.
- **Licenças**: tensores NAVER com licença inferida; fontes de animação (Kimodo ou outras) a verificar; nenhum dado não comercial.
- **Engine**: rig e skinning dependem do suporte da AGI Engine; o slice não pode exigir mudança nela sem decisão do responsável.
- **Avaliação subjetiva**: a comparação com Starfield é artística; precisa de protocolo de revisão com critérios escritos, não de impressão.
