# A2B — formulação matemática (`agi-forge.a2b.v1`)

A2B (Anthropometry-to-Body) busca controles do corpo cujas medidas B2A (`agi-forge.b2a.v1`) atinjam valores pedidos. O operador direto é a geração real: `backend.generate` seguido de `anthropometry.measure_values`. O solver não sabe qual modelo paramétrico o backend encapsula.

## Variáveis e domínio

- `x ∈ ℝⁿ`: os controles livres do objetivo, um subconjunto de `muscle, weight, height, proportions` (n ≤ 4), normalizados em [0, 1].
- Os controles travados ficam exatamente no valor de `reference`. `age_years` e `sex_morph` ficam no valor de `fixed`.
- Domínio: a caixa `lo ≤ x ≤ hi` (`bounds`, largura mínima de 0,01 por controle).

## Objetivo

```
minimizar  F(x) = ½ Σᵢ rᵢ(x)²      sujeito a  lo ≤ x ≤ hi

rᵢ(x)     = wᵢ · (mᵢ(x) − tᵢ) / tolᵢ          i = 1..k   (alvos)
r_{k+j}(x) = λ · (xⱼ − x_ref,ⱼ)                j = 1..n   (regularização)
```

- `mᵢ(x)`: a medida i da geometria gerada (SI); `tᵢ`, `tolᵢ`, `wᵢ`: o alvo, a tolerância e o peso.
- Os resíduos são adimensionais, e uma unidade corresponde a uma tolerância. Assim, alvos de grandezas diferentes (m, m², m³) entram na mesma escala.
- Uma medida que o operador não consegue produzir para um corpo (por exemplo, a seção de uma coxa fundida à outra) entra com resíduo fixo `UNAVAILABLE_RESIDUAL = 100` vezes o peso.
- `λ = regularization.weight`, padrão 0,05. Uma unidade de controle afastada da referência custa 0,05 tolerância. A regularização quase não pesa quando os alvos determinam o corpo e decide quando não determinam.

## Método

- `scipy.optimize.least_squares`, método `trf` (região de confiança refletiva, com limites), perda linear e `x_scale = 1`. Critérios de parada: `xtol = 1e-6`, `ftol = gtol = 1e-10`.
- **Jacobiano** por diferenças progressivas com passo fixo `h = 1e-3`. Quando `x + h` ultrapassa o limite superior, usa-se a diferença regressiva. Os vértices são float32, e o B2A é NumPy (seções planas, fecho convexo), sem derivada analítica. O autograd do torch alcança os vértices de repouso (sondagem: `d estatura / d height` = 1,0896 por autograd e 1,089633 por diferenças), mas não atravessa o B2A, por isso não foi adotado.
- **Escolha do passo**: na sondagem, a diferença relativa máxima em relação a `h = 1e-3` foi de 3,1 % com 1e-2, 10,8 % com 1e-4 e 24,8 % com 1e-5. Passos menores ficam mais ruidosos (float32 e eventos de corte das seções). Com 1e-3, o passo fica dentro de uma célula de interpolação do modelo, exceto junto a uma âncora.
- **Arredondamento**: os controles ajustados são arredondados para 6 casas e recortados aos limites. A avaliação final usa esses valores, e é ela que o relatório traz.

## Não convexidade e multi-início `subbox_centres.v1`

Os controles do Anny são lineares por partes em torno de 0,5, e algumas medidas respondem de forma não monotônica a um controle. Uma resolução local pode, portanto, parar na bacia errada.

1. Resolução local a partir de `initial` (padrão: `reference`).
2. Se algum alvo ficar fora da tolerância e `solver.multistart = "subbox_centres.v1"`, avaliam-se os 2ⁿ centros das meias-caixas (cada controle em ¼ ou ¾ do intervalo) e eles são ordenados por custo, com ordenação estável.
3. Resoluções locais a partir desses centros, nessa ordem, até a primeira que atenda a todas as tolerâncias.
4. Se nenhuma atender, retorna-se a resolução local de menor custo.

Exemplo registrado: em `cl-rt-b05`, a partir de 0,5 a primeira resolução para com custo 67,3, do lado errado da âncora de `muscle`. O centro 1 atinge todas as 26 medidas, com custo 3,5e-4.

## Orçamento de avaliações

`solver.max_evaluations` (padrão 1200, máximo 5000) limita **todas** as avaliações reais da geometria: o custo inicial, as avaliações de `F`, cada coluna das diferenças finitas, a triagem do multi-início, a verificação de tolerância de cada resolução e a avaliação final. Todas passam pelo `MeasurementEvaluator`, que conta e memoriza por `x` exato e permite no máximo `max − 1` avaliações durante a busca (a seguinte lança `_EvaluationLimit`). Uma avaliação fica reservada para os controles finais arredondados.

Testes: `test_never_exceeds_the_evaluation_limit` conta as chamadas ao backend fora do solver com limites 1, 2, 7, 30, 55 e 75. Em `cl-b05`, 55 interrompe a triagem do multi-início e 75 interrompe a segunda resolução local durante as diferenças finitas. Sem limite, o mesmo objetivo usa 103 avaliações: 1 + 46 + 16 + 39 + 1.

## Estados

| `numeric` | Significado |
|---|---|
| `within_tolerance` | toda medida pedida da geometria final está dentro da tolerância |
| `converged_outside_tolerance` | as resoluções locais pararam em pontos estacionários com alguma medida fora; **não** prova que o alvo seja inalcançável |
| `evaluation_limit` | o orçamento acabou antes da convergência; o melhor corpo encontrado é relatado |

O estado numérico é separado do estado anatômico (QC consultivo), da exportação (GLB escrito ou não) e da revisão artística (`not_declared`).

## Identificabilidade local

Na solução são calculados os valores singulares do Jacobiano dos alvos, em tolerâncias por unidade de controle, sem os pesos. Uma direção com valor singular < 1 é "fracamente determinada": percorrer todo o intervalo do controle muda cada alvo em menos de uma tolerância. Se houver alguma, outros corpos também atendem aos alvos, e foi a regularização que escolheu este. A afirmação é local; a unicidade nunca é declarada.

Alvos quase duplicados (pares cujas linhas do Jacobiano são paralelas em todos os pontos da sondagem, por exemplo esquerda/direita, fita/contorno e os volumes) geram uma nota no relatório. Valores que não sejam consistentes entre si não podem ser atendidos ao mesmo tempo.

## Resolução do operador e tolerâncias finais

A sondagem `tools/probes/a2b_foundation.py` foi refeita com o código e as tolerâncias finais em `artifacts/v0.2A/analysis/a2b_foundation.json`: 217 avaliações, 12,3 s. A microrrugosidade de cada medida é o desvio máximo em relação a uma reta ao longo de 1e-4 de um controle. Ela fica pelo menos **1953 vezes** abaixo da tolerância de cada alvo; o pior caso é `hip_joint_breadth` (5,1e-7 m contra 1 mm). Tolerâncias padrão: 1 mm para comprimentos e alturas, 5 mm para circunferências de seção (fita e contorno), 2 mm para o laço da cintura, 1e-4 m³ para volumes e 2e-3 m² para área. Ver [VALIDATION_v0.2A.md](VALIDATION_v0.2A.md) §3.
