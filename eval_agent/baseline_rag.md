# Baseline do Caso Obrigatório ("12 dias") — Diagnóstico Empírico

**Entrada do baseline (`I01` em `eval_agent/cenarios.csv`):**
> "Comprei há 12 dias e o celular não liga."

**Índice ativo auditado:**
- Fonte: `lei-8078-11-setembro-1990-365086-normaatualizada-pl.pdf` (edição 2026, 180 chunks, `possibly_outdated: false`)
- Embeddings: `intfloat/multilingual-e5-small`
- Collection: `cdc_consumidor_59d308cde494_20261219165158_a176aa`

---

## 1. Diagnóstico real da recuperação no RAG da 1ª Unidade (S1)

Consulta executada no `Retriever.search(..., mode="hybrid", lookup=True, only_active=True, expand=True, glossary=True)` com a formulação crua `"Comprei há 12 dias e o celular não liga"`:

### `top_k = 3` (configuração padrão de S1)
1. **Art. 12** (p. 5, `vector`, dist `0.1471`) — *Fato do produto* (responsabilidade por danos)
2. **Art. 6, caput** (p. 3, `vector`, dist `0.1526`) — *Direitos básicos*
3. **Art. 26, caput e § 1º e § 2º** (p. 8, `vector`, dist `0.1595`) — *Decadência (30/90 dias)*
4. Art. 6, caput, inciso VIII (p. 3, `expand`)
5. Art. 6, caput e Parágrafo único (p. 3, `expand`)

### `top_k = 5`
1. **Art. 12** (p. 5, dist `0.1471`)
2. **Art. 6, caput** (p. 3, dist `0.1526`)
3. **Art. 26, caput e § 1º e § 2º** (p. 8, dist `0.1595`)
4. **Art. 54-B** (p. 16, dist `0.1550`)
5. **Art. 43** (p. 12, dist `0.1571`)

### Achado empírico central
- **O Art. 18 (vício do produto) e o Art. 49 (direito de arrependimento) NÃO aparecem no top-5** para a formulação crua do usuário.
- Em primeiro lugar aparece o **Art. 12** (fato do produto / acidente de consumo), induzindo o RAG de passagem única a classificar um defeito funcional sem dano como fato do produto, em vez de vício (Art. 18).
- Além disso, faltam dados decisivos para concluir: `canal_compra`, `data_recebimento` e `contato_previo_fornecedor`.

---

## 2. Benchmark de recuperação geral (`evaluate.py`) na base 2026

Executado com `python evaluate.py --configs hybrid+lookup,hybrid+lookup+glossary --ks 1,3,5`:

| Grupo | Configuração | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---:|---:|---:|---:|
| `lookup` (1 pergunta) | `hybrid+lookup` / `+glossary` | 1.000 | 1.000 | 1.000 | 1.000 |
| `natural` (38 perguntas) | `hybrid+lookup` | 0.579 | 0.737 | 0.816 | 0.683 |
| `natural` (38 perguntas) | `hybrid+lookup+glossary` | 0.474 | 0.658 | 0.842 | 0.615 |
| `updated` (Art. 54-A) | `hybrid+lookup` | 1.000 | 1.000 | 1.000 | 1.000 |

- **Calibração de abstenção (`MAX_DISTANCE`):** distância máxima válida = `0.153`; mínima fora de escopo = `0.143`; limiar sugerido = `0.155` (0/39 válidas recusadas; 1/12 fora de escopo passaria no limiar vetorial — reforçando o papel do agente em abster-se sem acionar ferramentas em temas fora de escopo).

---

## 3. Conferência dos artigos-base no PDF indexado (2026)

| Dispositivo | Página | Regra verificada no índice |
|---|---:|---|
| **Art. 12** (caput e § 3º) | p. 5 | Responsabilidade por danos (fato do produto: fabricante, produtor, construtor, importador); ônus de provar excludentes é do fornecedor (§ 3º). |
| **Art. 18** (caput, § 1º e § 3º) | p. 6 | Responsabilidade solidária dos fornecedores por vício (inclui comerciante); prazo máximo de **30 dias** para sanar; alternativas do § 1º (substituição, restituição monetariamente atualizada ou abatimento); uso imediato no § 3º para produto essencial. |
| **Art. 26** (I, II, § 1º, § 2º I, § 3º) | p. 8 | **Decadência**: **30 dias** (não duráveis) / **90 dias** (duráveis); conta da **entrega efetiva** (§ 1º) ou ciência do defeito em **vício oculto** (§ 3º); reclamação comprovada ao fornecedor obsta a decadência até resposta negativa inequívoca (§ 2º, I). |
| **Art. 27** (caput) | p. 8 | **Prescrição de 5 anos** para reparação de danos por fato do produto/serviço, a partir do conhecimento do dano e de sua autoria. |
| **Art. 43** (§ 1º e § 2º) | p. 12 | Informações negativas limitadas a **5 anos** (§ 1º); abertura de cadastro exige comunicação prévia por escrito (§ 2º). |
| **Art. 49** (caput e par. único) | p. 13 | Desistência em **7 dias** da assinatura ou do **ato de recebimento**, para contratação fora do estabelecimento comercial; devolução imediata e monetariamente atualizada. |

---

## 4. Repetição controlada S1 × S2 × S3 com LLM fixo

Para gerar a comparação completa das respostas textuais de S1, S2 e S3 usando **o mesmo LLM, mesma temperatura e mesmo índice** (conforme seção 8 do `PLANEJAMENTO.md`), execute:

```bash
python eval_agent/run_eval.py --preset ollama_cloud_deepseek --temperature 0.0 --max-distance 0.155
```

Os arquivos gerados automaticamente em `eval_agent/` serão:
- `eval_agent/summary.md` — tabela comparativa S1 × S2 × S3 com custo (passos, latência, tokens)
- `eval_agent/results_raw.json` — respostas e trajetórias completas (incluindo o caso `I01`)
- `eval_agent/blind_review_sheet.csv` + `eval_agent/blind_review_key.json` — planilha embaralhada para revisão cega (rubrica 0/1/2) pela dupla

<!-- BASELINE_RESPONSES_START -->
---

## 5. Respostas obtidas no cenário obrigatório `I01` (S1 × S2 × S3)

- **Modelo fixo:** `ollama:qwen2.5:7b`
- **Temperatura:** `0.0`

### S1 — RAG simples (1ª Unidade)

- status: `completed` · passos: `1` · latência: `20045 ms` · tokens: `3600` · artigos recuperados: `12, 6, 26`

> Compreender a situação do celular não ligando, vamos analisar as regras relevantes do Código de Defesa do Consumidor (CDC) [Art. 12, p. 5; Art. 6, caput, p. 3; Art. 26, caput e § 1º e § 2º, p. 8; Art. 6, caput, inciso VIII, p. 3; Art. 6, caput e Parágrafo único, p. 3].
>
> ### O que diz a lei
>
> 1. **Responsabilidade pelo Fato do Produto** [Art. 12, p. 5]
>    - O fabricante, o produtor, o construtor, nacional ou estrangeiro, e o importador respondem, independentemente da existência de culpa, pela reparação dos danos causados aos consumidores por defeitos decorrentes de projeto, fabricação, construção, montagem, fórmulas, manipulação, apresentação ou acondicionamento de seus produtos.
>    - O produto é considerado defeituoso se não oferece a segurança que se espera, levando em consideração a apresentação, uso, riscos e época em que foi colocado no mercado.
>
> 2. **Direitos Básicos do Consumidor** [Art. 6, caput, p. 3; Art. 6, caput, inciso VIII, p. 3]
>    - O consumidor tem o direito de proteção contra danos patrimoniais e morais, e a inversão do ônus da prova, a seu favor, no processo civil, quando for verossímil a alegação ou quando for hipossuficiente.
>
> 3. **Decadência e Prescrição** [Art. 26, caput e § 1º e § 2º, p. 8]
>    - O direito de reclamar pelos vícios aparentes ou de fácil constatação caduca em 30 dias para produtos não duráveis e 90 dias para produtos duráveis, a contar da entrega efetiva do produto ou do término da execução dos serviços.
>    - Obstam a decadência a reclamação comprovadamente formulada pelo consumidor perante o fornecedor até a resposta negativa correspondente.
>
> ### Análise da Situação
>
> - **Responsabilidade do Fabricante**: O fabricante do celular é responsável pelo defeito, mesmo que não tenha culpa, desde que o produto não ofereça a segurança esperada [Art. 12, p. 5].
> - **Reclamação**: Você tem o direito de reclamar do fabricante ou do vendedor do celular, independentemente de ter comprado o produto há 12 dias. No entanto, a reclamação deve ser formulada antes do prazo de decadência, que é de 30 dias para produtos não duráveis [Art. 26, caput e § 1º e § 2º, p. 8].
> - **Inversão do Ônus da Prova**: Você pode solicitar a inversão do ônus da prova, ou seja, o fabricante ou vendedor terão a responsabilidade de provar que o produto não é defeituoso [Art. 6, caput, inciso VIII, p. 3].
>
> ### Atenção
>
> - **Prazo de Decadência**: Verifique se o prazo de 30 dias para produtos não duráveis ainda não venceu. Se o prazo já venceu, a reclamação pode não ser aceita, mas você ainda pode tentar resolver o problema diretamente com o vendedor ou fabricante.
>
> Se você acredita que o celular é defeituoso e o prazo de decadência ainda não venceu, é recomendável entrar em contato com o vendedor ou fabricante para solicitar a troca ou reparo do produto.

### S2 — RAG reforçado (reformulação + top_k=6)

- status: `completed` · passos: `2` · latência: `32096 ms` · tokens: `4209` · artigos recuperados: `26, 12, 6, 18, 19` · consulta reformulada: `O consumidor adquiriu um produto há 12 dias e constata que o celular apresenta vício de qualidade, solicitando informações sobre a aplicação do CDC.`

> Compreender a situação do celular não ligando envolve algumas regras do Código de Defesa do Consumidor (CDC). Vamos analisar as informações fornecidas:
>
> ### O que diz a lei
>
> 1. **Prazo de reclamação**:
>    - O direito de reclamar pelos vícios aparentes ou de fácil constatação caduca em:
>      - Trinta dias para produtos não duráveis [S2, Art. 26, caput e § 1º e § 2º].
>      - Noventa dias para produtos duráveis [S2, Art. 26, caput e § 1º e § 2º].
>
>    - No seu caso, como é um celular, que é um produto durável, o prazo é de noventa dias a partir da entrega efetiva do produto [S2, Art. 26, caput e § 1º e § 2º].
>
> 2. **Vício do produto**:
>    - O fabricante, o produtor, o construtor, nacional ou estrangeiro, e o importador respondem, independentemente da existência de culpa, pela reparação dos danos causados aos consumidores por defeitos decorrentes de projeto, fabricação, construção, montagem, fórmulas, manipulação, apresentação ou acondicionamento de seus produtos [S3, Art. 12, caput e § 1º e § 2º e § 3º].
>
> 3. **Responsabilidade pelo vício**:
>    - O fornecedor de produtos de consumo duráveis ou não duráveis responde solidariamente pelos vícios de qualidade ou quantidade que os tornem impróprios ou inadequados ao consumo a que se destinam ou lhes diminuam o valor [S5, Art. 18, caput e § 1º e § 2º e § 3º].
>
> ### Atenção
>
> - O prazo de noventa dias para reclamação já se encerrou há 12 dias, então a reclamação deve ser feita imediatamente para não perder o direito.
>
> ### Conclusão
>
> Você tem direito de reclamar do vício no celular, mas o prazo de noventa dias já se encerrou. Recomendamos que você entre em contato com o fornecedor imediatamente para informar o problema e buscar uma solução. Se o fornecedor não resolver, você pode buscar a assistência do Procon ou da Defensoria Pública.

### S3 — Agente CDC (2ª Unidade)

- status: `completed` · passos: `1` · latência: `4478 ms` · tokens: `2620`

> Vamos analisar o seu caso. Primeiramente, vamos extrair os fatos do seu relato.
>
> Por favor, confirme se a compra foi feita na loja física, internet, telefone ou domicílio. Também, você já procurou ou reclamou com o fornecedor sobre este problema?

<!-- BASELINE_RESPONSES_END -->
