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
