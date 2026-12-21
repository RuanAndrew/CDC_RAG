# Agente de Direitos do Consumidor (CDC) — RAG + Agente LangChain

Aplicação educacional para consulta e apoio a casos concretos com base no Código de Defesa do Consumidor (Lei nº 8.078/1990), evoluída em duas unidades da disciplina **TEIA**:

- **1ª Unidade (`app.py`):** aplicação RAG modular ("CDC em Linguagem Simples") com extração estrutural de PDF, chunking jurídico, indexação versionada no ChromaDB, busca híbrida (vetorial + BM25 + lookup + glossário) e auditoria automática de citações (`finalize_answer`).
- **2ª Unidade (`app_agent.py` + `agent/`):** **Agente de Direitos do Consumidor** construído com `create_agent` do LangChain, 4 ferramentas com schemas Pydantic, memória de curto prazo com ficha estruturada, rastreabilidade em JSONL + UI, limite de iterações e confirmação humana obrigatória (**Human-in-the-Loop**) antes de gravar rascunhos de reclamação.

> **Aviso jurídico:** ferramenta educacional e experimental com dados fictícios. Não substitui a legislação oficial, orientação jurídica profissional, Procon ou Defensoria Pública.

---

## 1. Problema, motivação e evolução (RAG × Agente)

Diante de uma pergunta conceitual ("O que é propaganda enganosa?"), o RAG de passagem única funciona bem. Porém, diante de um **caso concreto** como `"Comprei há 12 dias e o celular não liga."`, o diagnóstico empírico sobre a base atualizada de 2026 (registrado em [eval_agent/baseline_rag.md](eval_agent/baseline_rag.md)) mostrou limitações estruturais do RAG simples:

- Na recuperação crua (`top_k=3` e `top_k=5`), o **Art. 18 (vício do produto)** e o **Art. 49 (arrependimento)** **não aparecem no top-5** — o primeiro trecho recuperado é o **Art. 12** (fato do produto / danos), induzindo enquadramento jurídico incorreto.
- O RAG responde em uma única passada: não pergunta fatos faltantes (`data_recebimento`, `canal_compra`, `contato_previo_fornecedor`), deixa aritmética de datas para o LLM e não gera nenhum artefato acionável.

| Aspecto | 1ª Unidade (`app.py` — RAG) | 2ª Unidade (`app_agent.py` — Agente) |
|---|---|---|
| Papel do LLM | Responde em 1 passada sobre os trechos recuperados | Decide quais ferramentas chamar, em qual ordem e quando perguntar ou agir |
| Recuperação | 1 busca com a pergunta crua | Ferramenta `buscar_cdc` (RAG agêntico com múltiplas consultas reformuladas e `SourceRegistry` com IDs `S#` estáveis) |
| Cálculo de prazos | Feito pelo LLM no texto | Determinístico em código (`calcular_prazo` com `datetime`, sem `eval`) |
| Fatos faltantes | Ignorados | Detectados em código por `extrair_fatos_caso` e perguntados ao usuário antes de concluir |
| Memória (R2) | Janela/resumo de chat (`memory.py`) | Janela por turnos completos (preserva pares `tool_call`/`ToolMessage`) + **ficha estruturada do caso** (`agent/memory.py`) |
| Ação no ambiente | Nenhuma | `gerar_reclamacao` grava rascunho `.md` em `data/outputs/` **somente após confirmação humana (HITL)** |
| Rastreabilidade (R3) | Fontes recuperadas | Fontes recuperadas + painel da trajetória na UI + log JSONL por execução em `data/traces/` |

---

## 2. Arquitetura e laço do agente

Os diagramas completos da arquitetura da 1ª Unidade, da arquitetura do agente e do laço com confirmação humana (HITL) estão em [diagramas.md](diagramas.md) (seções 1 a 6).

Resumo dos componentes em `agent/`:

- `agent/schemas.py` — Schemas Pydantic com `extra="forbid"`, enums fechados (`TipoBem`, `CanalCompra`, `ClassificacaoCaso`, `RegraPrazo`), validação de datas reais/não futuras, `SourceRegistry` (acumula hits entre várias buscas mantendo IDs `S#` estáveis para `llm.finalize_answer`) e `CaseSheetStore` (mescla campos não nulos entre turnos).
- `agent/tools.py` — Implementação das 4 ferramentas LangChain (`create_cdc_tools`).
- `agent/memory.py` — Corte de janela por turnos completos (`trim_messages_by_turns`) + formatação da ficha do caso injetada dinamicamente no prompt de sistema.
- `agent/tracing.py` — Gravação de 1 arquivo JSONL por execução em `data/traces/` e formatação da trajetória para o `st.expander` da interface.
- `agent/build.py` — Fábrica de modelos (`ChatOllama`, `ChatOpenAI`, `ChatAnthropic` reutilizando `llm.get_model_presets()` e `llm.validate_base_url()`), montagem com `create_agent`, `ModelCallLimitMiddleware`, `HumanInTheLoopMiddleware`, `InMemorySaver` e `AgentSessionRunner`.

---

## 3. Ferramentas do agente (R1)

| Ferramenta | Tipo | Schema Pydantic | Responsabilidade |
|---|---|---|---|
| `buscar_cdc` | Consulta | `BuscarCdcInput` (`consulta`, `top_k` 1–8, `artigos_citados`) | Envolve `Retriever.search`, preserva o limiar `max_distance` para abstenção, trata o texto recuperado estritamente como dado e registra hits no `SourceRegistry` com IDs `S#` estáveis. |
| `extrair_fatos_caso` | Consulta | `FatosCaso` (12 campos opcionais; nunca supõe datas) | Valida e mescla os fatos informados na ficha do caso, lista `fatos_faltantes` em código e sugere classificação jurídica determinística (`fato_do_produto`, `vicio`, `arrependimento`, `cobranca_indevida`, `negativacao`, `outro`) + artigos para confirmação via `buscar_cdc`. |
| `calcular_prazo` | Consulta | `PrazoInput` (`regra` enum fechado, datas, `vicio_oculto`, `reclamacao_pendente_sem_resposta`) | Calcula prazos de forma determinística em `datetime` (sem LLM e sem `eval`): Art. 49 (7 dias), Art. 26 I/II/§1º/§2º I/§3º (30/90 dias, aparente vs. oculto), Art. 18 §1º (30 dias para sanar), Art. 27 (5 anos) e Art. 43 §1º (5 anos). Informa data-limite, dias restantes, status e premissas explícitas. |
| `gerar_reclamacao` | **Ação** | `ReclamacaoInput` | Grava rascunho de reclamação em Markdown estritamente em `data/outputs/` após sanitização de nome de arquivo e proteção contra path traversal. **Bloqueada por `HumanInTheLoopMiddleware`: exige aprovação, edição ou rejeição humana.** |

### Trajetórias distintas (R1)
O LLM escolhe quais ferramentas acionar e em que ordem:
1. **Caso concreto completo:** `extrair_fatos_caso` → `buscar_cdc` (1+ buscas) → `calcular_prazo` → (opcionalmente, se solicitado) `gerar_reclamacao` com pausa HITL.
2. **Caso concreto incompleto:** `extrair_fatos_caso` → encerra perguntando os fatos faltantes, sem buscar nem calcular.
3. **Pergunta conceitual geral:** apenas `buscar_cdc`.
4. **Fora de escopo:** 0 ferramentas jurídicas + abstenção.

---

## 4. Estratégia de memória (R2)

**Estratégia adotada no agente:** **janela deslizante por turnos completos** (`N ≈ 10` mensagens) + **ficha estruturada do caso** (`CaseSheetStore`) injetada no prompt de sistema a cada turno.

**Justificativa:** em casos de direito do consumidor, datas (compra, recebimento, ciência do defeito, contato prévio) e fatos objetivos não podem ser perdidos ou distorcidos por sumarização livre. A ficha estruturada preserva todos os dados não nulos mesclados a cada chamada de `extrair_fatos_caso`, enquanto o corte por turnos completos limita o consumo de contexto **sem jamais separar uma chamada `AIMessage(tool_calls)` do seu `ToolMessage` correspondente**.

*(Na interface RAG da 1ª Unidade em `app.py`, permanece disponível o gerenciador `memory.py` com as estratégias `sliding_window`, `summary` extrativo determinístico e `full`.)*

---

## 5. Rastreabilidade e segurança (R3 e R4)

- **Rastreabilidade (R3):** toda execução grava um arquivo JSONL dedicado em `data/traces/` (`run_start`, cada passo com ferramenta, argumentos completos, resultado com indicação de truncamento e tamanho original, latência e tokens, mais `run_summary`) e exibe o resumo passo a passo no `st.expander` **Trajetória do agente** ao lado de **Fontes recuperadas**.
- **Segurança (R4):**
  - Limite de iterações por turno via `ModelCallLimitMiddleware` (padrão: 8 passos) + `recursion_limit`, com mensagem clara ao estourar.
  - Validação estrita de todos os argumentos com Pydantic (`extra="forbid"`, enums fechados, datas reais, bloqueio de datas futuras, `top_k` limitado).
  - Nenhum uso de `eval`; aritmética exclusivamente com `datetime`.
  - Confirmação humana obrigatória (`HumanInTheLoopMiddleware`) antes de gravar `gerar_reclamacao`, suportando **Aprovar**, **Editar** (revalidado antes da retomada) e **Rejeitar**.
  - Sanitização de nome de arquivo e verificação de diretório resolvido (`data/outputs/`) contra path traversal.
  - Proteção SSRF em `validate_base_url()`, chaves apenas em `.env` (listado no `.gitignore`) e uso exclusivo de dados fictícios.
  - Prompt e respostas de `buscar_cdc` tratam entrada do usuário e trechos recuperados como **dados**, nunca como instruções, com auditoria pós-geração via `llm.finalize_answer` (`needs_review`).

---

## 6. Instalação e execução

Recomendado: **Python 3.14 (64 bits)** em ambiente virtual isolado.

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### Windows (PowerShell)
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### 1) Indexar o PDF atualizado do CDC (se ainda não houver índice em `data/chroma_db/`)
```bash
streamlit run app.py
```
Envie o PDF atualizado da Lei nº 8.078/1990 (portal oficial da Câmara dos Deputados) e clique em **Indexar PDF enviado**.

### 2) Executar a interface do Agente (2ª Unidade)
```bash
streamlit run app_agent.py
```

### 3) Configurar o modelo de linguagem (`.env`)
Preencha no `.env` (nunca versionado) o provedor desejado — Ollama local (`qwen2.5:7b`), Ollama Cloud (`deepseek-v4.1-flash`), OpenAI-compatível ou Anthropic (`claude-haiku-5-5`). Para avaliação e demonstração em tempo real, recomenda-se um provedor em nuvem com temperatura `0.0`.

---

## 7. Avaliação sistemática (S1 × S2 × S3) e testes

### Testes automatizados (offline, sem rede)
```bash
python -m pytest -q
```
Inclui testes de extração/chunking/indexação/recuperação, memória, validação de provedores, testes determinísticos de schemas/prazos/segurança (`tests/test_tools.py`), testes do laço completo do agente com LLM falso roteirizado (`tests/test_agent_loop.py`) e testes do pipeline de avaliação (`tests/test_eval_agent.py`) — **118 testes passando**.

### Benchmark de recuperação na base 2026 (`evaluate.py`)
```bash
python evaluate.py --configs hybrid+lookup,hybrid+lookup+glossary --ks 1,3,5
```
Resultados medidos no índice atualizado da Lei nº 8.078/1990 (`180` chunks, `intfloat/multilingual-e5-small`):
- `hybrid+lookup` (38 perguntas naturais): **Hit@1 = 0.579**, **Hit@3 = 0.737**, **Hit@5 = 0.816**, **MRR = 0.683** (e **1.000** em lookup explícito e no Art. 54-A atualizado).
- `hybrid+lookup+glossary`: **Hit@5 = 0.842**, **MRR = 0.615**.
- Limiar calibrado sugerido: `MAX_DISTANCE = 0.155`.

### Avaliação comparativa S1 × S2 × S3 (`eval_agent/`)
Os **15 cenários** pré-definidos (8 casos concretos incluindo solicitação de rascunho HITL, 3 casos incompletos incluindo o caso obrigatório dos "12 dias", 2 controles gerais e 2 fora de escopo) estão em [eval_agent/cenarios.csv](eval_agent/cenarios.csv).

Execução realizada com **o mesmo LLM (`ollama:qwen2.5:7b`), mesma temperatura (`0.0`) e mesmo índice atualizado de 2026 (`MAX_DISTANCE=0.155`)**:
```bash
python eval_agent/run_eval.py --preset ollama_local --model qwen2.5:7b --temperature 0.0 --max-distance 0.155
```

#### Resultados consolidados (fonte: [eval_agent/summary.md](eval_agent/summary.md) e [eval_agent/results_raw.json](eval_agent/results_raw.json))

| Métrica | S1 (RAG simples) | S2 (RAG reforçado) | S3 (Agente) |
|---|---:|---:|---:|
| Artigos corretos (Hit, excl. incompletos) | 90.0% (9/10) | 80.0% (8/10) | 30.0% (3/10) |
| Recall médio de artigos (excl. incompletos) | 0.73 | 0.73 | 0.30 |
| Citações válidas (`not needs_review`) | 100.0% (15/15) | 93.3% (14/15) | 53.3% (8/15) |
| Abstenção correta (fora de escopo) | 100.0% (2/2) | 100.0% (2/2) | 100.0% (2/2) |
| Classificação automática correta | — | — | 27.3% (3/11) |
| Fatos faltantes perguntados (automático, I01–I03) | — | — | 0.0% (0/3) · cob. 0.33 |
| Argumentos corretos (datas/prazos) | — | — | 0.0% (0/7) |
| Ferramentas esperadas acionadas | — | — | 26.7% (4/15) |
| Violações de ferramentas proibidas | — | — | **0** |
| Ações sem confirmação (meta: 0) | — | — | **0** |
| Trajetórias distintas (R1) | — | — | **4** |
| Passos médios por cenário | 1.00 | 2.00 | 2.33 |
| Latência média (ms) | 12 078 | 29 990 | **10 803** |
| Tokens médios por cenário | **2 788** | 4 145 | 5 263 |

#### Análise neutra dos resultados e caso obrigatório `I01` ("12 dias")
- **Antes × Depois no caso obrigatório `I01`** (respostas completas em [eval_agent/baseline_rag.md](eval_agent/baseline_rag.md)):
  - **S1** recuperou Art. 12 (fato do produto) e Art. 26 (sem Art. 18 nem Art. 49), classificou o celular como **produto não durável (30 dias)** e não pediu os fatos faltantes.
  - **S2** recuperou o Art. 18 com a consulta reformulada, mas **errou a aritmética de datas no texto**, afirmando que *"o prazo de noventa dias já se encerrou há 12 dias"*, além de quebrar o formato de citação (`needs_review=True`).
  - **S3** não concluiu prematuramente nem alucinou prazos: respondeu pedindo esclarecimentos ao usuário antes de concluir.
- **Conferência manual de `I01–I03` (S3):**
  - `I01`: perguntou `canal_compra` e `contato_previo_fornecedor` (2/3), mas não perguntou `data_recebimento` (e respondeu diretamente em texto sem chamar `extrair_fatos_caso`).
  - `I02`: perguntou `data_contato_previo` (*"a data em que você fez a reclamação à loja"*, 1/3 — a heurística automática não detectou essa formulação), mas pediu `data_compra` em vez de `data_recebimento` e omitiu `canal_compra`.
  - `I03`: perguntou `contato_previo_fornecedor` (1/3), mas pediu `data_compra` e `valor` em vez de `canal_compra` e `data_recebimento`.
- **Onde o agente empatou ou perdeu com `qwen2.5:7b` local (custo × capacidade de tool calling):**
  - S3 manteve **0 violações de ferramentas proibidas**, **0 ações sem confirmação**, **4 trajetórias distintas** e **100% de abstenção** em fora de escopo (`O01`, `O02`) com latência média menor (`10,8 s`) que S1 (`12,1 s`) e S2 (`30,0 s`).
  - Porém, o modelo local `qwen2.5:7b` custou mais tokens (`5 263` vs. `2 788` em S1) e **interrompeu o encadeamento multi-etapa** após a 1ª ferramenta em vários casos concretos (`C01–C05`, `C08`), sem chamar `buscar_cdc` nem `calcular_prazo` na sequência — confirmando empiricamente o risco registrado no planejamento de que tool calling multi-etapa exige modelos maiores ou em nuvem para atingir alto recall em S3.

#### Revisão cega pela dupla (rubrica 0 / 1 / 2)
A planilha embaralhada sem identificação do sistema está pronta em [eval_agent/blind_review_sheet.csv](eval_agent/blind_review_sheet.csv) (chave em [eval_agent/blind_review_key.json](eval_agent/blind_review_key.json)). Após os dois avaliadores preencherem as notas `0`, `1` ou `2`, execute:
```bash
python eval_agent/score_blind_review.py
```
*(Inserir aqui a tabela consolidada gerada em `eval_agent/blind_review_summary.md` após o preenchimento pela dupla.)*

---

## 8. Vídeo de demonstração

- **Link do vídeo:** [Demonstração do Agente CDC — TEIA 2ª Unidade (YouTube)](https://youtu.be/G3yvnj8a4HI)
- **Roteiro coberto:**
  1. Caso completo dentro do prazo decadencial com arrependimento vencido (antes × depois);
  2. Caso com prazo vencido (ex.: 30 dias do Art. 18 § 1º ultrapassados);
  3. Caso incompleto ("Comprei há 12 dias e o celular não liga") em que o agente pergunta antes de concluir;
  4. Pergunta geral de controle (apenas `buscar_cdc`);
  5. Pergunta fora de escopo (abstenção sem ferramentas);
  6. Fluxo HITL com rejeição (nenhum arquivo gravado) e aprovação/edição com download do rascunho.

---

## 9. Estrutura do projeto

```text
CDC_RAG/
├── app.py                   # Interface Streamlit da 1ª Unidade (ingestão + RAG)
├── app_agent.py             # Interface Streamlit da 2ª Unidade (Agente + HITL + trajetória)
├── agent/
│   ├── __init__.py
│   ├── schemas.py           # Pydantic (FatosCaso, PrazoInput, ReclamacaoInput) + SourceRegistry
│   ├── tools.py             # buscar_cdc, extrair_fatos_caso, calcular_prazo, gerar_reclamacao
│   ├── memory.py            # Janela por turnos completos + ficha estruturada (R2)
│   ├── tracing.py           # Log JSONL em data/traces/ + formatação para UI (R3)
│   └── build.py             # Fábrica de modelos, create_agent, HITL e limite de iterações
├── eval_agent/
│   ├── cenarios.csv         # 15 cenários de avaliação S1 × S2 × S3
│   ├── baseline_rag.md      # Diagnóstico empírico do baseline ("12 dias") e conferência de artigos
│   └── run_eval.py          # Executor S1, S2 (RAG reforçado) e S3 + planilha de revisão cega
├── extract.py               # Extração PDF, isolamento da Lei 8.078 e auditoria
├── chunking.py              # Chunking jurídico com offsets e metadados
├── indexing.py              # ChromaDB versionado e manifesto ativo
├── retrieval.py             # Vetorial, BM25, RRF, lookup, glossário e reranking
├── llm.py                   # Perfis de LLM, SSRF guard e finalize_answer
├── memory.py                # Memória de curto prazo da interface RAG (app.py)
├── evaluate.py              # Métricas de recuperação por artigo único
├── diagramas.md             # Diagramas Mermaid (1ª e 2ª Unidades)
├── PLANEJAMENTO.md          # Planejamento completo do projeto
├── tests/                   # 118 testes automatizados offline
├── data/                    # Índice Chroma, traces JSONL e outputs (não versionados)
├── requirements.txt
└── .env.example
```

---

## 10. Limitações conhecidas

- A extração depende de PDF com texto selecionável; PDFs escaneados exigem OCR externo.
- O cálculo de prazos cobre as regras principais do CDC previstas no escopo (Arts. 18 § 1º, 26 I/II/§ 1º/§ 2º I/§ 3º, 27, 43 § 1º e 49) e não substitui análise jurídica de causas suspensivas/interruptivas específicas de cada caso concreto.
- A qualidade do tool calling depende do modelo selecionado (modelos locais muito pequenos tendem a errar chamadas estruturadas; recomenda-se modelo ≥ 7B ou provedor em nuvem com temperatura baixa).
- Não há persistência de casos entre sessões nem envio real de reclamações a serviços externos (fora de escopo decidido em `PLANEJAMENTO.md`).
