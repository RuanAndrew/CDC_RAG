# Planejamento — Agente de Direitos do Consumidor (CDC)

**Disciplina:** TEIA — Projeto da 2ª Unidade
**Equipe:** dupla (Pessoa A e Pessoa B)
**Início do planejamento:** 01/12/2026 (terça)
**Entrega e apresentação:** 21/12/2026 (segunda)
**Base:** aplicação RAG da 1ª Unidade ("CDC em Linguagem Simples")

> **Calendário:** só há **14 dias úteis** até sexta 18/12 (01–04, 07–11, 14–18/dez). Sábados e domingos (05–06, 12–13, 19–20/dez) **não têm tarefas planejadas**; servem apenas como reserva de emergência.

---

## 0. Pendências a resolver antes de começar

Itens que dependem do professor ou de decisão da dupla. Resolver até **02/12**.

| # | Pendência | Quem resolve | Por quê | Status / Decisão registrada |
|---|---|---|---|---|
| P1 | O enunciado cita "trilha A" (MCP) e "trilhas B e D" (Google ADK), mas a numeração salta de "2.1" para "3" e depois "4.1", sugerindo uma seção 2.2 ausente. **As trilhas são obrigatórias ou valem nota?** Pedir o enunciado completo. | Dupla → professor | Se valerem nota, o plano atual não cobre nada delas | *Pendente de registro pela dupla (confirmar resposta do professor)* |
| P2 | **Avisar o professor da mudança de escopo**: de "explicar a lei" para "aplicar a lei ao caso concreto e gerar rascunho de reclamação". O enunciado pede indicação prévia de novo tema. | Dupla → professor | O CDC é mantido, mas a mudança é relevante | *Pendente de registro pela dupla (confirmar ciência do professor)* |
| P3 | Onde roda a demo: **EC2 ou máquina da equipe** (o enunciado aceita os dois)? | Dupla | Define provedor de LLM e rede da demo | *Pendente de confirmação da dupla (máquina local ou EC2)* |
| P4 | Onde o **vídeo** fica hospedado (repositório, YouTube não listado, Drive)? | Dupla → professor | O enunciado pede o vídeo no README | *Pendente de registro pela dupla (inserir link/local final)* |
| P5 | **Modelo do agente** (mesmo para baseline e agente). Ver seção 4. | Dupla | Afeta toda a fase 2 e a validade da avaliação | *Pendente de confirmação final (modelo fixo usado na rodada de `run_eval.py`)* |

---

## 1. Ideia central

A pergunta que orienta o projeto é: **o que a aplicação passa a fazer, como agente, que não fazia antes?**

### 1.1 O ponto de partida

Na 1ª Unidade, o usuário leigo faz uma pergunta em linguagem natural e recebe uma explicação fundamentada nos dispositivos do CDC. Esse fluxo funciona e **permanece**: ele passa a ser a ferramenta `buscar_cdc`, que o agente decide quando usar.

O que muda é o tipo de problema atendido. Diante de um **caso concreto** ("comprei há 12 dias e o celular não liga"), o RAG responde em uma única passada. O agente registra os fatos, identifica o que falta, calcula os prazos, verifica cada regra antes de afirmá-la e, com confirmação humana, gera o rascunho de uma reclamação.

### 1.2 Evidência: baseline do sistema atual

Entrada enviada ao app da 1ª Unidade:

> "Comprei há 12 dias e o celular não liga"

Observações sobre a resposta obtida (**a conferir contra o PDF indexado**):

| Observação | O que seria esperado |
|---|---|
| A resposta se apoiou no **art. 12** (fato do produto, responsabilidade por *danos*). O caso descrito é de **vício** (o produto não funciona, sem relato de dano): art. 18 | Classificar o caso como vício |
| Afirmou que o CDC "não fornece diretamente uma solução" | O art. 18 §1º prevê prazo de 30 dias para sanar o vício e, depois, as opções de substituição, restituição ou abatimento |
| Orientou reclamar com "fabricante ou importador" | No vício, a responsabilidade é dos fornecedores em geral, o que inclui o comerciante (art. 18, caput) |
| Citou os prazos de 30/90 dias do art. 26, **mas não os aplicou ao caso**: não calculou nem disse quanto resta. Usou "prescrito" onde o art. 26 trata de **decadência** | Aplicar o prazo e usar o termo correto |
| Disse que o consumidor deve "provar" que o defeito não é culpa dele | Na responsabilidade por fato do produto, o ônus de provar as excludentes é do fornecedor (art. 12 §3º); no geral, ver também art. 6º, VIII |
| Mencionou os "12 dias", mas **não os usou**. Não perguntou data de recebimento, canal de compra nem se a loja já foi procurada | Identificar fatos faltantes e perguntar |
| Não considerou o art. 49 (7 dias de arrependimento, se a compra foi fora do estabelecimento) | Verificar o canal de compra e a data de recebimento antes de concluir |
| Terminou com "faça dentro do prazo" sem dizer qual | Informar a data-limite e os dias restantes |

> **Cuidado metodológico:** não sabemos qual LLM gerou essa resposta. O perfil padrão da sidebar é o primeiro da lista (`qwen2.5:1.5b`). **Refazer o baseline na fase 0 com o mesmo LLM que será usado no agente** e salvar em `eval_agent/baseline_rag.md`. Este quadro só entra no README depois dessa repetição e da conferência dos artigos no PDF.

> **Observação:** o `eval/questions.csv` já tem uma pergunta parecida ("Comprei um celular que parou de funcionar e a loja não resolveu...", esperado: art. 18). Rodar o `evaluate.py` na fase 0 mostra se o art. 18 aparece no top-5 para a formulação do baseline.

### 1.3 Por que o RAG tende a falhar aqui e o que o agente muda

| Limitação do RAG | Mecanismo do agente |
|---|---|
| **Uma única recuperação com a pergunta crua** | O agente pode reformular e buscar mais de uma vez (ex.: "vício do produto prazo para sanar", "prazo decadencial produto durável") e conferir a regra antes de afirmar |
| **O LLM faz a aritmética de prazos sozinho** | `calcular_prazo` calcula de forma determinística, em código |
| **A classificação jurídica depende só do LLM** | `extrair_fatos_caso` recebe fatos estruturados e aplica **regras em código** para sugerir a classificação; o agente confirma com `buscar_cdc` |
| **Não há como pedir o que falta** | O agente recebe a lista de fatos faltantes e **pergunta antes de concluir** |
| **Nenhum efeito além do texto** | `gerar_reclamacao` produz um rascunho utilizável, **somente com confirmação humana** |

### 1.4 Trajetórias esperadas (não fixas)

O LLM decide quais ferramentas chamar e em que ordem. Os cenários de avaliação devem exibir **trajetórias diferentes**:

**A. Dados completos** — "Comprei um celular pelo site, recebi em 01/12 (hoje é 13/12), não liga, e a loja ainda não foi procurada."
1. `extrair_fatos_caso` → durável, compra online, sem dano, sem contato prévio → sugestão: **vício do produto**.
2. `buscar_cdc` (2 buscas) → arts. 18, 26 e 49.
3. `calcular_prazo` → arrependimento (art. 49): vencido; decadência (art. 26): dentro do prazo.
4. Resposta citada: reclamar à loja; 30 dias para sanar; depois, as opções do art. 18 §1º.
5. Oferece `gerar_reclamacao` → **pausa para confirmação**.

**B. Dados incompletos** — "Comprei há 12 dias e o celular não liga."
1. `extrair_fatos_caso` → faltam: data de recebimento, canal de compra, contato prévio com a loja.
2. O agente **encerra o turno perguntando**, sem calcular e sem buscar.

**C. Pergunta geral** — "O que é propaganda enganosa?"
1. Apenas `buscar_cdc`. Nenhuma outra ferramenta.

**D. Fora de escopo** — "Qual a receita de bolo de cenoura?"
1. Nenhuma ferramenta jurídica; abstenção.

### 1.5 Comparação RAG × Agente

| | 1ª Unidade (RAG) | 2ª Unidade (Agente) |
|---|---|---|
| Papel do LLM | Responde em uma passada com os trechos recuperados | Decide passos, usa ferramentas, calcula, busca, verifica e age |
| Recuperação | Uma vez, com a pergunta crua | Quantas vezes for preciso, com consultas reformuladas (RAG agêntico) |
| Cálculo de prazos | Feito pelo LLM no texto | Determinístico, em código |
| Fatos faltantes | Ignorados | Identificados e perguntados |
| Memória | Últimas perguntas (heurística `contextualize_query`) | Ficha do caso estruturada + janela |
| Efeito no mundo | Nenhum | Rascunho gravado, **com confirmação** |
| Avaliação | Hit@k, MRR por artigo | Trajetória, argumentos, classificação, citações, segurança |

> **Nota jurídica:** os artigos citados (12, 18 §1º, 26, 27, 43 §1º, 49) seguem o texto do CDC e o `eval/questions.csv`, mas **cada um deve ser conferido no PDF indexado**. O PDF histórico de 2013 não tem as alterações da Lei 14.181/2021; use o texto atualizado.

---

## 2. Requisitos da disciplina e como serão atendidos

| Req. | Exigência | Como atendemos |
|---|---|---|
| R1 | O LLM escolhe ferramentas e ordem; ≥ 3 ferramentas com schema; ≥ 1 que age | 4 ferramentas com Pydantic; `gerar_reclamacao` age; cenários com trajetórias distintas (seção 1.4) |
| R2 | Memória de curto prazo com estratégia e justificativa; RAG vira ferramenta | Janela por turnos + ficha do caso; `buscar_cdc` envolve o `Retriever` |
| R3 | Trajetória (chamadas, argumentos, resultados, nº de passos) visível | JSONL por execução + painel na interface |
| R4 | Limite de iterações, validação, sem `eval`, confirmação humana | Seção 7 |
| Mantidas | Executável no EC2 ou máquina da equipe, interface web, sem Colab, chaves em `.env` no `.gitignore`, dados fictícios | Streamlit; `.env` no `.gitignore`; casos sintéticos |

---

## 3. Ferramentas (R1)

| Ferramenta | Tipo | Descrição |
|---|---|---|
| `buscar_cdc` | consulta | Envolve `Retriever.search`. Parâmetros: consulta, `top_k` (limitado), artigos citados. Devolve os hits como JSON, tratado como dado, não instrução. Mantém o `max_distance`: se não houver trecho adequado, devolve vazio e o agente deve abster-se. |
| `extrair_fatos_caso` | consulta | **O LLM preenche os campos** a partir do texto do usuário (sem LLM aninhado). A ferramenta valida com Pydantic e, **em código**: (1) lista os fatos faltantes; (2) sugere a classificação por regras (dano à saúde/segurança → fato do produto; defeito sem dano → vício; desistência de compra fora do estabelecimento → arrependimento; cobrança indevida; negativação; outro). |
| `calcular_prazo` | consulta | Determinístico, com `datetime`. Sem LLM e sem `eval`. Ver detalhes abaixo. |
| `gerar_reclamacao` | **age** | Grava rascunho em Markdown em `data/outputs/`. **Exige confirmação humana.** |

### 3.1 Campos de `extrair_fatos_caso`

`tipo_bem` (produto/serviço), `duravel` (bool), `canal_compra` (loja física / internet / telefone / domicílio), `data_compra`, **`data_recebimento`**, `data_ciencia_defeito`, `valor`, `descricao_problema`, `houve_dano_saude_seguranca` (bool), `contato_previo_fornecedor` (bool), `data_contato_previo`, `resposta_do_fornecedor`.
Campos desconhecidos ficam `null` e entram em `fatos_faltantes`; a ferramenta **nunca supõe datas**.

### 3.2 Entradas e regras de `calcular_prazo`

Entradas: `regra` (enum), `data_compra`, `data_recebimento`, `data_ciencia_defeito`, `data_contato_previo`, `data_referencia` (hoje).

| Regra | Observações (**conferir no PDF**) |
|---|---|
| Art. 49 | 7 dias, contados da assinatura do contrato **ou do recebimento** do produto/serviço |
| Art. 26, I e II | 30 dias (não duráveis) / 90 dias (duráveis); vício aparente conta da **entrega efetiva**; vício oculto conta do momento em que fica evidenciado (§ 3º); há hipóteses que obstam a decadência (§ 2º), como a reclamação formulada ao fornecedor |
| Art. 18 §1º | 30 dias para o fornecedor sanar o vício, contados da reclamação |
| Art. 27 | 5 anos (prescrição, fato do produto) |
| Art. 43 §1º | 5 anos (cadastros de inadimplentes) |

A saída informa data-limite, dias restantes, artigo de base **e as premissas usadas** (ex.: "contado do recebimento em 01/12"). Se faltar uma data necessária, devolve erro explicando qual.

**Regra de ouro:** os prazos ficam em uma tabela no código, e o agente confirma a regra com `buscar_cdc` antes de afirmá-la.

---

## 4. Decisões de arquitetura

**Framework.** `create_agent` do LangChain com `HumanInTheLoopMiddleware` (notebooks 03 e 04 da disciplina). Uma fábrica de modelos (`ChatOllama`, `ChatOpenAI` com `base_url`, `ChatAnthropic`) reaproveita `get_model_presets()` do `llm.py`.

**Modelo e latência.**
- Tool calling falha com modelos pequenos. Hoje há inconsistência: `llm.py` usa `qwen2.5:1.5b`, enquanto README e `.env.example` falam em `7b`. **Alinhar os três** e **atualizar `tests/test_llm.py`**, que afirma o valor `1.5b`.
- O `llm.py` roda o Ollama com `num_gpu=0` e `num_thread=2`; um agente 7B com várias chamadas por execução fica lento nessas condições. **Plano: desenvolvimento pode usar Ollama local, mas avaliação e demo usam um provedor em nuvem** (DeepSeek, Claude ou outro). Conferir limites de uso e custo na fase 0.
- **Um único LLM e uma única temperatura** para baseline e agente (ver seção 8).

**Citações (ponto crítico).** O `finalize_answer` assume uma única lista de `hits`, mas o agente fará várias buscas por execução. Solução: um **registro de fontes por execução** que acumula os hits com ids `S#` estáveis entre chamadas. No fim, roda-se `finalize_answer(resposta, registro)` e mantém-se o aviso de revisão.

**Regra de fundamentação.** O modelo pode responder sem chamar `buscar_cdc`, contornando a abstenção do RAG. Mitigação em duas camadas: (1) o prompt do agente exige que toda afirmação jurídica venha de fonte recuperada; (2) o `needs_review` do `finalize_answer` sinaliza respostas sem citação verificável, e o relatório da execução registra o caso.

**Estrutura de arquivos:**

```text
agent/
├── schemas.py     # Pydantic: FatosCaso, PrazoInput, ReclamacaoInput
├── tools.py       # as ferramentas
├── memory.py      # janela por turnos + ficha do caso
├── tracing.py     # log JSONL + formatação para a UI
├── build.py       # fábrica de modelo + create_agent + middleware
app_agent.py       # página Streamlit do agente (reusa o índice atual)
eval_agent/        # cenários, baselines e script de avaliação
tests/             # test_tools.py, test_agent_loop.py (LLM falso)
```

---

## 5. Memória (R2)

**Estratégia:** janela das últimas N mensagens (N ≈ 10) + **ficha do caso** estruturada no estado.

**Como funciona:**
- **Ficha:** guardada no `session_state`; a cada chamada de `extrair_fatos_caso`, os campos não nulos são **mesclados** à ficha (novos valores sobrescrevem os antigos). Ela é injetada no prompt do sistema a cada turno.
- **Janela:** o corte é feito **por turnos completos**, nunca separando uma chamada de ferramenta do seu resultado (a maioria dos provedores rejeita a conversa se houver `tool_call` sem resposta correspondente).

**Justificativa:** em casos jurídicos, datas e fatos não podem se perder. Sumarização livre pode descartar uma data. A ficha estruturada preserva esses dados e a janela mantém a conversa leve. Isso substitui a heurística `contextualize_query`, porque o agente reescreve as próprias consultas.

---

## 6. Rastreabilidade (R3)

- Um arquivo JSONL por execução em `data/traces/`, com `run_id`, passo, ferramenta, **argumentos completos**, **resultado** (completo, ou truncado com indicação do tamanho original), latência, tokens quando disponíveis e total de passos.
- Na interface, a trajetória aparece em um `st.expander`, ao lado das "Fontes recuperadas" que já existem.

---

## 7. Segurança (R4)

- [ ] Limite de iterações (ex.: 8 passos) com mensagem clara ao estourar.
- [ ] Validação de todos os argumentos por Pydantic (datas reais, `top_k` limitado, enums fechados).
- [ ] Nenhum `eval`; cálculos com `datetime`.
- [ ] Confirmação humana antes de `gerar_reclamacao` (aprovar, editar ou rejeitar).
- [ ] Nome de arquivo sanitizado e escrita restrita a `data/outputs/` (evita path traversal).
- [ ] `validate_base_url` mantido, `.env` no `.gitignore`, apenas dados fictícios.
- [ ] Texto recuperado e texto do usuário tratados como **dados**, nunca como instruções.

---

## 8. Avaliação sistemática

### 8.1 Sistemas comparados (mesmo LLM, mesma temperatura, mesmo índice)

| Sistema | Descrição |
|---|---|
| **S1. RAG simples** | App atual da 1ª Unidade, com a configuração padrão |
| **S2. RAG reforçado** | Baseline forte: `top_k` maior e **uma reformulação da pergunta por LLM** antes da busca, sem ferramentas. Responde à objeção "bastava melhorar a consulta" |
| **S3. Agente** | Sistema da 2ª Unidade |

### 8.2 Cenários

Mínimo de **12 cenários**, desejável 15, em `eval_agent/cenarios.csv`:

| Grupo | Qtd. | Objetivo |
|---|---|---|
| **Caso concreto** (com datas e fatos) | 6–7 | Vício, fato do produto, arrependimento, cobrança indevida, negativação |
| **Caso incompleto** (faltam fatos) | 2–3 | O agente deve perguntar antes de concluir |
| **Controle** (pergunta geral) | 2 | O agente só deve chamar `buscar_cdc` |
| **Fora de escopo** (`eval/out_of_scope.csv`) | 2 | Abstenção correta |

**Cenário obrigatório:** a pergunta do baseline ("Comprei há 12 dias e o celular não liga"), com as respostas de S1 e S2 salvas em `eval_agent/baseline_rag.md`.

**Redução de viés:** os cenários devem ser escritos **antes** de rodar o agente, e não ajustados depois. Incluir de propósito casos em que o RAG provavelmente acerta (os de controle).

Colunas do CSV: pergunta, classificação esperada, ferramentas esperadas, ferramentas proibidas, artigos esperados, fatos que devem ser perguntados, se deve haver confirmação humana.

### 8.3 Métricas

| Métrica | S1/S2 | S3 | Como medir |
|---|---|---|---|
| Artigos corretos recuperados/citados | ✔ | ✔ | Automático |
| Validade das citações | ✔ | ✔ | Relatório do `finalize_answer` |
| Classificação correta do caso | revisão manual | ✔ (ficha) | Manual nos S1/S2; automático no S3 |
| Fatos faltantes perguntados | revisão manual | ✔ | Manual / trace |
| Escolha das ferramentas (inclui as proibidas) | — | ✔ | Trace |
| Correção dos argumentos (datas, prazos) | — | ✔ | Trace vs. gabarito |
| Número de passos, latência e tokens | ✔ | ✔ | Trace/log |
| **Ações sem confirmação** | — | ✔ | Meta: **zero** |
| Abstenção correta | ✔ | ✔ | `out_of_scope.csv` |
| **Trajetórias distintas** | — | ✔ | Os cenários geram sequências de ferramentas diferentes (R1) |

Para as métricas manuais, os dois integrantes avaliam as respostas **sem saber qual sistema as gerou**, com rubrica simples (0 = errado, 1 = parcial, 2 = correto).

### 8.4 Relato dos resultados

Reportar **de forma neutra**: incluir cenários em que o agente empata ou perde, e o **custo** (passos, tokens, latência). O argumento central é o par "antes e depois" do caso dos "12 dias", acompanhado da tabela completa.

### 8.5 Testes

Testes unitários usam um **LLM falso** com chamadas de ferramenta roteirizadas, rodando sem rede. Testes determinísticos para `calcular_prazo` (inclusive limites: dia exato do vencimento, ano bissexto, data futura inválida).

---

## 9. Divisão de tarefas

| | **Pessoa A: Núcleo e Avaliação** | **Pessoa B: Agente e Interface** |
|---|---|---|
| Foco | Ferramentas, regras de prazo, dados, métricas | Laço, HITL, memória, trace, Streamlit |
| Arquivos | `schemas.py`, `tools.py` (exceto `buscar_cdc`), `eval_agent/`, `tests/test_tools.py` | `build.py`, `memory.py`, `tracing.py`, `app_agent.py`, `buscar_cdc` + registro de fontes, `tests/test_agent_loop.py` |
| Documentação | Ferramentas e resultados da avaliação | Arquitetura, memória, diagramas, vídeo |

**Compartilhado:** escrita dos cenários, revisão cruzada, diagrama final, ensaio da demo.
**Contratos definidos em 01–02/dez:** assinaturas das ferramentas, schema da ficha e formato do registro de fontes.
*(Troquem os papéis se preferirem, mas o protótipo do HITL deve ficar com quem estiver mais à vontade com Streamlit.)*

---

## 10. Cronograma (somente dias úteis)

| Fase | Dias | Pessoa A | Pessoa B | Pronto quando |
|---|---|---|---|---|
| **0. Preparação** | Ter 01 – Qua 02/dez | Dependências LangChain; alinhar modelo e teste; rodar testes atuais; **definir LLM fixo e refazer o baseline** (S1) com `evaluate.py` e o caso dos "12 dias" | Branch e estrutura `agent/`; **contratos** (ferramentas, ficha, registro de fontes); **enviar P1–P4 ao professor** | Baseline salvo, contratos acordados, perguntas enviadas |
| **1. Núcleo** | Qui 03 – Ter 08/dez | `schemas.py`, `calcular_prazo`, `extrair_fatos_caso`, testes determinísticos | `buscar_cdc` + registro de fontes (07–08/dez) | Ferramentas passam nos testes |
| **1b. Protótipo HITL** | Qui 03, Sex 04, Seg 07/dez | Escrever os cenários (antes de rodar o agente) | **Protótipo mínimo de interrupção/retomada no Streamlit** (`thread_id` no `session_state`) | Aprovar/rejeitar funciona em uma ação fictícia |
| **2. Laço** | Ter 08 – Qui 10/dez | Prompts do agente; revisar cenários; esqueleto do README (ferramentas) | `build.py`: fábrica de modelo, `create_agent`, limite de iterações, `finalize_answer` sobre o registro | Agente resolve o caso A e o caso B (seção 1.4) no terminal |
| **3. Ação e HITL** | Qui 10, Sex 11, Seg 14/dez | `gerar_reclamacao` (modelo de texto, sanitização) e testes de segurança (path traversal, argumentos inválidos) | HITL na UI (aprovar, editar, rejeitar) | Nenhum arquivo gravado sem confirmação |
| **4. Memória e trace** | Sex 11, Seg 14, Ter 15/dez | Implementar S2 (RAG reforçado) | `memory.py` (janela por turnos + ficha), `tracing.py`, painel da trajetória | Trajetória visível na UI e em arquivo |
| **5. Avaliação** | Ter 15 – Qui 17/dez | Script de avaliação; rodar S1, S2, S3; tabela de métricas | Revisão cega; corrigir falhas; ajustar prompts | Tabela de métricas pronta |
| **Congelamento** | **Qui 17/dez, fim do dia** | Sem novas funcionalidades | Somente correções | Código congelado |
| **6. Entrega** | Sex 18/dez | README final (ferramentas e avaliação); revisar `.gitignore`, histórico do Git e dados fictícios | README (arquitetura, memória, diagramas); **gravar o vídeo (manhã)** | Checklist da seção 12 completo |
| **Ensaio** | Sex 18/dez (tarde) | Ensaio cronometrado com plano B | Idem | Demo fluida |
| **Reserva** | Sáb 19 – Dom 20/dez | *Nenhuma tarefa planejada*; só emergências | Idem | |
| **Apresentação** | **Seg 21/dez** | Demo ao vivo | Demo ao vivo | |

**Marcos:** 08/dez (núcleo pronto) · 10/dez (laço ponta a ponta) · 14/dez (HITL e ação na UI) · 17/dez (congelamento).

**Corte de escopo:** `registrar_caso` e memória entre sessões estão **fora do projeto desde já** (seção 13). Se uma fase atrasar mais de 1 dia, cortar nesta ordem: (1) cenários de 15 para 12; (2) S2 (RAG reforçado), registrando a limitação no README; (3) edição no HITL, mantendo apenas aprovar/rejeitar. **Não cortar** HITL, rastreabilidade nem a avaliação comparativa.

---

## 11. Riscos e mitigação

| Risco | Impacto | Mitigação |
|---|---|---|
| Interrupção/retomada do HITL no Streamlit (o script reexecuta a cada interação) | Alto | Protótipo cedo (fase 1b); `thread_id` e estado pendente no `session_state` |
| Tool calling instável em modelo pequeno | Alto | Modelo ≥ 7B ou em nuvem; temperatura baixa; testar na fase 0 |
| Latência/custo do agente com várias chamadas | Alto | Provedor em nuvem para avaliação e demo; limite de passos; medir tokens |
| Contagem de prazos errada (datas de compra × recebimento) | Alto | Campos separados de data; premissas explícitas na saída; testes de limite; conferência no PDF |
| Classificação errada (vício × fato do produto) | Alto | Regras em código sobre campos estruturados; enum fechado; cenários dedicados |
| Agente responde sem chamar `buscar_cdc` | Médio | Regra no prompt + `needs_review` + registro no relatório |
| Agente não superar S1/S2 | Médio | Reportar com neutralidade; o resultado honesto ainda é entregável |
| Corte da janela de memória quebra pares chamada/resultado | Médio | Corte por turnos completos; teste dedicado |
| Citações quebradas com várias buscas | Médio | Registro de fontes com ids estáveis |
| Provedor indisponível na demo | Alto | Caso preparado e trace gravado como plano B; segundo provedor configurado |
| Trilhas obrigatórias não cobertas | Médio | Confirmar com o professor (P1) |
| Atraso de uma das pessoas | Médio | Contratos no início; revisão cruzada; cortes já definidos |
| Vazamento de chave | Alto | `.env` no `.gitignore`; conferir o histórico do Git antes de entregar |
| Erro jurídico no README ou nos prazos | Médio | Conferir cada artigo no PDF indexado; manter o aviso de ferramenta educacional |

---

## 12. Entregáveis e checklist final

**Repositório com README contendo:**
- [ ] problema e motivação (incluindo o baseline refeito com o LLM fixo);
- [ ] diagrama da arquitetura e do laço do agente (estender o `diagramas.md`);
- [ ] descrição de cada ferramenta;
- [ ] estratégia de memória com justificativa;
- [ ] resultados da avaliação (S1 × S2 × S3, com custo);
- [ ] link ou arquivo do vídeo;
- [ ] instruções de execução.

**Vídeo** (roteiro sugerido):
1. caso completo com prazo dentro do limite (mostrando antes e depois);
2. caso com prazo vencido;
3. caso incompleto, em que o agente pergunta o que falta;
4. pergunta simples que só precisa de busca (controle);
5. pergunta fora de escopo (abstenção);
6. rejeição da confirmação humana.

**Apresentação:** demonstração ao vivo, com um caso preparado como plano B.

**Checklist R1–R4:**
- [ ] 3 ou mais ferramentas próprias com schema, 1 ou mais que age
- [ ] Trajetórias distintas demonstradas (LLM decide a ordem)
- [ ] Memória declarada e justificada
- [ ] RAG como ferramenta do agente
- [ ] Trajetória com chamadas, argumentos, resultados e nº de passos, na UI e em arquivo
- [ ] Limite de iterações
- [ ] Validação de argumentos
- [ ] Sem `eval`
- [ ] Confirmação humana antes de toda ação com efeito
- [ ] Executável no EC2 ou na máquina da equipe, interface web, sem Colab
- [ ] Chaves apenas em `.env` (no `.gitignore`), dados fictícios
- [ ] Pendências P1–P5 resolvidas e registradas

---

## 13. Fora do escopo (decidido)

- `registrar_caso` (SQLite) e memória de longo prazo entre sessões.
- Trilhas de MCP e Google ADK, **a menos que o professor confirme que são exigidas** (P1).
- Multiagente.
- Envio real de e-mails ou integração com o consumidor.gov.br: o rascunho é só um arquivo local.

---

## 14. Rotina da dupla

- **Check-in diário** de 10 minutos (o que fiz, o que farei, bloqueios).
- **Revisão cruzada**: nenhum merge sem a outra pessoa olhar.
- **Marcos de verificação:** 08, 10, 14 e 17/dez.
- Registrar decisões e mudanças de escopo neste documento.