# Diagramas — Sistema Atual (CDC RAG + Agente LangChain)

### Como era o sistema antigo (1ª Unidade)
A aplicação era um **assistente RAG de passagem única** (`app.py`): o usuário fazia uma pergunta sobre o Código de Defesa do Consumidor, o sistema fazia uma única busca no ChromaDB (vetorial + BM25 + lookup), enviava os trechos ao LLM e devolvia uma explicação com citações auditadas (`finalize_answer`). Ele apenas respondia perguntas — não identificava fatos faltantes em casos concretos, não calculava prazos em código, não tinha fluxo de decisão multi-etapa e não executava ações no ambiente.

### Como é o sistema atual (2ª Unidade)
O sistema evoluiu para um **Agente de Direitos do Consumidor** (`app_agent.py` + `agent/`) construído com `create_agent` do LangChain, preservando o RAG da 1ª Unidade como uma ferramenta de consulta (`buscar_cdc`). Agora o LLM decide quais ferramentas acionar e em qual ordem — extraindo e mesclando fatos em uma ficha estruturada (`extrair_fatos_caso`), perguntando o que falta antes de concluir, calculando prazos de forma determinística (`calcular_prazo`) e gerando rascunhos de reclamação em Markdown (`gerar_reclamacao`) somente após **confirmação humana (HITL)**. O sistema também conta com memória por turnos completos + ficha do caso, rastreabilidade em logs JSONL e na UI, limite de iterações, validações Pydantic e um pipeline de avaliação comparativa (`S1 × S2 × S3`).

---

## 1. Visão geral da arquitetura completa

Apresenta os quatro blocos do sistema atual: **Ingestão**, **Interfaces Web**, **Núcleo do Agente (2ª Unidade)** e **Avaliação Sistemática**, todos compartilhando a mesma base vetorial/BM25 no ChromaDB e a mesma camada de provedores de LLM.

```mermaid
flowchart LR
    subgraph ING["1. Ingestão da Legislação"]
        PDF["PDF oficial do CDC"] --> EXT["extract.py (isolamento Lei 8.078)"]
        EXT --> CHK["chunking.py (estrutura jurídica)"]
        CHK --> IDX["indexing.py (índice versionado)"]
        IDX --> DB[("ChromaDB + active_index.json")]
    end

    subgraph UI["2. Interfaces Streamlit"]
        USER["Usuário"] --> APP1["app.py (Ingestão + RAG + memory.py)"]
        USER --> APP2["app_agent.py (Agente + HITL + Trajetória)"]
    end

    subgraph AGENT["3. Núcleo do Agente (agent/)"]
        RUN["AgentSessionRunner (build.py)"]
        MEM["Memória R2: Janela por turnos + CaseSheetStore (memory.py)"]
        CORE["create_agent + Middlewares (Limite + HITL)"]
        TOOLS["4 Ferramentas Pydantic (schemas.py + tools.py)"]
        REG["SourceRegistry persistente por sessão (S#)"]
        FIN["llm.finalize_answer + needs_review"]
        TRC["tracing.py (R3)"]
    end

    subgraph ART["4. Artefatos Locais"]
        OUT["data/outputs/*.md (rascunhos confirmados)"]
        LOGS["data/traces/*.jsonl (trajetórias)"]
    end

    subgraph EVAL["5. Avaliação Comparativa (eval_agent/)"]
        RUNEVAL["run_eval.py (S1 x S2 x S3)"]
        BLIND["score_blind_review.py (revisão cega)"]
    end

    DB --> APP1
    DB --> TOOLS
    DB --> RUNEVAL

    APP2 <--> RUN
    RUN <--> MEM
    RUN --> CORE
    CORE <--> TOOLS
    TOOLS --> REG
    REG --> FIN
    FIN --> APP2
    TOOLS -->|"somente após aprovação humana"| OUT
    RUN --> TRC
    TRC --> LOGS
    TRC --> APP2

    RUN -.-> RUNEVAL
    RUNEVAL --> BLIND
```

---

## 2. Pipeline de ingestão e auditoria do PDF

Mostra como o PDF enviado em `app.py` é validado estruturalmente antes de atualizar o índice ativo consultado tanto pelo RAG quanto pela ferramenta `buscar_cdc` do agente.

```mermaid
flowchart TD
    A["PDF enviado (até 100 MB)"] --> B{"Texto selecionável e legível?"}
    B -- Não --> X["Interromper ingestão"]
    B -- Sim --> C["Extrair páginas preservando numeração física"]

    C --> D{"Intervalo formal da Lei 8.078 detectado?"}
    D -- Sim --> E["Isolar páginas da Lei 8.078 e extrair dispositivos"]
    D -- Não --> F{"Usuário confirmou PDF exclusivo do CDC?"}
    F -- Não --> X
    F -- Sim --> E

    E --> G{"Auditoria sem lacunas 1..119, duplicados ou fora de ordem?"}
    G -- Não --> Y["Reportar inconsistências e preservar índice anterior"]
    G -- Sim --> H{"Contém arts. 54-A e 104-A (Lei 14.181/2021)?"}

    H -- Não --> I["Marcar possibly_outdated = true"]
    H -- Sim --> J["Criar chunks jurídicos com offsets"]
    I --> J

    J --> K["Gerar embeddings E5 e gravar nova coleção ChromaDB"]
    K --> L["Atualizar data/chroma_db/active_index.json atomicamente"]
```

---

## 3. Laço de decisão do Agente e trajetórias dinâmicas (R1 + R4)

Mostra como o LLM decide autonomamente quais ferramentas acionar e em que ordem, respeitando o limite de iterações (`ModelCallLimitMiddleware` + `recursion_limit`) e a confirmação humana antes de qualquer escrita em disco.

```mermaid
flowchart TD
    IN["Mensagem do usuário em app_agent.py"] --> PREP["wrap_model_call: cortar janela por turnos + injetar ficha e data de referência"]
    PREP --> LLM["Chamada ao ChatModel (Ollama / OpenAI / Anthropic)"]

    LLM --> LIM{"Atingiu max_iterations ou recursion_limit?"}
    LIM -- Sim --> STOP["Status: iteration_limit + aviso seguro + gravar trace JSONL"]
    LIM -- Não --> DEC{"Qual caminho o LLM escolheu?"}

    DEC -- "Fora de escopo" --> ABS["Abstenção com 0 ferramentas jurídicas"]
    DEC -- "Pergunta conceitual geral" --> B1["buscar_cdc (RAG agêntico)"]
    DEC -- "Caso concreto" --> EXT["extrair_fatos_caso (mescla ficha + regras)"]

    EXT --> MISS{"Existem fatos faltantes?"}
    MISS -- Sim --> ASK["Encerrar turno perguntando os fatos faltantes ao usuário"]
    MISS -- Não --> B2["buscar_cdc (1 ou mais buscas reformuladas)"]

    B2 --> PRAZO["calcular_prazo (determinístico com datetime)"]
    PRAZO --> DOC{"Usuário pediu rascunho de reclamação?"}
    DOC -- Não --> FIN["finalize_answer sobre SourceRegistry da sessão"]
    DOC -- Sim --> HITL["HumanInTheLoopMiddleware pausa antes de gerar_reclamacao"]

    HITL --> HDEC{"Decisão humana na interface"}
    HDEC -- "Aprovar" --> WRITE["Executar gerar_reclamacao em data/outputs/"]
    HDEC -- "Editar" --> VAL{"ReclamacaoInput válido?"}
    VAL -- Não --> HITL
    VAL -- Sim --> WRITE
    HDEC -- "Rejeitar" --> REJ["Nenhum arquivo gravado; informar recusa ao agente"]

    B1 --> FIN
    WRITE --> FIN
    REJ --> FIN

    ABS --> LOG["Gravar data/traces/*.jsonl e exibir resposta, trajetória e fontes"]
    ASK --> LOG
    FIN --> LOG
```

---

## 4. Fluxo sequencial multi-turno com Confirmação Humana (HITL)

Detalha a troca de mensagens entre os componentes durante um atendimento completo — incluindo a pausa do grafo LangGraph (`__interrupt__`), a validação prévia na edição humana e a retomada com `Command(resume=...)`.

```mermaid
sequenceDiagram
    actor U as Usuário
    participant UI as app_agent.py
    participant R as AgentSessionRunner
    participant G as create_agent + Middlewares
    participant T as Ferramentas (agent/tools.py)
    participant S as SourceRegistry + finalize_answer

    U->>UI: Envia relato do caso concreto
    UI->>R: run_turn(user_input)
    R->>G: invoke(HumanMessage, thread_id)

    Note over G: wrap_model_call corta janela por turnos e injeta CaseSheetStore

    G->>T: extrair_fatos_caso(FatosCaso)
    T-->>G: ficha atualizada + classificação + fatos_faltantes

    alt Fatos suficientes para avançar
        G->>T: buscar_cdc(consulta, artigos_citados)
        T->>S: register(hits) com IDs S# estáveis na sessão
        T-->>G: trechos do CDC em JSON como dados
        G->>T: calcular_prazo(PrazoInput)
        T-->>G: data_limite, dias_restantes, status e premissas
    end

    alt LLM solicita gerar_reclamacao
        G-->>R: __interrupt__ (status = awaiting_approval)
        R-->>UI: Exibe formulário HITL (Aprovar / Editar / Rejeitar)
        U->>UI: Escolhe decisão humana
        UI->>R: resume_hitl(decision, edited_args)
        Note over R: Se edit, valida ReclamacaoInput antes de retomar
        R->>G: invoke(Command(resume=decision), thread_id)
        opt Aprovado ou Editado
            G->>T: gerar_reclamacao(ReclamacaoInput)
            T-->>G: arquivo .md gravado em data/outputs/
        end
    end

    G-->>R: Resposta final do modelo (com IDs de fonte S1, S2)
    R->>S: finalize_answer(raw_answer, source_registry.hits)
    S-->>R: texto com referências oficiais + citation_report
    R-->>UI: AgentRunResult (resposta, fontes, ficha, trace_ui)
    UI-->>U: Exibe resposta, aviso de revisão, trajetória e download
```

---

## 5. Memória de curto prazo e estabilidade de citações entre turnos (R2)

Mostra como a memória funciona nos dois modos do projeto e como o registro de fontes (`SourceRegistry`) garante que `[S1]` de um turno anterior nunca aponte para outro artigo em turnos seguintes.

```mermaid
flowchart TD
    subgraph RAG_MEM["Modo RAG da 1ª Unidade (app.py + memory.py)"]
        H1["Histórico do chat na sessão"] --> STRAT{"Estratégia declarada"}
        STRAT -- "sliding_window (padrão)" --> W1["Mantém últimos N turnos"]
        STRAT -- "summary" --> W2["Resumo determinístico + últimos N turnos"]
        STRAT -- "full" --> W3["Mantém histórico completo"]
    end

    subgraph AG_MEM["Modo Agente da 2ª Unidade (agent/memory.py + agent/build.py)"]
        H2["Mensagens do checkpointer (InMemorySaver)"] --> GRP["group_messages_into_turns"]
        GRP --> TRIM["trim_messages_by_turns (max_messages)"]
        TRIM --> PAIR["validate_tool_call_pairing (nunca separa tool_call de ToolMessage)"]

        SHEET["CaseSheetStore (mescla campos não nulos)"] --> SYS["Prompt de sistema dinâmico a cada chamada"]
        PAIR --> LLM2["Contexto enviado ao ChatModel"]
        SYS --> LLM2
    end

    subgraph CIT["Estabilidade de Citações Multi-turno"]
        T1["Turno 1: buscar_cdc registra S1, S2"] --> REG["SourceRegistry mantido durante toda a sessão"]
        T2["Turno 2: buscar_cdc deduplica S1/S2 e registra S3"] --> REG
        REG --> FIN2["finalize_answer converte S# para Art. X, p. Y e gera needs_review"]
        RST["reset_session()"] -.->|"limpa thread_id, ficha e SourceRegistry"| REG
    end
```

---

## 6. Regras determinísticas das ferramentas jurídicas

Detalha a lógica em código (sem LLM aninhado e sem `eval`) aplicada em `extrair_fatos_caso` (classificação jurídica e detecção de fatos faltantes) e em `calcular_prazo` (aritmética com `datetime` e tratamento de decadência obstada).

```mermaid
flowchart TD
    subgraph CLS["Classificação determinística em extrair_fatos_caso"]
        F["FatosCaso validado por Pydantic"] --> C1{"Dano à saúde ou segurança?"}
        C1 -- Sim --> R1["fato_do_produto (Arts. 12/14, 27)"]
        C1 -- Não --> C2{"Relato de negativação / SPC / Serasa?"}
        C2 -- Sim --> R2["negativacao (Art. 43)"]
        C2 -- Não --> C3{"Relato de cobrança indevida?"}
        C3 -- Sim --> R3["cobranca_indevida (Art. 42)"]
        C3 -- Não --> NEG["Remove negações de defeito (ex.: não tem defeito, sem vício)"]
        NEG --> C4{"Há defeito/vício remanescente?"}
        C4 -- Sim --> R4["vicio (Arts. 18/20, 26 + 49 se fora do estabelecimento)"]
        C4 -- Não --> C5{"Desistência/arrependimento fora da loja?"}
        C5 -- Sim --> R5["arrependimento (Art. 49)"]
        C5 -- Não --> R6["outro (ou vicio se sem dano com problema relatado)"]
    end

    subgraph PRZ["Cálculo determinístico em calcular_prazo"]
        P["PrazoInput (datas reais, não futuras, cronologia válida)"] --> REG{"Regra legal"}
        REG -- "Art. 49" --> D49["7 dias da entrega ou compra"]
        REG -- "Art. 26 I / II" --> D26["30 dias (não durável) ou 90 dias (durável)"]
        REG -- "Art. 18 § 1º" --> D18["30 dias da reclamação ao fornecedor"]
        REG -- "Art. 27 / Art. 43 § 1º" --> D5A["5 anos (trata 29/02 em ano não bissexto)"]

        D26 --> OB{"reclamacao_pendente_sem_resposta e data_contato_previo <= data_limite?"}
        OB -- Sim --> ST_OB["status = decadencia_obstada (dentro_do_prazo = true, dias_atraso = 0)"]
        OB -- Não --> CMP["Comparar data_limite com data_referencia"]

        D49 --> CMP
        D18 --> CMP
        D5A --> CMP
        CMP --> ST_CMP["status = dentro_do_prazo / vence_hoje / vencido"]
    end
```

---

## 7. Rastreabilidade (R3) e camadas de segurança (R4)

Resume todas as barreiras de segurança aplicadas nas entradas, chamadas de rede, loop do agente e escrita em disco, junto com o fluxo de observabilidade.

```mermaid
flowchart LR
    subgraph SEC["Camadas de Segurança (R4)"]
        S1["validate_base_url (mitigação SSRF)"]
        S2["Pydantic extra=forbid + enums fechados + datas reais"]
        S3["Sem eval (cálculos apenas com datetime)"]
        S4["ModelCallLimitMiddleware + recursion_limit"]
        S5["HumanInTheLoopMiddleware (aprovar / editar / rejeitar)"]
        S6["sanitize_output_filename + restrição a data/outputs/"]
        S7["Dados nunca tratados como instruções + auditoria finalize_answer"]
        S8["Chaves apenas em .env (.gitignore) + dados fictícios"]
    end

    subgraph OBS["Rastreabilidade (R3)"]
        M1["wrap_model_call: latência, tokens, ferramentas planejadas"]
        M2["wrap_tool_call: argumentos completos, resultado truncado com tamanho original"]
        M3["Eventos HITL: hitl_interrupt e hitl_decision"]
        M1 --> TRACE["RunTrace (agent/tracing.py)"]
        M2 --> TRACE
        M3 --> TRACE
        TRACE --> JSONL["data/traces/run_*.jsonl (run_start + steps + run_summary)"]
        TRACE --> EXP["st.expander Trajetória do agente na UI"]
    end

    SEC -.->|"protege execução"| OBS
```

---

## 8. Pipeline de avaliação comparativa (S1 × S2 × S3) e revisão cega

Mostra como `eval_agent/run_eval.py` compara os três sistemas em condições controladas (mesmo LLM, mesma temperatura e mesmo índice), captura falhas por cenário sem derrubar a execução e alimenta a revisão cega pela dupla.

```mermaid
flowchart LR
    CEN["eval_agent/cenarios.csv (15 cenários em 4 grupos)"] --> EVAL["eval_agent/run_eval.py (try/except por cenário)"]
    IDX[("ChromaDB ativo (CDC 2026)")] --> EVAL
    LLM["LLM fixo + mesma temperatura"] --> EVAL

    EVAL --> S1["S1: RAG simples (top_k=3 + tokens)"]
    EVAL --> S2["S2: RAG reforçado (reformulação LLM + top_k=6 + tokens)"]
    EVAL --> S3["S3: Agente CDC isolado (traces + HITL em dir temporário)"]

    S1 --> MET["Métricas automáticas (Hit/Recall excl. incompletos, citações válidas em completed, abstenção, fatos perguntados, argumentos, 0 ações sem confirmação, custo)"]
    S2 --> MET
    S3 --> MET

    MET --> RAW["eval_agent/results_raw.json"]
    MET --> SUM["eval_agent/summary.md"]
    MET --> BASE["eval_agent/baseline_rag.md (atualiza seção 5 do caso I01)"]
    MET --> BSH["eval_agent/blind_review_sheet.csv + blind_review_key.json"]

    BSH --> REV["Avaliadores A e B (rubrica 0 / 1 / 2 sem saber o sistema)"]
    REV --> SCORE["eval_agent/score_blind_review.py"]
    SCORE --> BSUM["eval_agent/blind_review_summary.md"]
```
