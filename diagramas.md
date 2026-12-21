# Diagramas — CDC em Linguagem Simples

---

## 1. Visão geral da arquitetura

Apresenta os principais componentes do sistema, divididos entre ingestão da legislação, consulta e avaliação.

```mermaid
flowchart LR
    subgraph ING["Ingestão"]
        PDF["PDF do CDC"] --> EXT["Extração e validação"]
        EXT --> CHK["Chunking legal"]
        CHK --> IDX["Indexação"]
        IDX --> DB[("ChromaDB")]
    end

    subgraph QRY["Consulta"]
        USER["Usuário"] --> APP["Interface Streamlit"]
        APP --> RET["Recuperação de trechos"]
        RET --> LLM["Modelo de linguagem"]
        LLM --> RESP["Resposta com referências"]
    end

    DB --> RET
    MAN["Índice ativo"] -.-> RET

    EVAL["Avaliação"] -.-> RET
```

---

## 2. Pipeline de ingestão

Demonstra como o documento PDF é processado, validado e transformado em uma base de conhecimento para consultas.

```mermaid
flowchart TD
    A["PDF enviado"] --> B{"PDF legível?"}

    B -- Não --> X["Interromper ingestão"]
    B -- Sim --> C["Extrair texto das páginas"]

    C --> D{"Lei 8.078 identificada?"}

    D -- Sim --> E["Extrair artigos"]
    D -- Não --> F{"Usuário confirmou que o PDF contém apenas o CDC?"}

    F -- Não --> X
    F -- Sim --> E

    E --> G{"Estrutura dos artigos consistente?"}

    G -- Não --> Y["Reportar problemas e interromper"]

    G -- Sim --> H{"Possui arts. 54-A e 104-A?"}

    H -- Não --> I["Marcar como possivelmente desatualizada"]
    H -- Sim --> J["Preparar chunks"]

    I --> J
    J --> K["Indexar no ChromaDB"]
    K --> L["Base pronta para consultas"]
```

---

## 3. Fluxo de uma pergunta

Apresenta o caminho percorrido por uma pergunta do usuário até a geração de uma resposta fundamentada nos trechos recuperados.

```mermaid
sequenceDiagram
    actor U as Usuário
    participant A as Aplicação
    participant R as Recuperação
    participant L as Módulo LLM
    participant M as Modelo

    U->>A: Envia uma pergunta
    A->>R: Contextualiza e busca trechos

    Note over R: Busca vetorial, BM25 e lookup

    R-->>A: Trechos recuperados

    alt Nenhum trecho adequado
        A-->>U: Informa que não encontrou fontes suficientes
    else Existem trechos
        A->>L: Envia pergunta e fontes
        L->>M: Solicita geração da resposta
        M-->>L: Resposta com IDs das fontes
        L->>L: Finaliza e verifica citações
        L-->>A: Resposta e referências
        A-->>U: Exibe resposta e fontes
    end
```

---

## 4. Verificação de citações

Demonstra como o sistema verifica as referências utilizadas pelo modelo antes de apresentar a resposta ao usuário.

```mermaid
flowchart TD
    A["Resposta gerada pelo modelo"] --> B["Validar citações e referências"]

    B --> C{"Referências correspondem às fontes recuperadas?"}

    C -- Sim --> D["Converter IDs em referências oficiais"]

    C -- Não --> E["Remover ou sinalizar referências inválidas"]

    D --> F["Gerar relatório de validação"]
    E --> F

    F --> G{"Existem problemas que exigem revisão?"}

    G -- Sim --> H["Exibir aviso de revisão"]
    G -- Não --> I["Exibir resposta normalmente"]
```

---

## 5. Arquitetura do Agente (2ª Unidade)

Mostra como o RAG da 1ª Unidade passa a atuar como a ferramenta `buscar_cdc` dentro do agente LangChain, ao lado de extração estruturada de fatos, cálculo determinístico de prazos, geração de reclamação com HITL, memória e rastreabilidade.

```mermaid
flowchart LR
    USER["Usuário"] --> UI["Interface Streamlit (app_agent.py)"]
    UI --> RUNNER["AgentSessionRunner (agent/build.py)"]

    subgraph MEM["Memória de Curto Prazo (R2)"]
        WIN["Janela por turnos completos"]
        SHEET["Ficha estruturada do caso"]
    end

    subgraph CORE["Orquestração LangChain (create_agent)"]
        LLM["ChatModel (Ollama / OpenAI / Anthropic)"]
        LIM["ModelCallLimitMiddleware (limite de passos)"]
        HITL["HumanInTheLoopMiddleware (pausa / aprovação)"]
    end

    subgraph TOOLS["Ferramentas com Schema Pydantic (R1)"]
        T1["buscar_cdc (Retriever + SourceRegistry S#)"]
        T2["extrair_fatos_caso (regras + fatos faltantes)"]
        T3["calcular_prazo (datetime, sem eval)"]
        T4["gerar_reclamacao (escrita sanitizada)"]
    end

    DB[("ChromaDB (CDC 2026)")] --> T1
    RUNNER <--> MEM
    RUNNER --> CORE
    CORE --> T1
    CORE --> T2
    CORE --> T3
    HITL -->|"somente após approve / edit"| T4
    T4 --> OUT["data/outputs/*.md"]

    T1 --> REG["SourceRegistry (S# estáveis)"]
    REG --> FIN["finalize_answer + needs_review"]
    RUNNER --> TRACE["data/traces/*.jsonl (R3)"]
    FIN --> UI
    TRACE --> UI
```

---

## 6. Laço do Agente e Confirmação Humana (HITL)

Detalha as trajetórias escolhidas dinamicamente pelo LLM (caso completo, caso incompleto, pergunta geral e fora de escopo), a proteção por limite de iterações e a interrupção antes de gravar qualquer arquivo no disco.

```mermaid
flowchart TD
    IN["Mensagem do usuário"] --> TRIM["Cortar janela por turnos + injetar ficha no prompt"]
    TRIM --> MODEL["Chamada ao LLM"]

    MODEL --> LIM{"Excedeu limite de iterações?"}
    LIM -- Sim --> STOP["Interromper com aviso e gravar trace JSONL"]
    LIM -- Não --> DEC{"Qual decisão do LLM?"}

    DEC -- "Fora de escopo" --> ABS["Abstenção (0 ferramentas)"]
    DEC -- "Pergunta geral" --> B1["buscar_cdc"]
    DEC -- "Caso concreto" --> EXT["extrair_fatos_caso (mescla ficha)"]

    EXT --> MISS{"Existem fatos faltantes?"}
    MISS -- Sim --> ASK["Perguntar fatos faltantes ao usuário"]
    MISS -- Não --> B2["buscar_cdc (1 ou mais buscas)"]

    B2 --> PRAZO["calcular_prazo (determinístico)"]
    PRAZO --> NEED_DOC{"Usuário pediu rascunho?"}
    NEED_DOC -- Não --> FINAL["finalize_answer (resolve S# e audita citações)"]
    NEED_DOC -- Sim --> PAUSE["HITL pausa antes de gerar_reclamacao"]

    PAUSE --> HUMAN{"Decisão humana na UI"}
    HUMAN -- "Aprovar" --> WRITE["Executar gerar_reclamacao em data/outputs/"]
    HUMAN -- "Editar" --> VALID{"ReclamacaoInput válido?"}
    VALID -- Não --> PAUSE
    VALID -- Sim --> WRITE
    HUMAN -- "Rejeitar" --> REJ["Nenhum arquivo gravado; informar recusa ao LLM"]

    B1 --> FINAL
    WRITE --> FINAL
    REJ --> FINAL
    ASK --> LOG["Gravar data/traces/*.jsonl e exibir trajetória + fontes"]
    ABS --> LOG
    FINAL --> LOG
```

---
