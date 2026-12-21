"""Interface Streamlit do Agente de Direitos do Consumidor (CDC — TEIA 2ª Unidade)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from agent.build import (
    DEFAULT_MAX_ITERATIONS,
    AgentRunResult,
    AgentSessionRunner,
    create_chat_model,
)
from agent.memory import (
    DEFAULT_AGENT_WINDOW_MESSAGES,
    MEMORY_STRATEGY_JUSTIFICATION,
    MEMORY_STRATEGY_LABEL,
)
from agent.schemas import ClassificacaoCaso
from indexing import DEFAULT_CHROMA_DIR, load_active_manifest
from llm import get_model_presets
from retrieval import Retriever

APP_TITLE = "Agente CDC — Direitos do Consumidor"
LOCK_ENDPOINTS = os.getenv("LLM_LOCK_ENDPOINTS", "0") == "1"

st.set_page_config(page_title=APP_TITLE, page_icon="⚖️", layout="wide")


@st.cache_resource(show_spinner="Carregando modelo de embeddings...")
def load_embedding_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner="Carregando recuperador do CDC...")
def load_retriever(chroma_path: str, collection_name: str, model_name: str):
    import chromadb

    client = chromadb.PersistentClient(path=chroma_path)
    collection = client.get_collection(collection_name)
    model = load_embedding_model(model_name)
    return Retriever(collection, model, reranker=None)


def format_reference(metadata: dict[str, Any]) -> str:
    locator = metadata.get("locator") or metadata.get("article") or "Dispositivo não identificado"
    start = metadata.get("page_start", "?")
    end = metadata.get("page_end", start)
    page = f"p. {start}" if start == end else f"pp. {start}–{end}"
    return f"{locator} · {page}"


def extract_written_file_info(trace_ui: dict[str, Any]) -> dict[str, Any] | None:
    """Identifica se `gerar_reclamacao` gravou um arquivo nesta execução."""
    for step in reversed(trace_ui.get("steps") or []):
        if step.get("kind") == "tool_call" and step.get("tool_name") == "gerar_reclamacao" and step.get("status") == "ok":
            raw = step.get("result") or ""
            try:
                parsed = json.loads(raw)
                if parsed.get("ok") and parsed.get("caminho"):
                    return parsed
            except Exception:
                return None
    return None


def render_sources(sources: list[dict[str, Any]]) -> None:
    with st.expander(f"📚 Fontes recuperadas ({len(sources)})", expanded=False):
        if not sources:
            st.caption("Nenhuma fonte do CDC foi recuperada nesta execução.")
            return
        for i, hit in enumerate(sources, start=1):
            meta = hit.get("metadata", {}) or {}
            st.markdown(f"**S{i} · {format_reference(meta)}**")
            st.caption(
                f"Status: {meta.get('status', 'desconhecido')} · "
                f"Fonte: {meta.get('source', 'não identificada')} · "
                f"Versão: {meta.get('source_version', 'não informada')} · "
                f"Origem: {hit.get('origin', 'recuperação')}"
            )
            st.write(hit.get("text", ""))
            if i < len(sources):
                st.divider()


def render_trajectory(trace_ui: dict[str, Any]) -> None:
    total_steps = trace_ui.get("total_steps", 0)
    tool_count = trace_ui.get("tool_calls_count", 0)
    seq = trace_ui.get("tools_sequence") or []
    seq_label = " → ".join(seq) if seq else "nenhuma ferramenta"
    with st.expander(
        f"🧭 Trajetória do agente ({total_steps} passos · {tool_count} ferramentas: {seq_label})",
        expanded=False,
    ):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Passos", total_steps)
        c2.metric("Ferramentas", tool_count)
        c3.metric("Latência", f"{trace_ui.get('total_latency_ms', 0):.0f} ms")
        c4.metric("Tokens", trace_ui.get("total_tokens", 0) or "—")

        if trace_ui.get("trace_file"):
            st.caption(f"Log JSONL salvo em: `{trace_ui['trace_file']}`")

        for step in trace_ui.get("steps") or []:
            kind = step.get("kind", "")
            idx = step.get("step", "?")
            lat = step.get("latency_ms", 0)
            status = step.get("status", "ok")
            if kind == "tool_call":
                header = f"**Passo {idx} · Ferramenta `{step.get('tool_name')}`** ({lat:.0f} ms · {status})"
            elif kind == "model_call":
                tok = step.get("total_tokens")
                tok_str = f" · {tok} tokens" if tok else ""
                header = f"**Passo {idx} · Chamada ao modelo** ({lat:.0f} ms{tok_str})"
            elif kind == "hitl_interrupt":
                header = f"**Passo {idx} · Pausa HITL (`{step.get('tool_name')}`)**"
            else:
                header = f"**Passo {idx} · Decisão humana (`{status}`)**"

            st.markdown(header)
            if step.get("args") is not None:
                st.caption("Argumentos:")
                st.json(step["args"])
            if step.get("result"):
                trunc_info = (
                    f" *(truncado de {step.get('result_original_length')} caracteres)*"
                    if step.get("result_truncated")
                    else ""
                )
                st.caption(f"Resultado{trunc_info}:")
                st.code(str(step["result"]), language="json" if str(step["result"]).lstrip().startswith("{") else None)
            st.divider()


def render_written_draft_download(file_info: dict[str, Any], key_suffix: str) -> None:
    path = Path(str(file_info.get("caminho", "")))
    if path.exists() and path.is_file():
        content = path.read_text(encoding="utf-8")
        st.success(f"Rascunho gravado após confirmação humana: `{file_info.get('arquivo')}`")
        st.download_button(
            f"Baixar {file_info.get('arquivo')}",
            data=content.encode("utf-8"),
            file_name=str(file_info.get("arquivo", "reclamacao.md")),
            mime="text/markdown",
            key=f"dl_{key_suffix}",
        )


def render_chat_history() -> None:
    for idx, msg in enumerate(st.session_state.get("agent_chat_history", [])):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("warning"):
                st.warning(msg["warning"])
            if msg.get("written_file"):
                render_written_draft_download(msg["written_file"], key_suffix=f"hist_{idx}")
            if msg["role"] == "assistant":
                if msg.get("sources"):
                    render_sources(msg["sources"])
                if msg.get("trace_ui"):
                    render_trajectory(msg["trace_ui"])


def append_run_result(res: AgentRunResult) -> None:
    written = extract_written_file_info(res.trace_ui) if res.trace_ui else None
    st.session_state["agent_chat_history"].append(
        {
            "role": "assistant",
            "content": res.answer,
            "warning": res.warning,
            "sources": res.sources,
            "trace_ui": res.trace_ui,
            "written_file": written,
        }
    )
    st.session_state["last_memory_snapshot"] = res.memory_snapshot
    st.session_state["last_case_sheet"] = res.case_sheet
    st.session_state["pending_interrupt"] = res.pending_interrupt


# --------------------------------------------------------------------------- Cabeçalho
st.title(APP_TITLE)
st.write(
    "Descreva um caso concreto de consumo ou tire dúvidas sobre o Código de Defesa do Consumidor. "
    "O agente registra fatos, identifica o que falta, consulta o CDC, calcula prazos em código e, "
    "mediante sua confirmação, gera um rascunho de reclamação."
)
st.caption(
    "Ferramenta educacional (TEIA — 2ª Unidade). Use apenas dados fictícios. "
    "Não substitui orientação jurídica profissional, Procon ou Defensoria Pública."
)

# --------------------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("Configurações do Agente")

    st.subheader("Modelo de linguagem")
    model_presets = get_model_presets()
    preset_ids = list(model_presets)
    preset_labels = {key: value["label"] for key, value in model_presets.items()}
    has_pending = st.session_state.get("pending_interrupt") is not None

    selected_preset = st.selectbox(
        "Perfil predefinido",
        options=preset_ids,
        format_func=lambda key: preset_labels[key],
        index=0,
        disabled=has_pending,
        help="Bloqueado enquanto houver confirmação humana pendente." if has_pending else None,
    )
    selected_config = model_presets[selected_preset]
    provider = selected_config["provider"]

    base_url_input = st.text_input(
        "URL base",
        value=selected_config["base_url"],
        key=f"agent_base_url_{selected_preset}",
        disabled=LOCK_ENDPOINTS or has_pending,
    ).strip()
    base_url = selected_config["base_url"] if LOCK_ENDPOINTS else base_url_input

    llm_model = st.text_input(
        "Identificador do modelo",
        value=selected_config["model"],
        key=f"agent_model_{selected_preset}",
        disabled=has_pending,
    ).strip()

    api_key = ""
    api_key_env = selected_config.get("api_key_env", "")
    if api_key_env:
        env_key = selected_config.get("api_key", "")
        typed_key = st.text_input(
            "Chave da API",
            value="",
            type="password",
            key=f"agent_api_key_{selected_preset}",
            placeholder=f"Usando {api_key_env} do ambiente" if env_key else "Cole sua chave",
            disabled=has_pending,
        )
        api_key = typed_key.strip() or env_key

    temperature = st.slider(
        "Temperatura",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        disabled=has_pending,
        help="Recomendado 0.0–0.2 para tool calling consistente.",
    )
    max_tokens = st.number_input(
        "Limite de tokens",
        min_value=400,
        max_value=8000,
        value=2000,
        step=100,
        disabled=has_pending,
    )

    st.divider()
    st.subheader("Recuperação (`buscar_cdc`)")
    search_mode = st.selectbox("Estratégia", ["hybrid", "vector", "bm25"], index=0, disabled=has_pending)
    active_only = st.checkbox("Somente trechos vigentes", value=True, disabled=has_pending)
    glossary_enabled = st.checkbox("Traduzir termos leigos", value=True, disabled=has_pending)
    expand_enabled = st.checkbox("Incluir trechos vizinhos", value=True, disabled=has_pending)
    max_distance_value = st.number_input(
        "Limiar de distância para abstenção (0 = desligado)",
        min_value=0.0,
        max_value=2.0,
        step=0.01,
        value=float(os.getenv("MAX_DISTANCE", "0") or 0),
        disabled=has_pending,
    )

    st.divider()
    st.subheader("Memória e Segurança (R2 / R4)")
    max_iterations = st.slider(
        "Limite de iterações por turno",
        min_value=2,
        max_value=15,
        value=DEFAULT_MAX_ITERATIONS,
        disabled=has_pending,
    )
    window_messages = st.slider(
        "Janela de mensagens (corte por turnos)",
        min_value=4,
        max_value=20,
        value=DEFAULT_AGENT_WINDOW_MESSAGES,
        step=2,
        disabled=has_pending,
    )
    st.caption(f"**Estratégia:** {MEMORY_STRATEGY_LABEL}")
    st.caption(MEMORY_STRATEGY_JUSTIFICATION)

    if st.button("Nova conversa / limpar ficha", use_container_width=True):
        existing_runner: AgentSessionRunner | None = st.session_state.get("agent_runner")
        if existing_runner is not None:
            existing_runner.reset_session()
        st.session_state["agent_chat_history"] = []
        st.session_state["pending_interrupt"] = None
        st.session_state["last_case_sheet"] = {}
        st.session_state["last_memory_snapshot"] = {}
        st.rerun()

# --------------------------------------------------------------------------- Manifesto ativo
try:
    manifest = load_active_manifest(DEFAULT_CHROMA_DIR)
except RuntimeError as exc:
    manifest = None
    st.error(f"Manifesto do índice inválido: {exc}. Refaça a indexação em `app.py`.")

if not manifest:
    st.warning(
        "Nenhuma base do CDC está indexada ainda. Execute `streamlit run app.py`, indexe o PDF "
        "atualizado da Lei nº 8.078/1990 e volte para esta página."
    )
    st.stop()

st.success(
    f"Base ativa: {manifest['source_name']} · {manifest['collection_count']} chunks · "
    f"embeddings: {manifest['embedding_model']}"
)
if manifest.get("possibly_outdated"):
    st.warning("A base ativa parece anterior às alterações de 2021. Prefira indexar o PDF atualizado.")

# --------------------------------------------------------------------------- Instanciação do Runner
config_signature = (
    provider,
    llm_model,
    base_url,
    bool(api_key),
    float(temperature),
    int(max_tokens),
    search_mode,
    bool(active_only),
    bool(glossary_enabled),
    bool(expand_enabled),
    float(max_distance_value),
    int(max_iterations),
    int(window_messages),
    manifest["collection_name"],
)

st.session_state.setdefault("agent_chat_history", [])
st.session_state.setdefault("pending_interrupt", None)
st.session_state.setdefault("last_case_sheet", {})
st.session_state.setdefault("last_memory_snapshot", {})

runner: AgentSessionRunner | None = st.session_state.get("agent_runner")
if runner is None or (
    st.session_state.get("agent_config_sig") != config_signature
    and st.session_state.get("pending_interrupt") is None
):
    try:
        retriever = load_retriever(
            str(DEFAULT_CHROMA_DIR),
            manifest["collection_name"],
            manifest["embedding_model"],
        )
        chat_model = create_chat_model(
            provider=provider,
            model=llm_model,
            base_url=base_url,
            api_key=api_key,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
        )
        previous_sheet = runner.case_sheet_store.sheet if runner is not None else None
        runner = AgentSessionRunner(
            chat_model=chat_model,
            retriever=retriever,
            provider=provider,
            model_name=llm_model,
            temperature=float(temperature),
            max_iterations=int(max_iterations),
            window_messages=int(window_messages),
            max_distance=max_distance_value or None,
            search_mode=search_mode,
            only_active=active_only,
            expand=expand_enabled,
            glossary=glossary_enabled,
        )
        if previous_sheet is not None:
            runner.case_sheet_store.update(previous_sheet)
        st.session_state["agent_runner"] = runner
        st.session_state["agent_config_sig"] = config_signature
    except Exception as exc:
        st.error(f"Não foi possível inicializar o agente com o modelo configurado: {exc}")
        st.stop()

# --------------------------------------------------------------------------- Painéis de Ficha & Memória
col_sheet, col_mem = st.columns(2)
with col_sheet:
    case_sheet = st.session_state.get("last_case_sheet") or runner.case_sheet_store.sheet.non_null_fields()
    with st.expander(f"📋 Ficha estruturada do caso ({len(case_sheet)} campos)", expanded=bool(case_sheet)):
        if case_sheet:
            st.json(case_sheet)
        else:
            st.caption("Ainda não há fatos registrados de um caso concreto nesta sessão.")

with col_mem:
    mem_snap = st.session_state.get("last_memory_snapshot") or {}
    with st.expander(f"🧠 Estado da memória (thread `{runner.thread_id}`)", expanded=False):
        if mem_snap:
            m1, m2, m3 = st.columns(3)
            m1.metric("Mensagens", mem_snap.get("total_messages", 0))
            m2.metric("Na janela", mem_snap.get("retained_messages", 0))
            m3.metric("Descartadas", mem_snap.get("dropped_messages", 0))
            st.caption(
                f"Turnos mantidos: {mem_snap.get('turns_retained', 0)}/{mem_snap.get('turns_total', 0)} · "
                f"Pares tool_call íntegros: {'Sim' if mem_snap.get('tool_pairs_valid', True) else 'Não'}"
            )
        else:
            st.caption("Envie uma mensagem para visualizar o estado da janela de turnos e da ficha.")

st.divider()

# --------------------------------------------------------------------------- Histórico do Chat
render_chat_history()

# --------------------------------------------------------------------------- Painel HITL (Aprovar / Editar / Rejeitar)
pending = st.session_state.get("pending_interrupt")
if pending is not None:
    st.warning(
        "⏸️ **Confirmação humana obrigatória (HITL)** — nenhum arquivo foi gravado ainda. "
        f"Ferramenta solicitada: `{pending['tool_name']}`."
    )
    proposed = dict(pending.get("args") or {})
    class_options = [c.value for c in ClassificacaoCaso]
    current_class = str(proposed.get("classificacao") or ClassificacaoCaso.VICIO.value)
    if current_class not in class_options:
        current_class = ClassificacaoCaso.OUTRO.value

    with st.container(border=True):
        st.subheader("Revisar rascunho antes de gravar em `data/outputs/`")
        c_left, c_right = st.columns(2)
        with c_left:
            ed_nome = st.text_input("Nome do arquivo (.md)", value=str(proposed.get("nome_arquivo") or "reclamacao.md"))
            ed_fornecedor = st.text_input("Fornecedor (fictício)", value=str(proposed.get("fornecedor") or ""))
            ed_consumidor = st.text_input(
                "Consumidor(a) (fictício)",
                value=str(proposed.get("consumidor_nome") or "Consumidor(a) (dados fictícios)"),
            )
            ed_class = st.selectbox("Classificação", options=class_options, index=class_options.index(current_class))
        with c_right:
            artigos_str = ", ".join(str(a) for a in (proposed.get("artigos_fundamento") or []))
            ed_artigos = st.text_input("Artigos de fundamento (separados por vírgula)", value=artigos_str)
            ed_prazo = st.text_input("Prazo informado (opcional)", value=str(proposed.get("prazo_informado") or ""))
            ed_data_compra = st.text_input("Data da compra (AAAA-MM-DD, opcional)", value=str(proposed.get("data_compra") or ""))
            ed_data_receb = st.text_input("Data de recebimento (AAAA-MM-DD, opcional)", value=str(proposed.get("data_recebimento") or ""))

        ed_resumo = st.text_area("Resumo dos fatos", value=str(proposed.get("resumo_fatos") or ""), height=100)
        ed_pedido = st.text_area("Pedido do consumidor", value=str(proposed.get("pedido_consumidor") or ""), height=80)
        reject_reason = st.text_input(
            "Motivo da rejeição (usado apenas se clicar em Rejeitar)",
            value="O usuário optou por não gerar o rascunho de reclamação agora.",
        )

        b1, b2, b3 = st.columns(3)
        approve_clicked = b1.button("✅ Aprovar e gravar", type="primary", use_container_width=True)
        edit_clicked = b2.button("✏️ Salvar com edições", use_container_width=True)
        reject_clicked = b3.button("❌ Rejeitar", use_container_width=True)

        if approve_clicked:
            with st.spinner("Gravando rascunho aprovado e finalizando resposta..."):
                res = runner.resume_hitl(decision="approve", tool_name=pending["tool_name"])
            append_run_result(res)
            st.rerun()

        if edit_clicked:
            edited_args: dict[str, Any] = {
                "nome_arquivo": ed_nome.strip(),
                "fornecedor": ed_fornecedor.strip(),
                "consumidor_nome": ed_consumidor.strip(),
                "classificacao": ed_class,
                "artigos_fundamento": [a.strip() for a in ed_artigos.split(",") if a.strip()],
                "resumo_fatos": ed_resumo.strip(),
                "pedido_consumidor": ed_pedido.strip(),
            }
            if ed_prazo.strip():
                edited_args["prazo_informado"] = ed_prazo.strip()
            if ed_data_compra.strip():
                edited_args["data_compra"] = ed_data_compra.strip()
            if ed_data_receb.strip():
                edited_args["data_recebimento"] = ed_data_receb.strip()
            if proposed.get("data_contato_previo"):
                edited_args["data_contato_previo"] = proposed["data_contato_previo"]
            if proposed.get("valor_envolvido") is not None:
                edited_args["valor_envolvido"] = proposed["valor_envolvido"]

            try:
                with st.spinner("Validando edições e gravando rascunho..."):
                    res = runner.resume_hitl(
                        decision="edit",
                        edited_args=edited_args,
                        tool_name=pending["tool_name"],
                    )
                append_run_result(res)
                st.rerun()
            except Exception as exc:
                st.error(f"Edição inválida (a ação continua pausada): {exc}")

        if reject_clicked:
            with st.spinner("Registrando rejeição..."):
                res = runner.resume_hitl(
                    decision="reject",
                    reject_message=reject_reason.strip() or "O usuário rejeitou a geração do arquivo.",
                    tool_name=pending["tool_name"],
                )
            append_run_result(res)
            st.rerun()

# --------------------------------------------------------------------------- Entrada do chat
prompt = st.chat_input(
    "Ex.: Comprei um celular pelo site, recebi em 01/12, não liga e ainda não procurei a loja.",
    disabled=pending is not None,
)
if prompt and pending is None:
    st.session_state["agent_chat_history"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner(f"Agente analisando com {llm_model}..."):
            res = runner.run_turn(prompt)
        append_run_result(res)
    st.rerun()
