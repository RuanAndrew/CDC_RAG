"""Memória de curto prazo do agente CDC (R2): janela por turnos completos + ficha do caso."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agent.schemas import FatosCaso

DEFAULT_AGENT_WINDOW_MESSAGES = 10

MEMORY_STRATEGY_NAME = "window_turns_plus_case_sheet"
MEMORY_STRATEGY_LABEL = "Janela por turnos completos + Ficha estruturada do caso"
MEMORY_STRATEGY_JUSTIFICATION = (
    "Em casos jurídicos, datas e fatos não podem se perder em sumarizações livres. "
    "A ficha estruturada preserva todos os dados não nulos (mesclados a cada chamada de "
    "extrair_fatos_caso e injetados no prompt de sistema), enquanto a janela deslizante "
    "corta apenas em fronteiras de turnos completos, nunca separando uma chamada de "
    "ferramenta (tool_call) do seu resultado (ToolMessage)."
)


@dataclass(frozen=True)
class AgentMemoryConfig:
    """Configuração declarada da memória do agente."""

    max_messages: int = DEFAULT_AGENT_WINDOW_MESSAGES
    strategy: str = MEMORY_STRATEGY_NAME
    label: str = MEMORY_STRATEGY_LABEL
    justification: str = MEMORY_STRATEGY_JUSTIFICATION

    def __post_init__(self) -> None:
        if self.max_messages < 2:
            raise ValueError("max_messages deve ser >= 2.")


def _message_role(msg: Any) -> str:
    if isinstance(msg, SystemMessage):
        return "system"
    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    if isinstance(msg, ToolMessage):
        return "tool"
    if isinstance(msg, dict):
        return str(msg.get("role") or msg.get("type") or "").strip().lower()
    return str(getattr(msg, "type", "")).strip().lower()


def _message_tool_calls(msg: Any) -> list[dict[str, Any]]:
    if isinstance(msg, AIMessage):
        return list(msg.tool_calls or [])
    if isinstance(msg, dict):
        return list(msg.get("tool_calls") or [])
    return list(getattr(msg, "tool_calls", None) or [])


def _message_tool_call_id(msg: Any) -> str | None:
    if isinstance(msg, ToolMessage):
        return msg.tool_call_id
    if isinstance(msg, dict):
        value = msg.get("tool_call_id")
        return str(value) if value is not None else None
    value = getattr(msg, "tool_call_id", None)
    return str(value) if value is not None else None


def group_messages_into_turns(messages: Sequence[Any]) -> list[list[Any]]:
    """Agrupa mensagens em turnos atômicos iniciados por mensagem do usuário.

    Toda sequência AIMessage(tool_calls) -> ToolMessage(s) -> AIMessage final
    permanece indivisível dentro do mesmo turno.
    """
    turns: list[list[Any]] = []
    current: list[Any] = []

    for msg in messages:
        role = _message_role(msg)
        if role in {"user", "human"}:
            if current:
                turns.append(current)
            current = [msg]
        else:
            current.append(msg)

    if current:
        turns.append(current)
    return turns


def trim_messages_by_turns(
    messages: Sequence[Any],
    *,
    max_messages: int = DEFAULT_AGENT_WINDOW_MESSAGES,
) -> list[Any]:
    """Corta o histórico mantendo turnos completos e preservando pares tool_call/tool_result.

    - Mensagens de sistema iniciais (se houver) são preservadas fora da contagem da janela.
    - O turno mais recente é sempre mantido integralmente para nunca quebrar chamadas
      de ferramenta em andamento.
    """
    if max_messages < 2:
        raise ValueError("max_messages deve ser >= 2.")
    if not messages:
        return []

    system_prefix: list[Any] = []
    conversation: list[Any] = []
    for msg in messages:
        if not conversation and _message_role(msg) == "system":
            system_prefix.append(msg)
        else:
            conversation.append(msg)

    if len(conversation) <= max_messages:
        return system_prefix + conversation

    turns = group_messages_into_turns(conversation)
    kept_turns: list[list[Any]] = []
    kept_count = 0

    for turn in reversed(turns):
        if not kept_turns:
            # Sempre preserva integralmente o turno mais recente (evita quebrar tool_calls ativos).
            kept_turns.append(turn)
            kept_count += len(turn)
            continue
        if kept_count + len(turn) <= max_messages:
            kept_turns.append(turn)
            kept_count += len(turn)
        else:
            break

    kept_turns.reverse()
    trimmed_conversation = [msg for turn in kept_turns for msg in turn]
    return system_prefix + trimmed_conversation


def validate_tool_call_pairing(messages: Sequence[Any]) -> bool:
    """Verifica se nenhuma chamada de ferramenta ficou separada de sua resposta (ou vice-versa)."""
    pending_ids: set[str] = set()
    seen_call_ids: set[str] = set()

    for msg in messages:
        role = _message_role(msg)
        if role in {"assistant", "ai"}:
            # Uma nova mensagem do assistente não pode aparecer enquanto houver tool_calls sem resposta.
            if pending_ids:
                return False
            for tc in _message_tool_calls(msg):
                tc_id = str(tc.get("id") or "")
                if tc_id:
                    pending_ids.add(tc_id)
                    seen_call_ids.add(tc_id)
        elif role == "tool":
            tc_id = _message_tool_call_id(msg)
            if not tc_id or tc_id not in pending_ids:
                return False
            pending_ids.discard(tc_id)
        elif role in {"user", "human"}:
            if pending_ids:
                return False

    return len(pending_ids) == 0


def format_case_sheet_prompt(sheet: FatosCaso) -> str:
    """Formata a ficha estruturada do caso para injeção no prompt de sistema."""
    filled = sheet.non_null_fields()
    if not filled:
        return (
            "FICHA ESTRUTURADA DO CASO ATUAL:\n"
            "Nenhum fato de caso concreto registrado ainda nesta sessão."
        )
    payload = json.dumps(filled, ensure_ascii=False, indent=2)
    return (
        "FICHA ESTRUTURADA DO CASO ATUAL (fatos consolidados dos turnos anteriores; "
        "não descarte datas nem invente campos ausentes):\n"
        f"{payload}"
    )


def build_memory_snapshot(
    messages: Sequence[BaseMessage | dict[str, Any]],
    sheet: FatosCaso,
    *,
    max_messages: int = DEFAULT_AGENT_WINDOW_MESSAGES,
) -> dict[str, Any]:
    """Monta diagnóstico da memória ativa para exibição na interface e nos logs."""
    non_system = [m for m in messages if _message_role(m) != "system"]
    trimmed_all = trim_messages_by_turns(messages, max_messages=max_messages)
    trimmed_non_system = [m for m in trimmed_all if _message_role(m) != "system"]

    turns_total = len(group_messages_into_turns(non_system))
    turns_retained = len(group_messages_into_turns(trimmed_non_system))
    filled = sheet.non_null_fields()

    return {
        "strategy": MEMORY_STRATEGY_NAME,
        "strategy_label": MEMORY_STRATEGY_LABEL,
        "justification": MEMORY_STRATEGY_JUSTIFICATION,
        "max_messages": max_messages,
        "total_messages": len(non_system),
        "retained_messages": len(trimmed_non_system),
        "dropped_messages": max(0, len(non_system) - len(trimmed_non_system)),
        "turns_total": turns_total,
        "turns_retained": turns_retained,
        "tool_pairs_valid": validate_tool_call_pairing(trimmed_non_system),
        "case_sheet_fields_filled": len(filled),
        "case_sheet": filled,
    }
