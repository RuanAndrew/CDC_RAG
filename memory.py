"""Memória de curto prazo com estratégia declarada (Requisito R2 — TEIA 2ª Unidade).

Gerencia o histórico da conversa da sessão com três estratégias explícitas:
- ``sliding_window`` (padrão recomendado): mantém apenas os últimos N turnos completos
  (pares usuário + assistente), descartando turnos mais antigos.
- ``summary``: compacta turnos antigos em um resumo estruturado determinístico (sem
  gastar chamadas extras de LLM nem inventar dispositivos legais) e preserva os
  últimos N turnos na íntegra.
- ``full``: mantém todo o histórico da sessão.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_MEMORY_STRATEGY = "sliding_window"
DEFAULT_WINDOW_TURNS = 4
DEFAULT_MAX_MESSAGE_CHARS = 600

MEMORY_STRATEGIES: dict[str, dict[str, str]] = {
    "sliding_window": {
        "label": "Corte por janela deslizante (recomendado)",
        "justification": (
            "Mantém apenas os últimos N turnos completos da conversa. Garante custo e "
            "latência previsíveis, evita estourar a janela de contexto (especialmente em "
            "modelos locais de 4096 tokens) e preserva o contexto imediato para resolver "
            "referências como 'e nesse caso?', sem diluir os trechos legais recuperados."
        ),
    },
    "summary": {
        "label": "Sumarização de turnos antigos + janela recente",
        "justification": (
            "Compacta os turnos anteriores à janela em um resumo extrativo determinístico "
            "(sem chamadas extras ao LLM e sem risco de alucinar artigos) e mantém os "
            "últimos N turnos completos. Útil em atendimentos mais longos com vários detalhes."
        ),
    },
    "full": {
        "label": "Histórico completo da sessão",
        "justification": (
            "Envia todos os turnos da sessão ao modelo. Preserva todos os detalhes iniciais "
            "em conversas curtas, mas aumenta o consumo de tokens linearmente a cada turno."
        ),
    },
}


def _truncate_text(text: str, max_chars: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(1, max_chars - 1)].rstrip() + "…"


def _normalize_messages(chat_history: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Extrai apenas mensagens válidas de usuário e assistente."""
    normalized: list[dict[str, str]] = []
    for item in chat_history or []:
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            normalized.append({"role": role, "content": content})
    return normalized


def _summarize_older_messages(older_messages: list[dict[str, str]]) -> str:
    """Cria um resumo determinístico e compacto dos turnos fora da janela."""
    if not older_messages:
        return ""
    lines: list[str] = []
    turn_index = 0
    for msg in older_messages:
        if msg["role"] == "user":
            turn_index += 1
            lines.append(f"- Turno {turn_index} (usuário): {_truncate_text(msg['content'], 140)}")
        else:
            lines.append(f"  Resposta anterior: {_truncate_text(msg['content'], 160)}")
    return "\n".join(lines)


@dataclass(frozen=True)
class ShortTermMemory:
    """Gerenciador de memória de curto prazo com estratégia declarada."""

    strategy: str = DEFAULT_MEMORY_STRATEGY
    window_turns: int = DEFAULT_WINDOW_TURNS
    max_message_chars: int = DEFAULT_MAX_MESSAGE_CHARS

    def __post_init__(self) -> None:
        if self.strategy not in MEMORY_STRATEGIES:
            raise ValueError(
                f"Estratégia de memória inválida: {self.strategy!r}. "
                f"Use uma de: {', '.join(MEMORY_STRATEGIES)}."
            )
        if self.window_turns < 1:
            raise ValueError("window_turns deve ser >= 1.")
        if self.max_message_chars < 50:
            raise ValueError("max_message_chars deve ser >= 50.")

    @property
    def label(self) -> str:
        return MEMORY_STRATEGIES[self.strategy]["label"]

    @property
    def justification(self) -> str:
        return MEMORY_STRATEGIES[self.strategy]["justification"]

    def build_context(self, chat_history: list[dict[str, Any]]) -> dict[str, Any]:
        """Monta o pacote de memória de curto prazo a partir do histórico da sessão."""
        all_messages = _normalize_messages(chat_history)
        max_messages = self.window_turns * 2

        if self.strategy == "full" or len(all_messages) <= max_messages:
            older: list[dict[str, str]] = []
            retained = all_messages
        else:
            older = all_messages[:-max_messages]
            retained = all_messages[-max_messages:]

        summary = _summarize_older_messages(older) if (self.strategy == "summary" and older) else ""
        retained_trimmed = [
            {
                "role": msg["role"],
                "content": _truncate_text(msg["content"], self.max_message_chars),
            }
            for msg in retained
        ]
        recent_user_questions = [
            msg["content"] for msg in retained_trimmed if msg["role"] == "user"
        ]
        estimated_chars = len(summary) + sum(len(msg["content"]) for msg in retained_trimmed)

        return {
            "strategy": self.strategy,
            "strategy_label": self.label,
            "justification": self.justification,
            "window_turns": self.window_turns,
            "total_messages": len(all_messages),
            "retained_messages": len(retained_trimmed),
            "dropped_messages": len(older),
            "summary": summary,
            "messages": retained_trimmed,
            "recent_user_questions": recent_user_questions,
            "estimated_chars": estimated_chars,
        }
