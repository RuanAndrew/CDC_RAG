"""Testes unitários para o módulo de memória de curto prazo (memory.py)."""
from __future__ import annotations

import pytest

from llm import build_user_prompt
from memory import MEMORY_STRATEGIES, ShortTermMemory


def _sample_history(num_turns: int) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for i in range(1, num_turns + 1):
        history.append({"role": "user", "content": f"Pergunta {i} sobre o CDC."})
        history.append({"role": "assistant", "content": f"Resposta {i} explicando o artigo."})
    return history


def test_sliding_window_keeps_only_recent_turns() -> None:
    memory = ShortTermMemory(strategy="sliding_window", window_turns=2)
    ctx = memory.build_context(_sample_history(4))

    assert ctx["strategy"] == "sliding_window"
    assert ctx["total_messages"] == 8
    assert ctx["retained_messages"] == 4
    assert ctx["dropped_messages"] == 4
    assert ctx["summary"] == ""
    assert [m["content"] for m in ctx["messages"]] == [
        "Pergunta 3 sobre o CDC.",
        "Resposta 3 explicando o artigo.",
        "Pergunta 4 sobre o CDC.",
        "Resposta 4 explicando o artigo.",
    ]
    assert ctx["recent_user_questions"] == [
        "Pergunta 3 sobre o CDC.",
        "Pergunta 4 sobre o CDC.",
    ]


def test_summary_strategy_summarizes_older_turns_and_keeps_window() -> None:
    memory = ShortTermMemory(strategy="summary", window_turns=2)
    ctx = memory.build_context(_sample_history(4))

    assert ctx["strategy"] == "summary"
    assert ctx["retained_messages"] == 4
    assert ctx["dropped_messages"] == 4
    assert "Pergunta 1 sobre o CDC." in ctx["summary"]
    assert "Pergunta 2 sobre o CDC." in ctx["summary"]
    assert "Pergunta 3 sobre o CDC." not in ctx["summary"]


def test_full_strategy_retains_all_messages() -> None:
    memory = ShortTermMemory(strategy="full", window_turns=1)
    ctx = memory.build_context(_sample_history(5))

    assert ctx["strategy"] == "full"
    assert ctx["total_messages"] == 10
    assert ctx["retained_messages"] == 10
    assert ctx["dropped_messages"] == 0
    assert ctx["summary"] == ""


def test_invalid_strategy_raises() -> None:
    with pytest.raises(ValueError, match="Estratégia de memória inválida"):
        ShortTermMemory(strategy="invalida")


def test_all_strategies_have_justification() -> None:
    for key, spec in MEMORY_STRATEGIES.items():
        assert spec["label"].strip(), f"label vazio em {key}"
        assert spec["justification"].strip(), f"justification vazia em {key}"


def test_build_user_prompt_includes_memory_context() -> None:
    memory = ShortTermMemory(strategy="summary", window_turns=1)
    ctx = memory.build_context(_sample_history(2))
    hits = [{"text": "Art. 49. O consumidor pode desistir...", "metadata": {"locator": "Art. 49", "page_start": 35}}]

    prompt = build_user_prompt("E se for compra online?", hits, memory_context=ctx)

    assert "MEMÓRIA DE CURTO PRAZO DA CONVERSA" in prompt
    assert "estratégia: summary" in prompt
    assert "older_turns_summary" in prompt
    assert "Pergunta 1 sobre o CDC." in prompt
    assert "Pergunta 2 sobre o CDC." in prompt
