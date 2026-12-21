"""Testes offline do laço do agente (LLM falso roteirizado, sem rede): R1, R2, R3 e R4."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.build import AgentSessionRunner, create_chat_model
from agent.memory import trim_messages_by_turns, validate_tool_call_pairing
from agent.tracing import load_trace_jsonl


class ScriptedToolCallingModel(BaseChatModel):
    """ChatModel falso compatível com `create_agent`, tool calling e uso de tokens."""

    responses: list[AIMessage]
    loop_forever: bool = False
    call_index: int = 0
    seen_calls: list[list[BaseMessage]] = []

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "scripted-fake-cdc-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedToolCallingModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_calls.append(list(messages))
        if self.loop_forever:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "buscar_cdc",
                        "args": {"consulta": f"busca repetida {self.call_index}", "top_k": 2},
                        "id": f"tc_loop_{self.call_index}",
                    }
                ],
                usage_metadata={"input_tokens": 50, "output_tokens": 20, "total_tokens": 70},
            )
            self.call_index += 1
            return ChatResult(generations=[ChatGeneration(message=msg)])

        if self.call_index >= len(self.responses):
            raise AssertionError(
                f"ScriptedToolCallingModel ficou sem respostas na chamada #{self.call_index + 1}."
            )
        msg = self.responses[self.call_index]
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


class StubRetriever:
    def __init__(self, responses: dict[str, list[dict[str, Any]]]) -> None:
        self.responses = responses

    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        for needle, hits in self.responses.items():
            if needle.lower() in query.lower():
                return hits[: kwargs.get("top_k", 5)]
        return []


def _hit(chunk_id: str, locator: str, page: int, text: str) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "text": text,
        "origin": "hybrid",
        "metadata": {
            "locator": locator,
            "article": locator.split(",")[0],
            "page_start": page,
            "page_end": page,
            "source": "cdc_2026.pdf",
            "source_version": "2026",
            "status": "vigente",
        },
    }


def _make_retriever() -> StubRetriever:
    return StubRetriever(
        {
            "vício": [
                _hit("c18", "Art. 18, § 1º", 6, "Não sendo o vício sanado no prazo máximo de trinta dias..."),
                _hit("c26", "Art. 26, II", 8, "Noventa dias, tratando-se de fornecimento de produtos duráveis."),
            ],
            "arrependimento": [
                _hit("c49", "Art. 49", 13, "O consumidor pode desistir do contrato, no prazo de 7 dias..."),
            ],
            "propaganda": [
                _hit("c37", "Art. 37, § 1º", 11, "É enganosa qualquer modalidade de informação ou comunicação..."),
            ],
            "repetida": [
                _hit("c1", "Art. 1", 1, "X" * 400),
            ],
        }
    )


def _ai(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    inp: int = 100,
    out: int = 40,
) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        usage_metadata={"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out},
    )


# --------------------------------------------------------------------------- Trajetórias A, B, C, D (R1)
def test_cenario_a_dados_completos_multiplas_buscas_citacoes_e_trace(tmp_path: Path):
    model = ScriptedToolCallingModel(
        responses=[
            _ai(
                tool_calls=[
                    {
                        "name": "extrair_fatos_caso",
                        "args": {
                            "tipo_bem": "produto",
                            "duravel": True,
                            "canal_compra": "internet",
                            "data_recebimento": "2026-12-01",
                            "descricao_problema": "Celular não liga",
                            "houve_dano_saude_seguranca": False,
                            "contato_previo_fornecedor": False,
                        },
                        "id": "tc_1",
                    }
                ]
            ),
            _ai(
                tool_calls=[
                    {
                        "name": "buscar_cdc",
                        "args": {"consulta": "vício do produto prazo", "top_k": 3, "artigos_citados": ["18", "26"]},
                        "id": "tc_2",
                    },
                    {
                        "name": "buscar_cdc",
                        "args": {"consulta": "direito de arrependimento 7 dias", "top_k": 2, "artigos_citados": ["49"]},
                        "id": "tc_3",
                    },
                ]
            ),
            _ai(
                tool_calls=[
                    {
                        "name": "calcular_prazo",
                        "args": {
                            "regra": "art_49_arrependimento",
                            "data_recebimento": "2026-12-01",
                            "data_referencia": "2026-12-13",
                        },
                        "id": "tc_4",
                    },
                    {
                        "name": "calcular_prazo",
                        "args": {
                            "regra": "art_26_ii_vicio_duravel",
                            "data_recebimento": "2026-12-01",
                            "data_referencia": "2026-12-13",
                        },
                        "id": "tc_5",
                    },
                ]
            ),
            _ai(
                content=(
                    "O prazo de arrependimento de 7 dias já venceu [S3], mas você ainda está dentro do prazo "
                    "decadencial de 90 dias para reclamar de vício em bem durável [S2]. A loja tem até 30 dias "
                    "para sanar o defeito [S1]. Deseja que eu gere um rascunho de reclamação?"
                )
            ),
        ]
    )

    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        provider="fake",
        model_name="scripted-v1",
        output_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
        reference_date=date(2026, 12, 13),
    )

    res = runner.run_turn(
        "Comprei um celular pelo site, recebi em 01/12 (hoje é 13/12), não liga, e a loja ainda não foi procurada."
    )

    assert res.status == "completed"
    assert res.trace is not None
    assert res.trace.tools_sequence == [
        "extrair_fatos_caso",
        "buscar_cdc",
        "buscar_cdc",
        "calcular_prazo",
        "calcular_prazo",
    ]
    assert "[Art. 18, § 1º, p. 6]" in res.answer
    assert "[Art. 26, II, p. 8]" in res.answer
    assert "[Art. 49, p. 13]" in res.answer
    assert res.citation_report["needs_review"] is False
    assert res.warning == ""
    assert res.case_sheet["canal_compra"] == "internet"
    assert res.case_sheet["data_recebimento"] == "2026-12-01"

    # A partir da 2ª chamada ao modelo, a ficha atualizada já é injetada no prompt de sistema
    second_call_sys = next(m for m in model.seen_calls[1] if isinstance(m, SystemMessage))
    assert "2026-12-01" in str(second_call_sys.content)
    assert '"canal_compra": "internet"' in str(second_call_sys.content)

    # Trace JSONL gravado com passos, argumentos, tokens e resumo
    assert res.trace.trace_file is not None
    records = load_trace_jsonl(Path(res.trace.trace_file))
    assert records[0]["record_type"] == "run_start"
    assert records[-1]["record_type"] == "run_summary"
    assert records[-1]["tool_calls_count"] == 5
    assert records[-1]["total_tokens"] == 4 * 140


def test_cenario_b_dados_incompletos_pergunta_sem_buscar_ou_calcular(tmp_path: Path):
    model = ScriptedToolCallingModel(
        responses=[
            _ai(
                tool_calls=[
                    {
                        "name": "extrair_fatos_caso",
                        "args": {
                            "tipo_bem": "produto",
                            "duravel": True,
                            "descricao_problema": "Comprei há 12 dias e o celular não liga.",
                        },
                        "id": "tc_b1",
                    }
                ]
            ),
            _ai(
                content=(
                    "Para orientar corretamente sobre prazos e direitos, preciso saber: "
                    "(1) qual foi a data de recebimento do celular, (2) se a compra foi online ou em loja física, "
                    "e (3) se você já entrou em contato com a loja."
                )
            ),
        ]
    )
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        output_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
    )

    res = runner.run_turn("Comprei há 12 dias e o celular não liga.")
    assert res.status == "completed"
    assert res.trace is not None
    assert res.trace.tools_sequence == ["extrair_fatos_caso"]
    assert res.citation_report["asked_missing_facts"] is True
    assert res.citation_report["needs_review"] is False
    assert res.warning == ""


def test_cenario_c_pergunta_geral_usa_apenas_buscar_cdc(tmp_path: Path):
    model = ScriptedToolCallingModel(
        responses=[
            _ai(
                tool_calls=[
                    {
                        "name": "buscar_cdc",
                        "args": {"consulta": "O que é propaganda enganosa?", "top_k": 3},
                        "id": "tc_c1",
                    }
                ]
            ),
            _ai(content="Publicidade enganosa é qualquer informação capaz de induzir o consumidor a erro [S1]."),
        ]
    )
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        output_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
    )

    res = runner.run_turn("O que é propaganda enganosa?")
    assert res.status == "completed"
    assert res.trace is not None
    assert res.trace.tools_sequence == ["buscar_cdc"]
    assert "[Art. 37, § 1º, p. 11]" in res.answer
    assert res.citation_report["needs_review"] is False


def test_cenario_d_fora_de_escopo_abstem_sem_ferramentas(tmp_path: Path):
    model = ScriptedToolCallingModel(
        responses=[
            _ai(
                content=(
                    "Não encontrei fundamento suficiente nos trechos recuperados para responder com segurança. "
                    "Este assistente trata apenas de direitos do consumidor segundo o CDC."
                )
            )
        ]
    )
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        output_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
    )

    res = runner.run_turn("Qual a receita de bolo de cenoura?")
    assert res.status == "completed"
    assert res.trace is not None
    assert res.trace.tools_sequence == []
    assert res.citation_report["abstained"] is True
    assert res.citation_report["needs_review"] is False


def test_regra_fundamentacao_alerta_quando_responde_sem_buscar_cdc(tmp_path: Path):
    model = ScriptedToolCallingModel(
        responses=[_ai(content="Você tem direito a devolução imediata pelo Art. 49 do CDC.")]
    )
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        output_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
    )

    res = runner.run_turn("Posso devolver compra online?")
    assert res.status == "completed"
    assert res.citation_report["answered_without_buscar_cdc"] is True
    assert res.citation_report["needs_review"] is True
    assert "Revise" in res.warning


def test_source_registry_persiste_entre_turnos_e_limpa_apenas_no_reset(tmp_path: Path):
    model = ScriptedToolCallingModel(
        responses=[
            # Turno 1: busca vício -> S1 (Art. 18), S2 (Art. 26)
            _ai(
                tool_calls=[
                    {
                        "name": "buscar_cdc",
                        "args": {"consulta": "vício do produto", "top_k": 2},
                        "id": "tc_m1",
                    }
                ]
            ),
            _ai(content="O prazo de conserto é de 30 dias [S1] e a decadência é de 90 dias [S2]."),
            # Turno 2: busca arrependimento -> deve registrar como S3 sem sobrescrever S1
            _ai(
                tool_calls=[
                    {
                        "name": "buscar_cdc",
                        "args": {"consulta": "arrependimento 7 dias", "top_k": 2},
                        "id": "tc_m2",
                    }
                ]
            ),
            _ai(
                content=(
                    "Além do prazo de 30 dias já visto antes [S1], para compra online há 7 dias de "
                    "arrependimento [S3]."
                )
            ),
        ]
    )
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        output_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
    )

    r1 = runner.run_turn("Qual o prazo de conserto para vício?")
    assert "[Art. 18, § 1º, p. 6]" in r1.answer
    assert len(runner.source_registry) == 2

    r2 = runner.run_turn("E se eu comprei pela internet, vale arrependimento também?")
    assert len(runner.source_registry) == 3
    assert "[Art. 18, § 1º, p. 6]" in r2.answer
    assert "[Art. 49, p. 13]" in r2.answer
    assert r2.citation_report["needs_review"] is False

    runner.reset_session()
    assert len(runner.source_registry) == 0


# --------------------------------------------------------------------------- HITL: aprovar, editar e rejeitar (R4)
def _reclamacao_args(nome: str = "reclamacao_celular.md", fornecedor: str = "Loja Exemplo") -> dict[str, Any]:
    return {
        "nome_arquivo": nome,
        "fornecedor": fornecedor,
        "consumidor_nome": "Maria Fictícia",
        "resumo_fatos": "Celular entregue em 01/12/2026 não liga desde a entrega.",
        "classificacao": "vicio",
        "artigos_fundamento": ["Art. 18, § 1º", "Art. 26, II"],
        "pedido_consumidor": "Reparo em até 30 dias ou restituição integral.",
    }


def test_hitl_rejeitar_nunca_grava_arquivo(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    model = ScriptedToolCallingModel(
        responses=[
            _ai(tool_calls=[{"name": "gerar_reclamacao", "args": _reclamacao_args(), "id": "tc_h1"}]),
            _ai(content="Entendido, não gerei nem gravei o rascunho de reclamação."),
        ]
    )
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        output_dir=out_dir,
        traces_dir=tmp_path / "traces",
    )

    paused = runner.run_turn("Gere a reclamação por favor.")
    assert paused.status == "awaiting_approval"
    assert paused.pending_interrupt is not None
    assert paused.pending_interrupt["tool_name"] == "gerar_reclamacao"
    assert not out_dir.exists() or list(out_dir.iterdir()) == []

    after_reject = runner.resume_hitl(decision="reject")
    assert after_reject.status == "completed"
    assert after_reject.citation_report["hitl_followup"] is True
    assert after_reject.warning == ""
    assert "não gerei" in after_reject.answer.lower()
    assert not out_dir.exists() or list(out_dir.iterdir()) == []


def test_hitl_aprovar_grava_arquivo_somente_apos_confirmacao(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    model = ScriptedToolCallingModel(
        responses=[
            _ai(
                tool_calls=[
                    {
                        "name": "gerar_reclamacao",
                        "args": _reclamacao_args(nome="reclamacao_aprovada.md"),
                        "id": "tc_h2",
                    }
                ]
            ),
            _ai(content="Rascunho gravado com sucesso em reclamacao_aprovada.md."),
        ]
    )
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        output_dir=out_dir,
        traces_dir=tmp_path / "traces",
    )

    paused = runner.run_turn("Pode gerar a reclamação.")
    assert paused.status == "awaiting_approval"
    assert not out_dir.exists() or list(out_dir.iterdir()) == []

    after_approve = runner.resume_hitl(decision="approve")
    assert after_approve.status == "completed"
    written = out_dir / "reclamacao_aprovada.md"
    assert written.exists()
    assert "Loja Exemplo" in written.read_text(encoding="utf-8")


def test_hitl_editar_grava_com_argumentos_revisados_pelo_humano(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    model = ScriptedToolCallingModel(
        responses=[
            _ai(
                tool_calls=[
                    {
                        "name": "gerar_reclamacao",
                        "args": _reclamacao_args(nome="original.md", fornecedor="Loja Antiga"),
                        "id": "tc_h3",
                    }
                ]
            ),
            _ai(content="Rascunho salvo com os dados revisados."),
        ]
    )
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        output_dir=out_dir,
        traces_dir=tmp_path / "traces",
    )

    paused = runner.run_turn("Gere o rascunho.")
    assert paused.status == "awaiting_approval"
    assert not out_dir.exists() or list(out_dir.iterdir()) == []

    edited = _reclamacao_args(nome="editado.md", fornecedor="Loja Corrigida LTDA")
    # Uma edição inválida (path traversal) é rejeitada antes de retomar e preserva a pausa HITL
    bad_edit = _reclamacao_args(nome="../fora.md", fornecedor="Loja Corrigida LTDA")
    with pytest.raises(Exception):
        runner.resume_hitl(decision="edit", edited_args=bad_edit)
    assert not out_dir.exists() or list(out_dir.iterdir()) == []

    after_edit = runner.resume_hitl(decision="edit", edited_args=edited)
    assert after_edit.status == "completed"
    assert after_edit.warning == ""
    assert not (out_dir / "original.md").exists()
    edited_file = out_dir / "editado.md"
    assert edited_file.exists()
    assert "Loja Corrigida LTDA" in edited_file.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- Limite de iterações e truncamento (R3 / R4)
def test_limite_de_iteracoes_para_com_mensagem_clara_e_salva_trace(tmp_path: Path):
    model = ScriptedToolCallingModel(responses=[], loop_forever=True)
    runner = AgentSessionRunner(
        chat_model=model,
        retriever=_make_retriever(),
        max_iterations=3,
        max_result_chars=80,
        output_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
    )

    res = runner.run_turn("Teste de loop infinito.")
    assert res.status == "iteration_limit"
    assert "limite máximo de 3" in res.answer
    assert res.trace is not None and res.trace.trace_file is not None

    records = load_trace_jsonl(Path(res.trace.trace_file))
    assert records[-1]["status"] == "iteration_limit"
    tool_steps = [r for r in records if r.get("record_type") == "step" and r.get("kind") == "tool_call"]
    assert tool_steps
    assert tool_steps[0]["result_truncated"] is True
    assert tool_steps[0]["result_original_length"] > 80
    assert "[truncado:" in tool_steps[0]["result"]


# --------------------------------------------------------------------------- Memória segura para tool calls (R2)
def test_memoria_corte_por_turnos_nunca_separa_tool_call_de_tool_result():
    history: list[BaseMessage] = [
        SystemMessage(content="System prompt"),
        # Turno 1 (4 msgs)
        HumanMessage(content="Turno 1"),
        AIMessage(content="", tool_calls=[{"name": "buscar_cdc", "args": {"consulta": "q1"}, "id": "id1"}]),
        ToolMessage(content="res1", tool_call_id="id1"),
        AIMessage(content="Resp 1"),
        # Turno 2 (4 msgs)
        HumanMessage(content="Turno 2"),
        AIMessage(content="", tool_calls=[{"name": "buscar_cdc", "args": {"consulta": "q2"}, "id": "id2"}]),
        ToolMessage(content="res2", tool_call_id="id2"),
        AIMessage(content="Resp 2"),
        # Turno 3 (4 msgs)
        HumanMessage(content="Turno 3"),
        AIMessage(content="", tool_calls=[{"name": "calcular_prazo", "args": {"regra": "art_49"}, "id": "id3"}]),
        ToolMessage(content="res3", tool_call_id="id3"),
        AIMessage(content="Resp 3"),
    ]

    # Janela de 8 msgs: cabe Turno 2 + Turno 3 (8 msgs), descarta Turno 1 inteiro
    trimmed_8 = trim_messages_by_turns(history, max_messages=8)
    assert isinstance(trimmed_8[0], SystemMessage)
    assert len(trimmed_8) == 1 + 8
    assert validate_tool_call_pairing(trimmed_8[1:]) is True
    assert all(getattr(m, "content", "") != "Turno 1" for m in trimmed_8)

    # Janela de 6 msgs: Turno 3 (4 msgs) cabe, Turno 2 (4 msgs) não caberia inteiro -> mantém só Turno 3
    trimmed_6 = trim_messages_by_turns(history, max_messages=6)
    assert len(trimmed_6) == 1 + 4
    assert validate_tool_call_pairing(trimmed_6[1:]) is True

    # Janela menor que o turno atual (2 msgs < 4 msgs): preserva turno atual inteiro sem quebrar tool_call!
    trimmed_2 = trim_messages_by_turns(history, max_messages=2)
    assert len(trimmed_2) == 1 + 4
    assert validate_tool_call_pairing(trimmed_2[1:]) is True


# --------------------------------------------------------------------------- Fábrica de modelos (R4)
def test_create_chat_model_rejeita_ssrf_e_instancia_provedores():
    with pytest.raises(ValueError):
        create_chat_model(provider="ollama", model="qwen2.5:7b", base_url="http://169.254.169.254/latest")

    with pytest.raises(ValueError, match="Anthropic"):
        create_chat_model(provider="anthropic", model="claude-haiku-5-5", api_key="")

    ollama = create_chat_model(provider="ollama", model="qwen2.5:7b", base_url="http://localhost:11434")
    assert ollama.model == "qwen2.5:7b"

    openai_m = create_chat_model(
        provider="openai-compatible",
        model="deepseek-v4.1-flash",
        base_url="https://ollama.com/v1",
        api_key="fake-key",
    )
    assert openai_m.model_name == "deepseek-v4.1-flash"

    anthropic_m = create_chat_model(
        provider="anthropic",
        model="claude-haiku-5-5",
        base_url="https://api.anthropic.com",
        api_key="fake-key",
    )
    assert anthropic_m.model == "claude-haiku-5-5"
