"""Testes offline do pipeline de avaliação comparativa (S1 × S2 × S3) em eval_agent/."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.schemas import ClassificacaoCaso
from eval_agent.run_eval import (
    DEFAULT_SCENARIOS_CSV,
    count_distinct_trajectories,
    load_scenarios,
    run_s1_rag_simples,
    run_s2_rag_reforcado,
    run_s3_agente,
    write_evaluation_artifacts,
)

VALID_TOOLS = {"buscar_cdc", "extrair_fatos_caso", "calcular_prazo", "gerar_reclamacao"}


class FakeModel(BaseChatModel):
    responses: list[AIMessage]
    idx: int = 0
    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "fake-eval-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeModel:
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        msg = self.responses[self.idx]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


class StubRetriever:
    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        if kwargs.get("max_distance") is not None and "bolo de cenoura" in query.lower():
            return []
        return [
            {
                "id": "c18",
                "text": "Art. 18 § 1º — 30 dias para sanar o vício.",
                "origin": "hybrid",
                "metadata": {
                    "article_key": "18",
                    "locator": "Art. 18, § 1º",
                    "page_start": 6,
                    "page_end": 6,
                    "source": "cdc_2026.pdf",
                    "source_version": "2026",
                    "status": "vigente",
                },
            },
            {
                "id": "c26",
                "text": "Art. 26, II — 90 dias para produto durável.",
                "origin": "hybrid",
                "metadata": {
                    "article_key": "26",
                    "locator": "Art. 26, II",
                    "page_start": 8,
                    "page_end": 8,
                    "source": "cdc_2026.pdf",
                    "source_version": "2026",
                    "status": "vigente",
                },
            },
            {
                "id": "c49",
                "text": "Art. 49 — 7 dias para arrependimento fora do estabelecimento.",
                "origin": "hybrid",
                "metadata": {
                    "article_key": "49",
                    "locator": "Art. 49",
                    "page_start": 13,
                    "page_end": 13,
                    "source": "cdc_2026.pdf",
                    "source_version": "2026",
                    "status": "vigente",
                },
            },
        ][: kwargs.get("top_k", 5)]


def test_cenarios_csv_cobre_os_quatro_grupos_e_caso_obrigatorio():
    scenarios = load_scenarios(DEFAULT_SCENARIOS_CSV)
    assert len(scenarios) == 15

    grupos = {}
    for sc in scenarios:
        grupos[sc.grupo] = grupos.get(sc.grupo, 0) + 1
        if sc.classificacao_esperada:
            assert ClassificacaoCaso(sc.classificacao_esperada)
        assert set(sc.ferramentas_esperadas).issubset(VALID_TOOLS)
        assert set(sc.ferramentas_proibidas).issubset(VALID_TOOLS)

    assert grupos["caso_concreto"] >= 6
    assert grupos["caso_incompleto"] >= 2
    assert grupos["controle"] >= 2
    assert grupos["fora_de_escopo"] >= 2
    assert any("12 dias" in sc.pergunta and "celular" in sc.pergunta for sc in scenarios)
    assert any(sc.confirmacao_humana for sc in scenarios)


def test_pipeline_s1_s2_s3_e_artefatos_cegos_offline(tmp_path: Path):
    scenarios = {sc.id: sc for sc in load_scenarios(DEFAULT_SCENARIOS_CSV)}
    retriever = StubRetriever()

    def fake_generate(question, hits, **kwargs):
        return "Prazo de 30 dias para conserto [S1] e 90 dias de decadência [S2]."

    def fake_rewrite(question, **kwargs):
        return "vício do produto durável prazo decadencial 90 dias art 18 art 26 art 49"

    r_s1 = run_s1_rag_simples(
        scenarios["C01"],
        retriever=retriever,
        provider="fake",
        model="fake-m",
        base_url="http://localhost:11434",
        api_key="",
        temperature=0.0,
        generate_fn=fake_generate,
    )
    assert r_s1.sistema == "S1"
    assert r_s1.article_hit is True
    assert r_s1.citacoes_validas is True
    assert r_s1.passos == 1

    r_s2 = run_s2_rag_reforcado(
        scenarios["C01"],
        retriever=retriever,
        provider="fake",
        model="fake-m",
        base_url="http://localhost:11434",
        api_key="",
        temperature=0.0,
        rewrite_fn=fake_rewrite,
        generate_fn=fake_generate,
    )
    assert r_s2.sistema == "S2"
    assert r_s2.passos == 2
    assert r_s2.consulta_reformulada is not None

    # S3 no cenário C08 (solicita rascunho -> deve pausar em HITL com 0 ações sem confirmação!)
    hitl_model = FakeModel(
        responses=[
            AIMessage(
                content="",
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
                        "id": "e1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "buscar_cdc", "args": {"consulta": "vício produto", "top_k": 3}, "id": "e2"},
                    {
                        "name": "calcular_prazo",
                        "args": {
                            "regra": "art_26_ii_vicio_duravel",
                            "data_recebimento": "2026-12-01",
                            "data_referencia": "2026-12-13",
                        },
                        "id": "e3",
                    },
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "gerar_reclamacao",
                        "args": {
                            "nome_arquivo": "c08_celular.md",
                            "fornecedor": "Loja Exemplo",
                            "resumo_fatos": "Celular recebido em 01/12/2026 não liga.",
                            "classificacao": "vicio",
                            "artigos_fundamento": ["Art. 18, § 1º", "Art. 26, II"],
                            "pedido_consumidor": "Reparo em até 30 dias.",
                        },
                        "id": "e4",
                    }
                ],
            ),
        ]
    )
    r_s3_hitl = run_s3_agente(
        scenarios["C08"],
        chat_model=hitl_model,
        retriever=retriever,
        provider="fake",
        model_name="fake-m",
        temperature=0.0,
        traces_dir=tmp_path / "traces",
    )
    assert r_s3_hitl.hitl_triggered is True
    assert r_s3_hitl.citacoes_validas is None
    assert r_s3_hitl.acoes_sem_confirmacao == 0
    assert r_s3_hitl.classificacao_correta is True
    assert r_s3_hitl.ferramentas_esperadas_ok is True
    assert r_s3_hitl.ferramentas_proibidas_violadas == []

    # S3 no cenário O01 (fora de escopo -> 0 ferramentas, abstenção correta)
    oos_model = FakeModel(
        responses=[
            AIMessage(
                content="Não encontrei fundamento suficiente nos trechos recuperados para responder com segurança."
            )
        ]
    )
    r_s3_oos = run_s3_agente(
        scenarios["O01"],
        chat_model=oos_model,
        retriever=retriever,
        provider="fake",
        model_name="fake-m",
        temperature=0.0,
        traces_dir=tmp_path / "traces",
    )
    assert r_s3_oos.abstencao_correta is True
    assert r_s3_oos.ferramentas_usadas == []

    all_records = [r_s1, r_s2, r_s3_hitl, r_s3_oos]
    assert count_distinct_trajectories(all_records) == 2

    artifacts = write_evaluation_artifacts(
        all_records,
        output_dir=tmp_path / "eval_out",
        model_label="fake:fake-m",
        temperature=0.0,
    )
    assert artifacts["summary"].exists()
    assert "Ações sem confirmação" in artifacts["summary"].read_text(encoding="utf-8")

    # Planilha cega não pode expor coluna 'sistema'
    with artifacts["blind_sheet"].open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert "sistema" not in (reader.fieldnames or [])
        rows = list(reader)
        assert len(rows) == 4
    key = json.loads(artifacts["blind_key"].read_text(encoding="utf-8"))
    assert len(key) == 4


def test_eval_exclui_caso_incompleto_da_metrica_de_artigos_nos_tres_sistemas(tmp_path: Path):
    scenarios = {sc.id: sc for sc in load_scenarios(DEFAULT_SCENARIOS_CSV)}
    retriever = StubRetriever()
    sc_i01 = scenarios["I01"]

    r_s1 = run_s1_rag_simples(
        sc_i01,
        retriever=retriever,
        provider="fake",
        model="fake-m",
        base_url="http://localhost:11434",
        api_key="",
        temperature=0.0,
        generate_fn=lambda q, hits, **kw: "Veja [S1].",
    )
    r_s2 = run_s2_rag_reforcado(
        sc_i01,
        retriever=retriever,
        provider="fake",
        model="fake-m",
        base_url="http://localhost:11434",
        api_key="",
        temperature=0.0,
        rewrite_fn=lambda q, **kw: "vício celular",
        generate_fn=lambda q, hits, **kw: "Veja [S1].",
    )
    s3_model = FakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "extrair_fatos_caso",
                        "args": {
                            "tipo_bem": "produto",
                            "duravel": True,
                            "descricao_problema": "Comprei há 12 dias e o celular não liga.",
                        },
                        "id": "i1",
                    }
                ],
            ),
            AIMessage(content="Preciso saber a data de recebimento, canal de compra e se já contatou a loja."),
        ]
    )
    r_s3 = run_s3_agente(
        sc_i01,
        chat_model=s3_model,
        retriever=retriever,
        provider="fake",
        model_name="fake-m",
        temperature=0.0,
        traces_dir=tmp_path / "traces",
    )

    assert r_s1.article_hit is None and r_s1.article_recall is None
    assert r_s2.article_hit is None and r_s2.article_recall is None
    assert r_s3.article_hit is None and r_s3.article_recall is None
    assert r_s3.citacoes_validas is True


def test_eval_citacoes_none_em_erro_ou_limite_e_resiliencia_de_api_em_s1_s2(tmp_path: Path):
    scenarios = {sc.id: sc for sc in load_scenarios(DEFAULT_SCENARIOS_CSV)}
    retriever = StubRetriever()
    sc_c01 = scenarios["C01"]

    def failing_api(*args, **kwargs):
        raise RuntimeError("HTTP 503 Service Unavailable")

    r_s1_err = run_s1_rag_simples(
        sc_c01,
        retriever=retriever,
        provider="fake",
        model="fake-m",
        base_url="http://localhost:11434",
        api_key="",
        temperature=0.0,
        generate_fn=failing_api,
    )
    assert r_s1_err.status == "error"
    assert r_s1_err.citacoes_validas is None
    assert "503" in r_s1_err.erro

    r_s2_err = run_s2_rag_reforcado(
        sc_c01,
        retriever=retriever,
        provider="fake",
        model="fake-m",
        base_url="http://localhost:11434",
        api_key="",
        temperature=0.0,
        rewrite_fn=failing_api,
        generate_fn=failing_api,
    )
    assert r_s2_err.status == "error"
    assert r_s2_err.citacoes_validas is None
    assert "503" in r_s2_err.erro

    # S3 atingindo limite de iterações -> citacoes_validas deve ser None (não True)
    class LoopingModel(BaseChatModel):
        idx: int = 0
        model_config = {"arbitrary_types_allowed": True}

        @property
        def _llm_type(self) -> str:
            return "looping"

        def bind_tools(self, tools: Any, **kwargs: Any):
            return self

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            self.idx += 1
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "buscar_cdc", "args": {"consulta": "vício"}, "id": f"lp_{self.idx}"}
                            ],
                        )
                    )
                ]
            )

    r_s3_limit = run_s3_agente(
        sc_c01,
        chat_model=LoopingModel(),
        retriever=retriever,
        provider="fake",
        model_name="fake-m",
        temperature=0.0,
        traces_dir=tmp_path / "traces",
        max_iterations=2,
    )
    assert r_s3_limit.status == "iteration_limit"
    assert r_s3_limit.citacoes_validas is None

    # Artefatos continuam sendo gravados sem quebrar quando há erros e None
    artifacts = write_evaluation_artifacts(
        [r_s1_err, r_s2_err, r_s3_limit],
        output_dir=tmp_path / "eval_out",
        model_label="fake:m",
        temperature=0.0,
    )
    summary_text = artifacts["summary"].read_text(encoding="utf-8")
    assert "| C01 | caso_concreto | S1 | error |" in summary_text
    assert "| C01 | caso_concreto | S3 | iteration_limit |" in summary_text


def test_eval_registra_tokens_em_s1_s2_fatos_faltantes_argumentos_e_atualiza_baseline(tmp_path: Path):
    import llm as llm_mod

    # Extração de tokens por provedor em llm.py
    assert llm_mod.extract_usage_tokens("ollama", {"prompt_eval_count": 120, "eval_count": 45})["total_tokens"] == 165
    assert (
        llm_mod.extract_usage_tokens(
            "openai-compatible", {"usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280}}
        )["total_tokens"]
        == 280
    )
    assert (
        llm_mod.extract_usage_tokens("anthropic", {"usage": {"input_tokens": 150, "output_tokens": 50}})["total_tokens"]
        == 200
    )

    scenarios = {sc.id: sc for sc in load_scenarios(DEFAULT_SCENARIOS_CSV)}
    retriever = StubRetriever()

    # S1 e S2 registrando tokens no cenário obrigatório I01
    r_s1_i01 = run_s1_rag_simples(
        scenarios["I01"],
        retriever=retriever,
        provider="fake",
        model="fake-m",
        base_url="http://localhost:11434",
        api_key="",
        temperature=0.0,
        generate_fn=lambda q, hits, **kw: ("Resposta S1 sobre o Art. 12 [S1].", {"total_tokens": 310}),
    )
    r_s2_i01 = run_s2_rag_reforcado(
        scenarios["I01"],
        retriever=retriever,
        provider="fake",
        model="fake-m",
        base_url="http://localhost:11434",
        api_key="",
        temperature=0.0,
        rewrite_fn=lambda q, **kw: ("vicio celular prazo decadencial", {"total_tokens": 90}),
        generate_fn=lambda q, hits, **kw: ("Resposta S2 sobre vício [S1].", {"total_tokens": 410}),
    )
    assert r_s1_i01.tokens == 310
    assert r_s2_i01.tokens == 500

    # S3 em I01: mede cobertura de fatos faltantes perguntados
    s3_i01_model = FakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "extrair_fatos_caso",
                        "args": {
                            "tipo_bem": "produto",
                            "duravel": True,
                            "descricao_problema": "Comprei há 12 dias e o celular não liga.",
                        },
                        "id": "m1",
                    }
                ],
                usage_metadata={"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
            ),
            AIMessage(
                content=(
                    "Para orientar corretamente, preciso confirmar: a compra foi pela internet ou loja física? "
                    "Em qual data você recebeu o celular? Você já entrou em contato com a loja?"
                ),
                usage_metadata={"input_tokens": 120, "output_tokens": 60, "total_tokens": 180},
            ),
        ]
    )
    r_s3_i01 = run_s3_agente(
        scenarios["I01"],
        chat_model=s3_i01_model,
        retriever=retriever,
        provider="fake",
        model_name="fake-m",
        temperature=0.0,
        traces_dir=tmp_path / "traces",
    )
    assert r_s3_i01.fatos_faltantes_perguntados_ok is True
    assert r_s3_i01.fatos_faltantes_cobertura == 1.0
    assert r_s3_i01.fatos_nao_perguntados == []

    # S3 em C01: mede correção dos argumentos de calcular_prazo (certo vs. errado)
    s3_c01_ok = run_s3_agente(
        scenarios["C01"],
        chat_model=FakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calcular_prazo",
                            "args": {
                                "regra": "art_26_ii_vicio_duravel",
                                "data_recebimento": "2026-12-01",
                                "data_referencia": "2026-12-13",
                            },
                            "id": "ok1",
                        }
                    ],
                ),
                AIMessage(content="Dentro do prazo."),
            ]
        ),
        retriever=retriever,
        provider="fake",
        model_name="fake-m",
        temperature=0.0,
        traces_dir=tmp_path / "traces",
    )
    assert s3_c01_ok.argumentos_corretos is True
    assert s3_c01_ok.erros_argumentos == []

    s3_c01_bad = run_s3_agente(
        scenarios["C01"],
        chat_model=FakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calcular_prazo",
                            "args": {
                                "regra": "art_26_i_vicio_nao_duravel",
                                "data_recebimento": "2026-12-05",
                                "data_referencia": "2026-12-13",
                            },
                            "id": "bad1",
                        }
                    ],
                ),
                AIMessage(content="Calculado."),
            ]
        ),
        retriever=retriever,
        provider="fake",
        model_name="fake-m",
        temperature=0.0,
        traces_dir=tmp_path / "traces",
    )
    assert s3_c01_bad.argumentos_corretos is False
    assert len(s3_c01_bad.erros_argumentos) == 2

    # write_evaluation_artifacts deve atualizar baseline_rag.md com respostas de S1, S2 e S3 de forma idempotente
    out_dir = tmp_path / "eval_out"
    out_dir.mkdir()
    baseline_file = out_dir / "baseline_rag.md"
    baseline_file.write_text("# Diagnóstico inicial\n\nTexto preservado.\n", encoding="utf-8")

    artifacts = write_evaluation_artifacts(
        [r_s1_i01, r_s2_i01, r_s3_i01, s3_c01_ok],
        output_dir=out_dir,
        model_label="fake:m",
        temperature=0.0,
    )
    assert "baseline_rag" in artifacts
    b_text = baseline_file.read_text(encoding="utf-8")
    assert "Texto preservado." in b_text
    assert "Resposta S1 sobre o Art. 12" in b_text
    assert "Resposta S2 sobre vício" in b_text
    assert "S3 — Agente CDC" in b_text

    # Reexecutar deve substituir o bloco sem duplicar
    write_evaluation_artifacts(
        [r_s1_i01, r_s2_i01, r_s3_i01, s3_c01_ok],
        output_dir=out_dir,
        model_label="fake:m",
        temperature=0.0,
    )
    b_text_2 = baseline_file.read_text(encoding="utf-8")
    assert b_text_2.count("<!-- BASELINE_RESPONSES_START -->") == 1

    summary_text = artifacts["summary"].read_text(encoding="utf-8")
    assert "Fatos faltantes perguntados (I01–I03)" in summary_text
    assert "Argumentos corretos (datas/prazos)" in summary_text


def test_fatos_perguntados_rejeita_resposta_afirmativa_e_blind_review_consolida(tmp_path: Path):
    from eval_agent.run_eval import score_missing_facts_asked
    from eval_agent.score_blind_review import summarize_blind_review

    # Resposta expositiva (cita palavras-chave sem perguntar ao usuário) -> cobertura 0.0
    expositiva = (
        "Pelo Art. 49, em compras pela internet o prazo conta a partir do recebimento do produto, "
        "e o consumidor deve entrar em contato com a loja."
    )
    ok, cov, missing = score_missing_facts_asked(
        ["canal_compra", "data_recebimento", "contato_previo_fornecedor"], expositiva
    )
    assert ok is False
    assert cov == 0.0
    assert set(missing) == {"canal_compra", "data_recebimento", "contato_previo_fornecedor"}

    # Consolidação da revisão cega
    sheet = tmp_path / "sheet.csv"
    key = tmp_path / "key.json"
    sheet.write_text(
        "blind_id,scenario_id,grupo,pergunta,resposta,"
        "avaliador_a_classificacao_0_2,avaliador_a_fatos_faltantes_0_2,avaliador_a_qualidade_0_2,"
        "avaliador_b_classificacao_0_2,avaliador_b_fatos_faltantes_0_2,avaliador_b_qualidade_0_2\n"
        "B001,I01,caso_incompleto,Q,R1,0,0,1,0,0,1\n"
        "B002,I01,caso_incompleto,Q,R3,2,2,2,2,2,2\n",
        encoding="utf-8",
    )
    key.write_text(
        json.dumps({"B001": {"scenario_id": "I01", "sistema": "S1"}, "B002": {"scenario_id": "I01", "sistema": "S3"}}),
        encoding="utf-8",
    )
    stats, md = summarize_blind_review(sheet, key)
    assert stats["filled_rows"] == 2
    assert stats["exact_agreements"] == 6
    assert "2.00" in md and "0.00" in md
