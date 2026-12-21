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
