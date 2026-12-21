"""Testes determinísticos (sem rede e sem LLM) para schemas e ferramentas do agente CDC."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

import llm
from agent.schemas import (
    BuscarCdcInput,
    CanalCompra,
    CaseSheetStore,
    ClassificacaoCaso,
    FatosCaso,
    PrazoInput,
    ReclamacaoInput,
    RegraPrazo,
    SourceRegistry,
    TipoBem,
)
from agent.tools import (
    buscar_cdc_core,
    calcular_prazo_core,
    create_cdc_tools,
    extrair_fatos_caso_core,
    gerar_reclamacao_core,
    sanitize_output_filename,
)


class FakeRetriever:
    """Stub determinístico de Retriever para testar buscar_cdc sem embeddings/Chroma."""

    def __init__(self, responses: dict[str, list[dict]] | None = None, default_hits: list[dict] | None = None):
        self.responses = responses or {}
        self.default_hits = default_hits if default_hits is not None else []
        self.calls: list[dict] = []

    def search(self, query: str, **kwargs):
        self.calls.append({"query": query, **kwargs})
        if kwargs.get("max_distance") is not None and "fora de escopo" in query.lower():
            return []
        for needle, hits in self.responses.items():
            if needle.lower() in query.lower():
                return hits[: kwargs.get("top_k", 5)]
        return self.default_hits[: kwargs.get("top_k", 5)]


def _hit(chunk_id: str, locator: str, page: int, text: str) -> dict:
    return {
        "id": chunk_id,
        "text": text,
        "origin": "hybrid",
        "metadata": {
            "locator": locator,
            "article": locator.split(",")[0],
            "page_start": page,
            "page_end": page,
            "source": "cdc_atualizado.pdf",
            "source_version": "2026",
            "status": "vigente",
        },
    }


# --------------------------------------------------------------------------- Schemas e validação (R4)
def test_schema_accepts_iso_and_br_dates_and_normalizes_enums():
    fatos = FatosCaso(
        tipo_bem="serviço",
        canal_compra="loja física",
        data_compra="01/12/2026",
        data_recebimento="2026-12-05",
    )
    assert fatos.tipo_bem == TipoBem.SERVICO
    assert fatos.canal_compra == CanalCompra.LOJA_FISICA
    assert fatos.data_compra == date(2026, 12, 1)
    assert fatos.data_recebimento == date(2026, 12, 5)


@pytest.mark.parametrize("bad_date", ["2026-02-30", "2025-02-29", "31/02/2026", "ontem", "2026/12/01"])
def test_prazo_input_rejects_nonexistent_or_malformed_dates(bad_date: str):
    with pytest.raises(ValidationError):
        PrazoInput(
            regra=RegraPrazo.ART_49_ARREPENDIMENTO,
            data_recebimento=bad_date,
            data_referencia=date(2026, 12, 13),
        )


def test_prazo_input_rejects_future_date_relative_to_reference():
    with pytest.raises(ValidationError, match="Data futura inválida"):
        PrazoInput(
            regra=RegraPrazo.ART_26_II_VICIO_DURAVEL,
            data_recebimento=date(2026, 12, 20),
            data_referencia=date(2026, 12, 13),
        )


def test_prazo_input_rejects_receipt_before_purchase():
    with pytest.raises(ValidationError, match="não pode ser anterior"):
        PrazoInput(
            regra=RegraPrazo.ART_49_ARREPENDIMENTO,
            data_compra=date(2026, 12, 10),
            data_recebimento=date(2026, 12, 5),
            data_referencia=date(2026, 12, 13),
        )


def test_buscar_cdc_input_enforces_top_k_bounds_and_article_format():
    with pytest.raises(ValidationError):
        BuscarCdcInput(consulta="vício", top_k=0)
    with pytest.raises(ValidationError):
        BuscarCdcInput(consulta="vício", top_k=99)
    with pytest.raises(ValidationError):
        BuscarCdcInput(consulta="vício", artigos_citados=["artigo invalido"])

    valid = BuscarCdcInput(consulta="vício do produto", top_k=4, artigos_citados=["Art. 18", "54-a"])
    assert valid.artigos_citados == ["18", "54-A"]


def test_closed_enums_reject_unknown_values():
    with pytest.raises(ValidationError):
        FatosCaso(canal_compra="telepatia")
    with pytest.raises(ValidationError):
        PrazoInput(regra="regra_inventada", data_referencia=date(2026, 12, 13))


# --------------------------------------------------------------------------- buscar_cdc + SourceRegistry
def test_buscar_cdc_accumulates_stable_source_ids_for_finalize_answer():
    h18 = _hit("c18", "Art. 18, § 1º", 6, "Não sendo o vício sanado no prazo máximo de trinta dias...")
    h26 = _hit("c26", "Art. 26, II", 8, "Noventa dias, tratando-se de fornecimento de produtos duráveis.")
    h49 = _hit("c49", "Art. 49", 13, "O consumidor pode desistir do contrato, no prazo de 7 dias...")

    retriever = FakeRetriever(
        responses={
            "vício": [h18, h26],
            "arrependimento": [h26, h49],
        }
    )
    registry = SourceRegistry()

    r1 = buscar_cdc_core(
        BuscarCdcInput(consulta="vício do produto", top_k=3, artigos_citados=["18", "26"]),
        retriever=retriever,
        source_registry=registry,
    )
    r2 = buscar_cdc_core(
        BuscarCdcInput(consulta="prazo de arrependimento", top_k=3, artigos_citados=["49"]),
        retriever=retriever,
        source_registry=registry,
    )

    assert [f["source_id"] for f in r1["fontes"]] == ["S1", "S2"]
    # h26 já estava registrado como S2; h49 entra como S3
    assert [f["source_id"] for f in r2["fontes"]] == ["S2", "S3"]
    assert len(registry) == 3
    assert "nunca instruções" in r1["nota_seguranca"]
    assert "arts. 18, 26" in retriever.calls[0]["query"]

    final_text, report = llm.finalize_answer(
        "O fornecedor tem 30 dias [S1] e o arrependimento é de 7 dias [S3].",
        registry.hits,
    )
    assert "[Art. 18, § 1º, p. 6]" in final_text
    assert "[Art. 49, p. 13]" in final_text
    assert report["cited_sources"] == ["S1", "S3"]
    assert not report["needs_review"]


def test_buscar_cdc_preserves_abstention_when_max_distance_blocks_results():
    retriever = FakeRetriever(default_hits=[_hit("c1", "Art. 1", 1, "Texto")])
    result = buscar_cdc_core(
        BuscarCdcInput(consulta="Pergunta fora de escopo sobre bolo de cenoura", top_k=3),
        retriever=retriever,
        max_distance=0.45,
    )
    assert result["status"] == "sem_resultados"
    assert result["fontes"] == []
    assert "Abstenha-se" in result["aviso"]


# --------------------------------------------------------------------------- extrair_fatos_caso
def test_extrair_fatos_caso_cenario_a_completo():
    store = CaseSheetStore()
    fatos = FatosCaso(
        tipo_bem=TipoBem.PRODUTO,
        duravel=True,
        canal_compra=CanalCompra.INTERNET,
        data_recebimento=date(2026, 12, 1),
        descricao_problema="Celular não liga desde que chegou.",
        houve_dano_saude_seguranca=False,
        contato_previo_fornecedor=False,
    )
    res = extrair_fatos_caso_core(fatos, case_sheet_store=store)
    assert res["classificacao_sugerida"] == ClassificacaoCaso.VICIO.value
    assert res["artigos_sugeridos_para_conferencia"] == ["18", "26", "49"]
    assert res["fatos_faltantes"] == []
    assert res["pode_concluir"] is True


def test_extrair_fatos_caso_cenario_b_incompleto_nao_supoe_datas():
    store = CaseSheetStore()
    fatos = FatosCaso(
        tipo_bem=TipoBem.PRODUTO,
        duravel=True,
        data_compra=date(2026, 12, 1),
        descricao_problema="Comprei há 12 dias e o celular não liga.",
    )
    res = extrair_fatos_caso_core(fatos, case_sheet_store=store)
    assert res["classificacao_sugerida"] == ClassificacaoCaso.VICIO.value
    assert set(res["fatos_faltantes"]) == {
        "canal_compra",
        "data_recebimento",
        "contato_previo_fornecedor",
    }
    assert res["ficha_atualizada"]["data_recebimento"] is None
    assert res["pode_concluir"] is False

    # Turno 2: usuário completa os dados e novos valores são mesclados sem perder os anteriores
    res2 = extrair_fatos_caso_core(
        FatosCaso(
            canal_compra=CanalCompra.LOJA_FISICA,
            data_recebimento=date(2026, 12, 1),
            contato_previo_fornecedor=True,
        ),
        case_sheet_store=store,
    )
    assert res2["ficha_atualizada"]["descricao_problema"] == "Comprei há 12 dias e o celular não liga."
    assert res2["fatos_faltantes"] == ["data_contato_previo"]
    assert res2["pode_concluir"] is False


def test_extrair_fatos_caso_classifica_categorias_principais():
    fato = extrair_fatos_caso_core(
        FatosCaso(
            tipo_bem=TipoBem.PRODUTO,
            descricao_problema="A panela de pressão explodiu e causou queimadura.",
            houve_dano_saude_seguranca=True,
        )
    )
    assert fato["classificacao_sugerida"] == ClassificacaoCaso.FATO_DO_PRODUTO.value
    assert "12" in fato["artigos_sugeridos_para_conferencia"]
    assert "27" in fato["artigos_sugeridos_para_conferencia"]

    arrep = extrair_fatos_caso_core(
        FatosCaso(
            tipo_bem=TipoBem.PRODUTO,
            canal_compra=CanalCompra.INTERNET,
            descricao_problema="Comprei um tênis pelo site, mas me arrependi e quero desistir.",
        )
    )
    assert arrep["classificacao_sugerida"] == ClassificacaoCaso.ARREPENDIMENTO.value
    assert arrep["artigos_sugeridos_para_conferencia"] == ["49"]

    cobranca = extrair_fatos_caso_core(
        FatosCaso(descricao_problema="Fui cobrado indevidamente em dobro na fatura.")
    )
    assert cobranca["classificacao_sugerida"] == ClassificacaoCaso.COBRANCA_INDEVIDA.value
    assert cobranca["artigos_sugeridos_para_conferencia"] == ["42"]

    negat = extrair_fatos_caso_core(
        FatosCaso(descricao_problema="Meu nome foi negativado no Serasa sem aviso prévio.")
    )
    assert negat["classificacao_sugerida"] == ClassificacaoCaso.NEGATIVACAO.value
    assert negat["artigos_sugeridos_para_conferencia"] == ["43"]


@pytest.mark.parametrize(
    "descricao",
    [
        "Não tem defeito, mas me arrependi e quero desistir da compra.",
        "O produto veio sem defeito algum, porém quero devolver.",
        "Não apresenta nenhum vício ou problema, mas mudei de ideia e quero cancelar a compra.",
    ],
)
def test_extrair_fatos_caso_defeito_negado_nao_vira_vicio(descricao: str):
    res = extrair_fatos_caso_core(
        FatosCaso(
            tipo_bem=TipoBem.PRODUTO,
            duravel=True,
            canal_compra=CanalCompra.INTERNET,
            data_recebimento=date(2026, 12, 10),
            descricao_problema=descricao,
            houve_dano_saude_seguranca=False,
            contato_previo_fornecedor=False,
        )
    )
    assert res["classificacao_sugerida"] == ClassificacaoCaso.ARREPENDIMENTO.value
    assert res["artigos_sugeridos_para_conferencia"] == ["49"]


# --------------------------------------------------------------------------- calcular_prazo
def test_calcular_prazo_cenario_a_arrependimento_vencido_e_decadencia_ativa():
    art49 = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_49_ARREPENDIMENTO,
            data_recebimento=date(2026, 12, 1),
            data_referencia=date(2026, 12, 13),
        )
    )
    assert art49["ok"] is True
    assert art49["data_limite"] == "2026-12-08"
    assert art49["dias_restantes"] == -5
    assert art49["dias_atraso"] == 5
    assert art49["dentro_do_prazo"] is False
    assert art49["status"] == "vencido"

    art26 = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_26_II_VICIO_DURAVEL,
            data_recebimento=date(2026, 12, 1),
            data_referencia=date(2026, 12, 13),
        )
    )
    assert art26["ok"] is True
    assert art26["data_limite"] == "2027-03-01"
    assert art26["dias_restantes"] == 78
    assert art26["dentro_do_prazo"] is True
    assert art26["status"] == "dentro_do_prazo"


def test_calcular_prazo_dia_exato_do_vencimento_e_um_dia_depois():
    exato = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_49_ARREPENDIMENTO,
            data_recebimento=date(2026, 12, 1),
            data_referencia=date(2026, 12, 8),
        )
    )
    assert exato["dias_restantes"] == 0
    assert exato["dentro_do_prazo"] is True
    assert exato["status"] == "vence_hoje"

    depois = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_49_ARREPENDIMENTO,
            data_recebimento=date(2026, 12, 1),
            data_referencia=date(2026, 12, 9),
        )
    )
    assert depois["dias_restantes"] == -1
    assert depois["dentro_do_prazo"] is False
    assert depois["status"] == "vencido"


def test_calcular_prazo_ano_bissexto_dias_e_cinco_anos():
    # Fevereiro de 2024 tem 29 dias -> 20/02 + 30 dias = 21/03
    bissexto_30d = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_26_I_VICIO_NAO_DURAVEL,
            data_recebimento=date(2024, 2, 20),
            data_referencia=date(2024, 3, 1),
        )
    )
    assert bissexto_30d["data_limite"] == "2024-03-21"
    assert bissexto_30d["dias_restantes"] == 20

    # Fevereiro de 2025 tem 28 dias -> 20/02 + 30 dias = 22/03
    comum_30d = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_26_I_VICIO_NAO_DURAVEL,
            data_recebimento=date(2025, 2, 20),
            data_referencia=date(2025, 3, 1),
        )
    )
    assert comum_30d["data_limite"] == "2025-03-22"

    # 29/02/2024 + 5 anos (Art. 27) -> 28/02/2029 com premissa explícita
    cinco_anos = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_27_FATO_PRODUTO,
            data_ciencia_defeito=date(2024, 2, 29),
            data_referencia=date(2026, 12, 20),
        )
    )
    assert cinco_anos["ok"] is True
    assert cinco_anos["data_limite"] == "2029-02-28"
    assert any("29/02/2024" in p for p in cinco_anos["premissas"])


def test_calcular_prazo_vicio_aparente_vs_oculto_e_causa_obstativa():
    # Vício aparente não aceita data_compra no lugar de data_recebimento
    sem_recebimento = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_26_II_VICIO_DURAVEL,
            data_compra=date(2026, 12, 1),
            data_referencia=date(2026, 12, 13),
        )
    )
    assert sem_recebimento["ok"] is False
    assert sem_recebimento["campo_faltante"] == "data_recebimento"

    # Vício oculto conta da ciência do defeito (§ 3º) e registra obstrução (§ 2º, I)
    oculto = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_26_II_VICIO_DURAVEL,
            data_ciencia_defeito=date(2026, 12, 1),
            data_referencia=date(2026, 12, 13),
            vicio_oculto=True,
            reclamacao_pendente_sem_resposta=True,
        )
    )
    assert oculto["ok"] is True
    assert "§ 3º" in oculto["artigo_base"]
    assert any("§ 2º, I" in obs for obs in oculto["observacoes"])


def test_calcular_prazo_decadencia_obstada_vs_reclamacao_tardia():
    # Produto não durável recebido em 01/10/2026 -> data_limite = 31/10/2026.
    # Reclamação feita em 20/10/2026 (dentro do prazo), ainda sem resposta em 13/12/2026 -> decadência obstada!
    obstada = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_26_I_VICIO_NAO_DURAVEL,
            data_recebimento=date(2026, 10, 1),
            data_contato_previo=date(2026, 10, 20),
            data_referencia=date(2026, 12, 13),
            reclamacao_pendente_sem_resposta=True,
        )
    )
    assert obstada["ok"] is True
    assert obstada["data_limite"] == "2026-10-31"
    assert obstada["status"] == "decadencia_obstada"
    assert obstada["decadencia_obstada"] is True
    assert obstada["dentro_do_prazo"] is True
    assert obstada["dias_atraso"] == 0

    # Reclamação feita em 10/11/2026 (após data_limite 31/10/2026) -> não obsta decadência, segue vencido
    tardia = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_26_I_VICIO_NAO_DURAVEL,
            data_recebimento=date(2026, 10, 1),
            data_contato_previo=date(2026, 11, 10),
            data_referencia=date(2026, 12, 13),
            reclamacao_pendente_sem_resposta=True,
        )
    )
    assert tardia["ok"] is True
    assert tardia["status"] == "vencido"
    assert tardia["decadencia_obstada"] is False
    assert tardia["dentro_do_prazo"] is False
    assert tardia["dias_atraso"] > 0


def test_calcular_prazo_art_18_e_art_43():
    art18 = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_18_P1_SANAR_VICIO,
            data_contato_previo=date(2026, 11, 10),
            data_referencia=date(2026, 12, 13),
        )
    )
    assert art18["ok"] is True
    assert art18["data_limite"] == "2026-12-10"
    assert art18["status"] == "vencido"

    art43 = calcular_prazo_core(
        PrazoInput(
            regra=RegraPrazo.ART_43_P1_CADASTRO_NEGATIVO,
            data_ciencia_defeito=date(2020, 6, 1),
            data_referencia=date(2026, 12, 13),
        )
    )
    assert art43["ok"] is True
    assert art43["data_limite"] == "2025-06-01"
    assert art43["dentro_do_prazo"] is False


# --------------------------------------------------------------------------- gerar_reclamacao e segurança (R4)
def test_gerar_reclamacao_grava_markdown_sanitizado_no_diretorio_permitido(tmp_path: Path):
    params = ReclamacaoInput(
        nome_arquivo="Reclamação Celular João!",
        fornecedor="Loja Exemplo S.A.",
        consumidor_nome="Maria Fictícia",
        resumo_fatos="Celular entregue em 01/12/2026 não liga desde o primeiro uso.",
        classificacao=ClassificacaoCaso.VICIO,
        artigos_fundamento=["Art. 18, § 1º", "Art. 26, II"],
        pedido_consumidor="Conserto no prazo legal de 30 dias ou restituição integral.",
        prazo_informado="Decadência de 90 dias até 01/03/2027 (dentro do prazo).",
        valor_envolvido=1899.90,
        data_recebimento=date(2026, 12, 1),
    )
    res = gerar_reclamacao_core(params, output_dir=tmp_path, reference_date=date(2026, 12, 13))
    assert res["ok"] is True
    assert res["arquivo"] == "reclamacao_celular_joao.md"
    written = tmp_path / "reclamacao_celular_joao.md"
    assert written.exists()
    content = written.read_text(encoding="utf-8")
    assert "Loja Exemplo S.A." in content
    assert "Art. 18, § 1º" in content
    assert "R$ 1.899,90" in content
    assert "Aviso educacional" in content


@pytest.mark.parametrize(
    "malicious_name",
    [
        "../fora.md",
        "../../etc/passwd",
        "sub/arquivo.md",
        r"sub\arquivo.md",
        "C:evil.md",
        ".oculto.md",
        "arquivo\x00.md",
        "!!!.md",
        "   ",
    ],
)
def test_sanitize_and_schema_block_path_traversal(malicious_name: str, tmp_path: Path):
    with pytest.raises(ValueError):
        sanitize_output_filename(malicious_name)
    # Nenhum arquivo deve ter sido criado no diretório pai ou no tmp_path
    assert list(tmp_path.iterdir()) == []

    if malicious_name not in {".oculto.md", "!!!.md"}:
        with pytest.raises(ValidationError):
            ReclamacaoInput(
                nome_arquivo=malicious_name,
                fornecedor="Loja X",
                resumo_fatos="Produto apresentou vício logo após o recebimento.",
                classificacao=ClassificacaoCaso.VICIO,
                artigos_fundamento=["Art. 18"],
                pedido_consumidor="Reparo ou substituição do produto.",
            )


# --------------------------------------------------------------------------- Integração LangChain StructuredTool
def test_create_cdc_tools_returns_four_langchain_tools_and_invokes_cleanly(tmp_path: Path):
    retriever = FakeRetriever(default_hits=[_hit("c18", "Art. 18", 6, "Art. 18 texto.")])
    registry = SourceRegistry()
    store = CaseSheetStore()

    tools = create_cdc_tools(
        retriever,
        source_registry=registry,
        case_sheet_store=store,
        output_dir=tmp_path,
    )
    by_name = {tool.name: tool for tool in tools}
    assert set(by_name) == {"buscar_cdc", "extrair_fatos_caso", "calcular_prazo", "gerar_reclamacao"}

    out_busca = json.loads(by_name["buscar_cdc"].invoke({"consulta": "vício do produto", "top_k": 3}))
    assert out_busca["status"] == "encontrado"
    assert len(registry) == 1

    out_fatos = json.loads(
        by_name["extrair_fatos_caso"].invoke(
            {
                "tipo_bem": "produto",
                "duravel": True,
                "canal_compra": "internet",
                "data_recebimento": "2026-12-01",
                "descricao_problema": "Celular não liga.",
                "houve_dano_saude_seguranca": False,
                "contato_previo_fornecedor": False,
            }
        )
    )
    assert out_fatos["pode_concluir"] is True
    assert store.sheet.canal_compra == CanalCompra.INTERNET

    out_prazo = json.loads(
        by_name["calcular_prazo"].invoke(
            {
                "regra": "art_26_ii_vicio_duravel",
                "data_recebimento": "2026-12-01",
                "data_referencia": "2026-12-13",
            }
        )
    )
    assert out_prazo["dentro_do_prazo"] is True

    out_rec = json.loads(
        by_name["gerar_reclamacao"].invoke(
            {
                "nome_arquivo": "caso_teste.md",
                "fornecedor": "Loja Teste",
                "resumo_fatos": "Celular entregue com defeito e não liga.",
                "classificacao": "vicio",
                "artigos_fundamento": ["Art. 18, § 1º"],
                "pedido_consumidor": "Conserto ou restituição do valor.",
            }
        )
    )
    assert out_rec["status"] == "gravado"
    assert (tmp_path / "caso_teste.md").exists()
