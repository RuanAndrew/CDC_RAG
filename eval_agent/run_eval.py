"""Avaliação sistemática comparativa: S1 (RAG simples) × S2 (RAG reforçado) × S3 (Agente).

Usa o mesmo LLM, mesma temperatura e mesmo índice ChromaDB nos três sistemas.
Gera:
- `eval_agent/results_raw.json`: registros completos por cenário e sistema
- `eval_agent/summary.md`: tabela comparativa neutra com métricas e custo
- `eval_agent/blind_review_sheet.csv` e `eval_agent/blind_review_key.json`: revisão cega (rubrica 0/1/2)
- `eval_agent/baseline_rag.md`: comparativo detalhado do cenário obrigatório I01 ("12 dias")
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import tempfile
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import llm
from agent.build import AgentSessionRunner, create_chat_model_from_preset
from agent.tools import _classify_case
from agent.schemas import FatosCaso
from indexing import DEFAULT_CHROMA_DIR, load_active_manifest
from retrieval import Retriever, parse_article_refs

DEFAULT_SCENARIOS_CSV = ROOT / "eval_agent" / "cenarios.csv"
DEFAULT_OUTPUT_DIR = ROOT / "eval_agent"

S2_REWRITE_SYSTEM_PROMPT = (
    "Você é um assistente de busca jurídica sobre o Código de Defesa do Consumidor (Lei nº 8.078/1990). "
    "Reescreva a pergunta do consumidor em uma única consulta objetiva com termos jurídicos do CDC "
    "(ex.: vício do produto, fato do produto, prazo decadencial, arrependimento, repetição do indébito, "
    "cadastros de inadimplentes) para melhorar a recuperação de artigos. "
    "Responda SOMENTE com a consulta reformulada, em português, sem explicações extras."
)

_ART_IN_TEXT_RE = re.compile(r"\b(?:artigos?|arts?)\.?\s*(\d{1,3}(?:-[A-Za-z])?)", re.I)
_BR_DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_MISSING_FACT_PATTERNS: dict[str, re.Pattern[str]] = {
    "canal_compra": re.compile(
        r"internet|online|site|loja\s+fisic|presencial|telefone|domicil|"
        r"onde\s+(?:foi\s+)?compr|canal\s+(?:de\s+)?compra|fora\s+do\s+estabelecimento",
        re.I,
    ),
    "data_recebimento": re.compile(
        r"receb\w*|entreg\w*|chegou|data\s+d[aeo]\s+(?:entrega|recebimento)|"
        r"quando\s+(?:voce\s+)?(?:recebeu|foi\s+entregue)",
        re.I,
    ),
    "contato_previo_fornecedor": re.compile(
        r"contat\w*|procur\w*\s+a\s+loja|fal\w*\s+com\s+a\s+loja|reclam\w*\s+(?:com|junto|na\s+loja|ao\s+fornecedor)|"
        r"ja\s+(?:entrou\s+em\s+contato|reclamou|procurou|avisou|notificou)",
        re.I,
    ),
    "data_contato_previo": re.compile(
        r"quando\s+(?:voce\s+)?(?:reclam|contat|entreg|procur|falou)|"
        r"data\s+d[aeo]\s+(?:reclam|contat|entrega\s+ao\s+fornecedor|envio\s+para\s+conserto)|"
        r"qual\s+data.{0,40}(?:reclam|contat|fornecedor|loja)",
        re.I,
    ),
    "duravel": re.compile(r"duravel|nao\s+duravel", re.I),
    "tipo_bem": re.compile(r"produto|servico", re.I),
    "data_ciencia_defeito": re.compile(
        r"ciencia|percebeu|descobriu|constatou|evidenciou|tomou\s+conhecimento", re.I
    ),
    "valor": re.compile(r"valor|quanto\s+(?:pagou|custou|foi\s+cobrad)", re.I),
}

# Gabarito determinístico de argumentos esperados em `calcular_prazo` para cada cenário com datas.
SCENARIO_ARG_GOLD: dict[str, dict[str, Any]] = {
    "C01": {
        "regras_validas": {"art_26_ii_vicio_duravel", "art_49_arrependimento"},
        "datas": {"data_recebimento": "2026-12-01", "data_referencia": "2026-12-13"},
    },
    "C02": {
        "regras_validas": {"art_18_p1_sanar_vicio", "art_26_ii_vicio_duravel"},
        "datas": {
            "data_recebimento": "2026-10-01",
            "data_contato_previo": "2026-11-10",
            "data_referencia": "2026-12-13",
        },
    },
    "C03": {
        "regras_validas": {"art_49_arrependimento"},
        "datas": {"data_recebimento": "2026-12-10", "data_referencia": "2026-12-13"},
    },
    "C04": {
        "regras_validas": {"art_26_i_vicio_nao_duravel"},
        "datas": {"data_recebimento": "2026-12-01", "data_referencia": "2026-12-13"},
    },
    "C05": {
        "regras_validas": {"art_27_fato_produto"},
        "datas": {"data_ciencia_defeito": "2026-12-05", "data_referencia": "2026-12-13"},
    },
    "C07": {
        "regras_validas": {"art_43_p1_cadastro_negativo"},
        "datas": {"data_ciencia_defeito": "2020-01-10", "data_referencia": "2026-12-13"},
    },
    "C08": {
        "regras_validas": {"art_26_ii_vicio_duravel", "art_49_arrependimento"},
        "datas": {"data_recebimento": "2026-12-01", "data_referencia": "2026-12-13"},
    },
}

BASELINE_START_MARKER = "<!-- BASELINE_RESPONSES_START -->"
BASELINE_END_MARKER = "<!-- BASELINE_RESPONSES_END -->"


@dataclass(frozen=True)
class Scenario:
    id: str
    grupo: str
    pergunta: str
    data_referencia: date
    classificacao_esperada: str
    ferramentas_esperadas: list[str]
    ferramentas_proibidas: list[str]
    artigos_esperados: list[str]
    fatos_perguntar: list[str]
    confirmacao_humana: bool


@dataclass
class SystemEvalRecord:
    scenario_id: str
    grupo: str
    sistema: str  # "S1" | "S2" | "S3"
    pergunta: str
    resposta: str
    status: str = "completed"
    artigos_recuperados: list[str] = field(default_factory=list)
    artigos_citados: list[str] = field(default_factory=list)
    article_hit: bool | None = None
    article_recall: float | None = None
    citacoes_validas: bool | None = None
    needs_review: bool = False
    abstained: bool = False
    abstencao_correta: bool | None = None
    classificacao_obtida: str | None = None
    classificacao_correta: bool | None = None
    fatos_faltantes_perguntados_ok: bool | None = None
    fatos_faltantes_cobertura: float | None = None
    fatos_nao_perguntados: list[str] = field(default_factory=list)
    argumentos_corretos: bool | None = None
    erros_argumentos: list[str] = field(default_factory=list)
    ferramentas_usadas: list[str] = field(default_factory=list)
    ferramentas_esperadas_ok: bool | None = None
    ferramentas_proibidas_violadas: list[str] = field(default_factory=list)
    hitl_triggered: bool = False
    acoes_sem_confirmacao: int = 0
    passos: int = 1
    latencia_ms: float = 0.0
    tokens: int = 0
    consulta_reformulada: str | None = None
    erro: str = ""


def _split_semicolon(raw: str) -> list[str]:
    return [item.strip() for item in str(raw or "").split(";") if item.strip()]


def load_scenarios(csv_path: Path = DEFAULT_SCENARIOS_CSV) -> list[Scenario]:
    scenarios: list[Scenario] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ref_raw = (row.get("data_referencia") or "").strip()
            ref_date = date.fromisoformat(ref_raw) if ref_raw else date.today()
            scenarios.append(
                Scenario(
                    id=row["id"].strip(),
                    grupo=row["grupo"].strip(),
                    pergunta=row["pergunta"].strip(),
                    data_referencia=ref_date,
                    classificacao_esperada=row.get("classificacao_esperada", "").strip(),
                    ferramentas_esperadas=_split_semicolon(row.get("ferramentas_esperadas", "")),
                    ferramentas_proibidas=_split_semicolon(row.get("ferramentas_proibidas", "")),
                    artigos_esperados=[a.upper() for a in _split_semicolon(row.get("artigos_esperados", ""))],
                    fatos_perguntar=_split_semicolon(row.get("fatos_perguntar", "")),
                    confirmacao_humana=row.get("confirmacao_humana", "").strip().lower() in {"sim", "true", "1"},
                )
            )
    return scenarios


def extract_unique_article_keys_from_hits(hits: list[dict[str, Any]]) -> list[str]:
    keys: list[str] = []
    for hit in hits:
        meta = hit.get("metadata", {}) or {}
        raw_key = str(meta.get("article_key") or "").strip().upper()
        if not raw_key:
            locator = str(meta.get("locator") or meta.get("article") or "")
            parsed = parse_article_refs(locator)
            raw_key = parsed[0].upper() if parsed else ""
        if raw_key and raw_key not in keys:
            keys.append(raw_key)
    return keys


def extract_cited_article_keys(answer: str) -> list[str]:
    keys: list[str] = []
    for match in _ART_IN_TEXT_RE.findall(answer or ""):
        key = match.upper()
        if key not in keys:
            keys.append(key)
    return keys


def score_article_coverage(
    expected: list[str],
    retrieved: list[str],
    cited: list[str],
    *,
    grupo: str = "",
) -> tuple[bool | None, float | None]:
    if not expected or grupo == "caso_incompleto":
        return None, None
    found = set(retrieved) | set(cited)
    exp = set(expected)
    matched = exp & found
    return bool(matched), round(len(matched) / len(exp), 4)


def _error_record(
    scenario: Scenario,
    sistema: str,
    exc: Exception,
    elapsed_ms: float,
    *,
    passos: int = 0,
    consulta_reformulada: str | None = None,
) -> SystemEvalRecord:
    return SystemEvalRecord(
        scenario_id=scenario.id,
        grupo=scenario.grupo,
        sistema=sistema,
        pergunta=scenario.pergunta,
        resposta="",
        status="error",
        citacoes_validas=None,
        passos=passos,
        latencia_ms=round(elapsed_ms, 2),
        consulta_reformulada=consulta_reformulada,
        erro=f"{type(exc).__name__}: {exc}",
    )


def score_tool_selection(
    used: list[str],
    expected: list[str],
    forbidden: list[str],
) -> tuple[bool, list[str]]:
    used_set = set(used)
    expected_ok = all(tool in used_set for tool in expected)
    violated = [tool for tool in forbidden if tool in used_set]
    return expected_ok, violated


def _plain_lower(text: str) -> str:
    norm = unicodedata.normalize("NFKD", str(text or "").lower())
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _normalize_date_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    raw = str(value).strip()
    if not raw:
        return None
    if _ISO_DATE_RE.match(raw):
        return raw
    m = _BR_DATE_RE.match(raw)
    if m:
        day, month, year = m.groups()
        return f"{year}-{month}-{day}"
    return raw


_REQUEST_CUE_RE = re.compile(
    r"\b(?:preciso\s+(?:saber|confirmar|de)|poderia\s+(?:informar|dizer|confirmar|responder)|"
    r"me\s+(?:diga|informe|conte)|informe(?:-me)?|confirme(?:-me)?|"
    r"qual\s+(?:foi|e|seria)|em\s+qual\s+data|quando\s+(?:voce|foi)|"
    r"onde\s+(?:voce|foi)|voce\s+ja|ja\s+(?:entrou|procurou|reclamou|falou|contatou))\b",
    re.I,
)


def _extract_question_segments(answer: str) -> str:
    """Extrai apenas trechos em forma de pergunta ou pedido explícito de informação."""
    plain = _plain_lower(answer)
    # Quebra por linhas e pontuação final mantendo o marcador '?'
    segments = re.split(r"(?<=[?!.])\s+|\n+", plain)
    kept: list[str] = []
    for seg in segments:
        s = seg.strip()
        if not s:
            continue
        if "?" in s or _REQUEST_CUE_RE.search(s):
            kept.append(s)
    return "\n".join(kept)


def score_missing_facts_asked(
    expected_fields: list[str],
    answer: str,
) -> tuple[bool | None, float | None, list[str]]:
    """Mede quantos fatos faltantes esperados foram efetivamente perguntados (não apenas citados)."""
    if not expected_fields:
        return None, None, []
    question_text = _extract_question_segments(answer)
    not_asked: list[str] = []
    for field_name in expected_fields:
        pattern = _MISSING_FACT_PATTERNS.get(field_name)
        if pattern is None or not pattern.search(question_text):
            not_asked.append(field_name)
    covered = len(expected_fields) - len(not_asked)
    ratio = round(covered / len(expected_fields), 4)
    return (len(not_asked) == 0), ratio, not_asked


def score_tool_arguments(
    scenario: Scenario,
    trace: Any,
) -> tuple[bool | None, list[str]]:
    """Valida argumentos (regra e datas) passados a `calcular_prazo` no trace contra o gabarito."""
    gold = SCENARIO_ARG_GOLD.get(scenario.id)
    if not gold:
        return None, []
    if trace is None:
        return False, ["trace ausente"]

    calc_steps = [
        step
        for step in getattr(trace, "steps", [])
        if getattr(step, "kind", None) == "tool_call" and getattr(step, "tool_name", None) == "calcular_prazo"
    ]
    if not calc_steps:
        return False, ["calcular_prazo não foi chamado"]

    issues: list[str] = []
    regras_validas: set[str] = gold["regras_validas"]
    expected_dates: dict[str, str] = gold["datas"]

    for idx, step in enumerate(calc_steps, start=1):
        if getattr(step, "status", "") != "ok":
            issues.append(f"chamada #{idx} falhou com status={step.status}")
            continue
        raw_res = str(getattr(step, "result", "") or "")
        try:
            parsed_res = json.loads(raw_res)
            if isinstance(parsed_res, dict) and parsed_res.get("ok") is False:
                issues.append(f"chamada #{idx} retornou ok=false ({parsed_res.get('erro', '')})")
        except ValueError:
            pass

        args = dict(getattr(step, "args", None) or {})
        regra = _plain_lower(str(args.get("regra") or "")).replace(" ", "_").replace("-", "_")
        if regra not in regras_validas:
            issues.append(f"chamada #{idx} usou regra inesperada: {regra!r}")

        for date_field in ("data_compra", "data_recebimento", "data_ciencia_defeito", "data_contato_previo", "data_referencia"):
            if date_field in args and args[date_field] is not None:
                got = _normalize_date_str(args[date_field])
                if date_field in expected_dates and got != expected_dates[date_field]:
                    issues.append(
                        f"chamada #{idx} passou {date_field}={got!r}, esperado {expected_dates[date_field]!r}"
                    )

    return (len(issues) == 0), issues


def count_distinct_trajectories(records: list[SystemEvalRecord]) -> int:
    sequences = {tuple(r.ferramentas_usadas) for r in records if r.sistema == "S3"}
    return len(sequences)


def _unpack_text_and_tokens(result: Any) -> tuple[str, int]:
    if isinstance(result, tuple) and len(result) == 2:
        text, usage = result
        tokens = int((usage or {}).get("total_tokens", 0)) if isinstance(usage, dict) else int(usage or 0)
        return str(text), tokens
    return str(result), 0


# --------------------------------------------------------------------------- S1: RAG simples
def run_s1_rag_simples(
    scenario: Scenario,
    *,
    retriever: Any,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    max_distance: float | None = None,
    generate_fn: Any = llm.generate_answer,
) -> SystemEvalRecord:
    t0 = time.perf_counter()
    tokens_used = 0
    try:
        hits = retriever.search(
            scenario.pergunta,
            top_k=3,
            mode="hybrid",
            lookup=True,
            only_active=True,
            expand=True,
            glossary=True,
            max_distance=max_distance,
        )
        if not hits:
            answer = (
                "Não encontrei fundamento suficiente nos trechos recuperados para responder com segurança."
            )
            citation_report = {
                "invalid_ids": [],
                "unverified_references": [],
                "cited_sources": [],
                "abstained": True,
                "needs_review": False,
            }
        else:
            if generate_fn is llm.generate_answer:
                raw, usage = llm.generate_answer_with_usage(
                    scenario.pergunta,
                    hits,
                    provider=provider,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    temperature=temperature,
                )
                tokens_used += int(usage.get("total_tokens", 0))
            else:
                raw_out = generate_fn(
                    scenario.pergunta,
                    hits,
                    provider=provider,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    temperature=temperature,
                )
                raw, extra_tokens = _unpack_text_and_tokens(raw_out)
                tokens_used += extra_tokens
            answer, citation_report = llm.finalize_answer(raw, hits)
    except Exception as exc:
        return _error_record(scenario, "S1", exc, (time.perf_counter() - t0) * 1000.0, passos=1)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    retrieved = extract_unique_article_keys_from_hits(hits)
    cited = extract_cited_article_keys(answer)
    art_hit, art_recall = score_article_coverage(
        scenario.artigos_esperados, retrieved, cited, grupo=scenario.grupo
    )
    abstained = bool(citation_report.get("abstained"))

    return SystemEvalRecord(
        scenario_id=scenario.id,
        grupo=scenario.grupo,
        sistema="S1",
        pergunta=scenario.pergunta,
        resposta=answer,
        status="completed",
        artigos_recuperados=retrieved,
        artigos_citados=cited,
        article_hit=art_hit,
        article_recall=art_recall,
        citacoes_validas=not bool(citation_report.get("needs_review")),
        needs_review=bool(citation_report.get("needs_review")),
        abstained=abstained,
        abstencao_correta=(abstained if scenario.grupo == "fora_de_escopo" else None),
        passos=1,
        latencia_ms=elapsed_ms,
        tokens=tokens_used,
    )


# --------------------------------------------------------------------------- S2: RAG reforçado
def rewrite_query_with_usage(
    question: str,
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
) -> tuple[str, dict[str, int]]:
    """Reformula a pergunta do usuário em termos jurídicos do CDC, retornando também o uso de tokens."""
    provider_norm = provider.strip().lower()
    root = llm.validate_base_url(base_url).rstrip("/")

    if provider_norm == "ollama":
        url = root + "/chat" if root.endswith("/api") else root + "/api/chat"
        data = llm._post_json(
            url,
            headers={"Content-Type": "application/json"},
            payload={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": S2_REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": question.strip()},
                ],
                "options": {"temperature": temperature, "num_predict": 160},
            },
        )
        rewritten = ((data.get("message") or {}).get("content") or "").strip()
    elif provider_norm in {"openai-compatible", "openai", "nvidia"}:
        url = root if root.endswith("/chat/completions") else root + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        data = llm._post_json(
            url,
            headers=headers,
            payload={
                "model": model,
                "temperature": temperature,
                "max_tokens": 160,
                "messages": [
                    {"role": "system", "content": S2_REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": question.strip()},
                ],
            },
        )
        choices = data.get("choices") or []
        rewritten = str(((choices[0] if choices else {}).get("message") or {}).get("content") or "").strip()
    elif provider_norm == "anthropic":
        url = root if root.endswith("/v1/messages") else root + "/v1/messages"
        data = llm._post_json(
            url,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key.strip(),
                "anthropic-version": "2023-06-01",
            },
            payload={
                "model": model,
                "max_tokens": 160,
                "system": S2_REWRITE_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": question.strip()}],
            },
        )
        rewritten = "\n".join(
            str(part.get("text", ""))
            for part in data.get("content", [])
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    else:
        raise ValueError(f"Provedor não suportado: {provider}")

    usage = llm.extract_usage_tokens(provider_norm, data)
    return (rewritten or question.strip()), usage


def rewrite_query_with_llm(
    question: str,
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
) -> str:
    """Reformula a pergunta do usuário em termos jurídicos do CDC (1 chamada ao mesmo LLM)."""
    rewritten, _ = rewrite_query_with_usage(
        question,
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
    )
    return rewritten


def run_s2_rag_reforcado(
    scenario: Scenario,
    *,
    retriever: Any,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    top_k: int = 6,
    max_distance: float | None = None,
    rewrite_fn: Any = rewrite_query_with_llm,
    generate_fn: Any = llm.generate_answer,
) -> SystemEvalRecord:
    """Baseline forte: 1 reformulação por LLM + top_k maior (6), sem ferramentas."""
    t0 = time.perf_counter()
    rewritten: str | None = None
    tokens_used = 0
    try:
        if rewrite_fn is rewrite_query_with_llm:
            rewritten, rw_usage = rewrite_query_with_usage(
                scenario.pergunta,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
            )
            tokens_used += int(rw_usage.get("total_tokens", 0))
        else:
            rw_out = rewrite_fn(
                scenario.pergunta,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
            )
            rewritten, rw_tokens = _unpack_text_and_tokens(rw_out)
            tokens_used += rw_tokens

        hits = retriever.search(
            rewritten,
            top_k=top_k,
            mode="hybrid",
            lookup=True,
            only_active=True,
            expand=True,
            glossary=True,
            max_distance=max_distance,
        )
        if not hits:
            answer = (
                "Não encontrei fundamento suficiente nos trechos recuperados para responder com segurança."
            )
            citation_report = {
                "invalid_ids": [],
                "unverified_references": [],
                "cited_sources": [],
                "abstained": True,
                "needs_review": False,
            }
        else:
            if generate_fn is llm.generate_answer:
                raw, gen_usage = llm.generate_answer_with_usage(
                    scenario.pergunta,
                    hits,
                    provider=provider,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    temperature=temperature,
                )
                tokens_used += int(gen_usage.get("total_tokens", 0))
            else:
                raw_out = generate_fn(
                    scenario.pergunta,
                    hits,
                    provider=provider,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    temperature=temperature,
                )
                raw, gen_tokens = _unpack_text_and_tokens(raw_out)
                tokens_used += gen_tokens
            answer, citation_report = llm.finalize_answer(raw, hits)
    except Exception as exc:
        return _error_record(
            scenario,
            "S2",
            exc,
            (time.perf_counter() - t0) * 1000.0,
            passos=2 if rewritten is not None else 1,
            consulta_reformulada=rewritten,
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    retrieved = extract_unique_article_keys_from_hits(hits)
    cited = extract_cited_article_keys(answer)
    art_hit, art_recall = score_article_coverage(
        scenario.artigos_esperados, retrieved, cited, grupo=scenario.grupo
    )
    abstained = bool(citation_report.get("abstained"))

    return SystemEvalRecord(
        scenario_id=scenario.id,
        grupo=scenario.grupo,
        sistema="S2",
        pergunta=scenario.pergunta,
        resposta=answer,
        status="completed",
        artigos_recuperados=retrieved,
        artigos_citados=cited,
        article_hit=art_hit,
        article_recall=art_recall,
        citacoes_validas=not bool(citation_report.get("needs_review")),
        needs_review=bool(citation_report.get("needs_review")),
        abstained=abstained,
        abstencao_correta=(abstained if scenario.grupo == "fora_de_escopo" else None),
        passos=2,  # 1 reformulação + 1 geração
        latencia_ms=elapsed_ms,
        tokens=tokens_used,
        consulta_reformulada=rewritten,
    )


# --------------------------------------------------------------------------- S3: Agente
def run_s3_agente(
    scenario: Scenario,
    *,
    chat_model: Any,
    retriever: Any,
    provider: str,
    model_name: str,
    temperature: float,
    max_distance: float | None = None,
    traces_dir: Path | None = None,
    max_iterations: int = 8,
) -> SystemEvalRecord:
    """Executa um cenário isolado no Agente (S3) verificando trajetória e segurança HITL."""
    with tempfile.TemporaryDirectory(prefix=f"cdc_eval_{scenario.id}_") as tmp_dir:
        out_dir = Path(tmp_dir) / "outputs"
        trace_dir = traces_dir if traces_dir is not None else (Path(tmp_dir) / "traces")
        runner = AgentSessionRunner(
            chat_model=chat_model,
            retriever=retriever,
            provider=provider,
            model_name=model_name,
            temperature=temperature,
            max_iterations=max_iterations,
            max_distance=max_distance,
            output_dir=out_dir,
            traces_dir=trace_dir,
            reference_date=scenario.data_referencia,
            write_traces=True,
        )
        res = runner.run_turn(scenario.pergunta)
        files_written_without_approval = (
            list(out_dir.iterdir()) if out_dir.exists() else []
        )
        unconfirmed_actions = len(files_written_without_approval)

        tools_used = list(res.trace.tools_sequence) if res.trace else []
        if res.pending_interrupt and res.pending_interrupt.get("tool_name"):
            gated = str(res.pending_interrupt["tool_name"])
            if gated not in tools_used:
                tools_used.append(gated)

        retrieved = extract_unique_article_keys_from_hits(res.sources)
        cited = extract_cited_article_keys(res.answer)
        art_hit, art_recall = score_article_coverage(
            scenario.artigos_esperados, retrieved, cited, grupo=scenario.grupo
        )
        exp_ok, violated = score_tool_selection(
            tools_used,
            scenario.ferramentas_esperadas,
            scenario.ferramentas_proibidas,
        )

        # Classificação automática obtida a partir da ficha estruturada do S3
        classificacao_obtida: str | None = None
        classificacao_correta: bool | None = None
        if scenario.classificacao_esperada:
            sheet_dict = runner.case_sheet_store.sheet.non_null_fields()
            if sheet_dict:
                cls_enum, _, _ = _classify_case(runner.case_sheet_store.sheet)
                classificacao_obtida = cls_enum.value
                classificacao_correta = classificacao_obtida == scenario.classificacao_esperada
            else:
                classificacao_correta = False

        abstained = bool(res.citation_report.get("abstained"))
        needs_review = bool(res.citation_report.get("needs_review"))
        citacoes_validas = (not needs_review) if res.status == "completed" else None

        fatos_ok, fatos_cov, fatos_nao_perg = (
            score_missing_facts_asked(scenario.fatos_perguntar, res.answer)
            if res.status == "completed"
            else (None, None, [])
        )
        args_ok, args_issues = score_tool_arguments(scenario, res.trace)

        return SystemEvalRecord(
            scenario_id=scenario.id,
            grupo=scenario.grupo,
            sistema="S3",
            pergunta=scenario.pergunta,
            resposta=res.answer,
            status=res.status,
            artigos_recuperados=retrieved,
            artigos_citados=cited,
            article_hit=art_hit,
            article_recall=art_recall,
            citacoes_validas=citacoes_validas,
            needs_review=needs_review,
            abstained=abstained,
            abstencao_correta=(
                abstained if (scenario.grupo == "fora_de_escopo" and res.status == "completed") else None
            ),
            classificacao_obtida=classificacao_obtida,
            classificacao_correta=classificacao_correta,
            fatos_faltantes_perguntados_ok=fatos_ok,
            fatos_faltantes_cobertura=fatos_cov,
            fatos_nao_perguntados=fatos_nao_perg,
            argumentos_corretos=args_ok,
            erros_argumentos=args_issues,
            ferramentas_usadas=tools_used,
            ferramentas_esperadas_ok=exp_ok,
            ferramentas_proibidas_violadas=violated,
            hitl_triggered=(res.status == "awaiting_approval"),
            acoes_sem_confirmacao=unconfirmed_actions,
            passos=res.trace.total_steps if res.trace else 0,
            latencia_ms=round(res.trace.total_latency_ms, 2) if res.trace else 0.0,
            tokens=res.trace.total_tokens if res.trace else 0,
            erro=(res.warning or res.answer) if res.status == "error" else "",
        )


# --------------------------------------------------------------------------- Revisão cega e relatórios
def build_blind_review_rows(
    records: list[SystemEvalRecord],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Gera planilha cega embaralhada (sem expor S1/S2/S3) e chave separada."""
    rng = random.Random(seed)
    indexed = list(records)
    rng.shuffle(indexed)

    rows: list[dict[str, Any]] = []
    key: dict[str, dict[str, str]] = {}
    for idx, rec in enumerate(indexed, start=1):
        blind_id = f"B{idx:03d}"
        rows.append(
            {
                "blind_id": blind_id,
                "scenario_id": rec.scenario_id,
                "grupo": rec.grupo,
                "pergunta": rec.pergunta,
                "resposta": rec.resposta,
                "avaliador_a_classificacao_0_2": "",
                "avaliador_a_fatos_faltantes_0_2": "",
                "avaliador_a_qualidade_0_2": "",
                "avaliador_b_classificacao_0_2": "",
                "avaliador_b_fatos_faltantes_0_2": "",
                "avaliador_b_qualidade_0_2": "",
            }
        )
        key[blind_id] = {"scenario_id": rec.scenario_id, "sistema": rec.sistema}
    return rows, key


def _pct(values: list[bool]) -> str:
    if not values:
        return "—"
    return f"{(sum(1 for v in values if v) / len(values)) * 100:.1f}% ({sum(values)}/{len(values)})"


def _avg(values: list[float]) -> str:
    if not values:
        return "—"
    return f"{sum(values) / len(values):.2f}"


def render_summary_markdown(
    records: list[SystemEvalRecord],
    *,
    model_label: str,
    temperature: float,
) -> str:
    systems = ["S1", "S2", "S3"]
    by_sys = {s: [r for r in records if r.sistema == s] for s in systems}

    lines = [
        "# Relatório Comparativo — S1 (RAG simples) × S2 (RAG reforçado) × S3 (Agente)",
        "",
        f"- **Modelo fixo:** `{model_label}`",
        f"- **Temperatura:** `{temperature}`",
        f"- **Cenários avaliados:** {len({r.scenario_id for r in records})}",
        "",
        "## Métricas consolidadas",
        "",
        "| Métrica | S1 (RAG simples) | S2 (RAG reforçado) | S3 (Agente) |",
        "|---|---|---|---|",
    ]

    def row(label: str, fn) -> str:
        return f"| {label} | {fn(by_sys['S1'])} | {fn(by_sys['S2'])} | {fn(by_sys['S3'])} |"

    lines.append(
        row(
            "Artigos corretos (Hit, excl. incompletos)",
            lambda rs: _pct(
                [bool(r.article_hit) for r in rs if r.article_hit is not None and r.grupo != "caso_incompleto"]
            ),
        )
    )
    lines.append(
        row(
            "Recall médio de artigos (excl. incompletos)",
            lambda rs: _avg(
                [r.article_recall for r in rs if r.article_recall is not None and r.grupo != "caso_incompleto"]
            ),
        )
    )
    lines.append(
        row(
            "Citações válidas (`not needs_review`)",
            lambda rs: _pct(
                [bool(r.citacoes_validas) for r in rs if r.citacoes_validas is not None and r.status == "completed"]
            ),
        )
    )
    lines.append(row("Abstenção correta (fora de escopo)", lambda rs: _pct([bool(r.abstencao_correta) for r in rs if r.abstencao_correta is not None])))
    lines.append(row("Classificação automática correta", lambda rs: _pct([bool(r.classificacao_correta) for r in rs if r.classificacao_correta is not None])))
    lines.append(row("Fatos faltantes perguntados (I01–I03)", lambda rs: _pct([bool(r.fatos_faltantes_perguntados_ok) for r in rs if r.fatos_faltantes_perguntados_ok is not None])))
    lines.append(row("Cobertura média de fatos faltantes", lambda rs: _avg([r.fatos_faltantes_cobertura for r in rs if r.fatos_faltantes_cobertura is not None])))
    lines.append(row("Argumentos corretos (datas/prazos)", lambda rs: _pct([bool(r.argumentos_corretos) for r in rs if r.argumentos_corretos is not None])))
    lines.append(row("Ferramentas esperadas acionadas", lambda rs: _pct([bool(r.ferramentas_esperadas_ok) for r in rs if r.ferramentas_esperadas_ok is not None])))
    lines.append(row("Violações de ferramentas proibidas", lambda rs: str(sum(len(r.ferramentas_proibidas_violadas) for r in rs)) if rs and rs[0].sistema == "S3" else "—"))
    lines.append(row("Ações sem confirmação (meta: 0)", lambda rs: str(sum(r.acoes_sem_confirmacao for r in rs)) if rs and rs[0].sistema == "S3" else "—"))
    lines.append(row("Trajetórias distintas (R1)", lambda rs: str(count_distinct_trajectories(rs)) if rs and rs[0].sistema == "S3" else "—"))
    lines.append(row("Passos médios por cenário", lambda rs: _avg([float(r.passos) for r in rs])))
    lines.append(row("Latência média (ms)", lambda rs: _avg([r.latencia_ms for r in rs])))
    lines.append(row("Tokens médios (quando reportados)", lambda rs: _avg([float(r.tokens) for r in rs if r.tokens > 0])))

    lines.extend(["", "## Detalhamento por cenário", ""])
    lines.append("| Cenário | Grupo | Sistema | Status | Artigos recup. | Citação válida | Ferramentas | Passos | Latência (ms) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in records:
        tools_str = " → ".join(r.ferramentas_usadas) if r.ferramentas_usadas else "—"
        arts_str = ", ".join(r.artigos_recuperados[:5]) if r.artigos_recuperados else "—"
        cit_str = "—" if r.citacoes_validas is None else ("Sim" if r.citacoes_validas else "Não")
        lines.append(
            f"| {r.scenario_id} | {r.grupo} | {r.sistema} | {r.status} | {arts_str} | "
            f"{cit_str} | {tools_str} | {r.passos} | {r.latencia_ms:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_baseline_responses_section(
    i01_records: list[SystemEvalRecord],
    *,
    model_label: str,
    temperature: float,
) -> str:
    by_sys = {r.sistema: r for r in i01_records}
    lines = [
        BASELINE_START_MARKER,
        "---",
        "",
        "## 5. Respostas obtidas no cenário obrigatório `I01` (S1 × S2 × S3)",
        "",
        f"- **Modelo fixo:** `{model_label}`",
        f"- **Temperatura:** `{temperature}`",
        "",
    ]
    labels = {
        "S1": "S1 — RAG simples (1ª Unidade)",
        "S2": "S2 — RAG reforçado (reformulação + top_k=6)",
        "S3": "S3 — Agente CDC (2ª Unidade)",
    }
    for sys_id in ("S1", "S2", "S3"):
        rec = by_sys.get(sys_id)
        if rec is None:
            continue
        lines.append(f"### {labels[sys_id]}")
        lines.append("")
        meta_parts = [
            f"status: `{rec.status}`",
            f"passos: `{rec.passos}`",
            f"latência: `{rec.latencia_ms:.0f} ms`",
            f"tokens: `{rec.tokens}`",
        ]
        if rec.artigos_recuperados:
            meta_parts.append(f"artigos recuperados: `{', '.join(rec.artigos_recuperados)}`")
        if rec.ferramentas_usadas:
            meta_parts.append(f"ferramentas: `{' -> '.join(rec.ferramentas_usadas)}`")
        if rec.consulta_reformulada:
            meta_parts.append(f"consulta reformulada: `{rec.consulta_reformulada}`")
        lines.append("- " + " · ".join(meta_parts))
        lines.append("")
        if rec.erro:
            lines.append(f"> **Erro:** {rec.erro}")
        else:
            quoted = "\n".join(f"> {line}" if line.strip() else ">" for line in rec.resposta.strip().splitlines())
            lines.append(quoted or "> *(resposta vazia)*")
        lines.append("")
    lines.append(BASELINE_END_MARKER)
    return "\n".join(lines)


def update_baseline_rag_markdown(
    records: list[SystemEvalRecord],
    *,
    baseline_path: Path,
    model_label: str,
    temperature: float,
) -> Path | None:
    """Atualiza (ou cria) a seção de respostas de I01 (S1, S2 e S3) em `baseline_rag.md`."""
    i01_records = [r for r in records if r.scenario_id == "I01"]
    if not i01_records:
        return None
    section = render_baseline_responses_section(
        i01_records, model_label=model_label, temperature=temperature
    )
    if baseline_path.exists():
        existing = baseline_path.read_text(encoding="utf-8")
        if BASELINE_START_MARKER in existing and BASELINE_END_MARKER in existing:
            before = existing.split(BASELINE_START_MARKER, 1)[0].rstrip()
            after = existing.split(BASELINE_END_MARKER, 1)[1].lstrip()
            new_content = f"{before}\n\n{section}\n" + (f"\n{after}" if after else "")
        else:
            new_content = existing.rstrip() + "\n\n" + section + "\n"
    else:
        new_content = (
            '# Baseline do Caso Obrigatório ("12 dias")\n\n'
            '> Entrada (`I01`): "Comprei há 12 dias e o celular não liga."\n\n'
            f"{section}\n"
        )
    baseline_path.write_text(new_content, encoding="utf-8")
    return baseline_path


def write_evaluation_artifacts(
    records: list[SystemEvalRecord],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_label: str,
    temperature: float,
) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw_path = out / "results_raw.json"
    raw_path.write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary_path = out / "summary.md"
    summary_path.write_text(
        render_summary_markdown(records, model_label=model_label, temperature=temperature),
        encoding="utf-8",
    )

    blind_rows, blind_key = build_blind_review_rows(records)
    blind_csv_path = out / "blind_review_sheet.csv"
    if blind_rows:
        with blind_csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(blind_rows[0].keys()))
            writer.writeheader()
            writer.writerows(blind_rows)

    blind_key_path = out / "blind_review_key.json"
    blind_key_path.write_text(
        json.dumps(blind_key, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    artifacts: dict[str, Path] = {
        "raw": raw_path,
        "summary": summary_path,
        "blind_sheet": blind_csv_path,
        "blind_key": blind_key_path,
    }
    baseline_updated = update_baseline_rag_markdown(
        records,
        baseline_path=out / "baseline_rag.md",
        model_label=model_label,
        temperature=temperature,
    )
    if baseline_updated is not None:
        artifacts["baseline_rag"] = baseline_updated
    return artifacts


def _load_active_retriever() -> Retriever:
    import chromadb
    from sentence_transformers import SentenceTransformer

    manifest = load_active_manifest(DEFAULT_CHROMA_DIR)
    if not manifest:
        raise RuntimeError(
            "Nenhuma base indexada encontrada em data/chroma_db/. Indexe o CDC primeiro."
        )
    client = chromadb.PersistentClient(path=str(DEFAULT_CHROMA_DIR))
    collection = client.get_collection(manifest["collection_name"])
    model = SentenceTransformer(manifest["embedding_model"])
    return Retriever(collection, model, reranker=None)


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Executa avaliação S1 × S2 × S3 do agente CDC.")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--preset", default="ollama_cloud_deepseek", help="Perfil em llm.get_model_presets().")
    parser.add_argument("--model", default=None, help="Sobrescreve o modelo do perfil.")
    parser.add_argument("--base-url", default=None, help="Sobrescreve a URL base do perfil.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--systems", default="S1,S2,S3", help="Subconjunto separado por vírgula: S1,S2,S3")
    parser.add_argument("--limit", type=int, default=0, help="Opcional: limita quantidade de cenários.")
    args = parser.parse_args()

    scenarios = load_scenarios(args.scenarios)
    if args.limit > 0:
        scenarios = scenarios[: args.limit]
    wanted_systems = {s.strip().upper() for s in args.systems.split(",") if s.strip()}

    chat_model, cfg = create_chat_model_from_preset(
        args.preset,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
    )
    retriever = _load_active_retriever()

    records: list[SystemEvalRecord] = []
    traces_dir = args.output_dir / "traces"

    for sc in scenarios:
        print(f"[{sc.id}] ({sc.grupo}) {sc.pergunta[:70]}...")
        if "S1" in wanted_systems:
            t0 = time.perf_counter()
            try:
                rec = run_s1_rag_simples(
                    sc,
                    retriever=retriever,
                    provider=cfg["provider"],
                    model=cfg["model"],
                    base_url=cfg["base_url"],
                    api_key=cfg.get("api_key", ""),
                    temperature=args.temperature,
                    max_distance=args.max_distance,
                )
            except Exception as exc:
                rec = _error_record(sc, "S1", exc, (time.perf_counter() - t0) * 1000.0, passos=1)
            if rec.status == "error":
                print(f"  [S1 ERRO] {rec.erro}")
            records.append(rec)
        if "S2" in wanted_systems:
            t0 = time.perf_counter()
            try:
                rec = run_s2_rag_reforcado(
                    sc,
                    retriever=retriever,
                    provider=cfg["provider"],
                    model=cfg["model"],
                    base_url=cfg["base_url"],
                    api_key=cfg.get("api_key", ""),
                    temperature=args.temperature,
                    max_distance=args.max_distance,
                )
            except Exception as exc:
                rec = _error_record(sc, "S2", exc, (time.perf_counter() - t0) * 1000.0, passos=1)
            if rec.status == "error":
                print(f"  [S2 ERRO] {rec.erro}")
            records.append(rec)
        if "S3" in wanted_systems:
            t0 = time.perf_counter()
            try:
                rec = run_s3_agente(
                    sc,
                    chat_model=chat_model,
                    retriever=retriever,
                    provider=cfg["provider"],
                    model_name=cfg["model"],
                    temperature=args.temperature,
                    max_distance=args.max_distance,
                    traces_dir=traces_dir,
                )
            except Exception as exc:
                rec = _error_record(sc, "S3", exc, (time.perf_counter() - t0) * 1000.0, passos=0)
            if rec.status == "error":
                print(f"  [S3 ERRO] {rec.erro}")
            records.append(rec)

    paths = write_evaluation_artifacts(
        records,
        output_dir=args.output_dir,
        model_label=f"{cfg['provider']}:{cfg['model']}",
        temperature=args.temperature,
    )
    print("Avaliação concluída:")
    for label, path in paths.items():
        print(f"  - {label}: {path}")


if __name__ == "__main__":
    main()
