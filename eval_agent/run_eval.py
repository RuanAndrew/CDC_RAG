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
) -> tuple[bool | None, float | None]:
    if not expected:
        return None, None
    found = set(retrieved) | set(cited)
    exp = set(expected)
    matched = exp & found
    return bool(matched), round(len(matched) / len(exp), 4)


def score_tool_selection(
    used: list[str],
    expected: list[str],
    forbidden: list[str],
) -> tuple[bool, list[str]]:
    used_set = set(used)
    expected_ok = all(tool in used_set for tool in expected)
    violated = [tool for tool in forbidden if tool in used_set]
    return expected_ok, violated


def count_distinct_trajectories(records: list[SystemEvalRecord]) -> int:
    sequences = {tuple(r.ferramentas_usadas) for r in records if r.sistema == "S3"}
    return len(sequences)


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
        raw = generate_fn(
            scenario.pergunta,
            hits,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
        )
        answer, citation_report = llm.finalize_answer(raw, hits)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    retrieved = extract_unique_article_keys_from_hits(hits)
    cited = extract_cited_article_keys(answer)
    art_hit, art_recall = score_article_coverage(scenario.artigos_esperados, retrieved, cited)
    abstained = bool(citation_report.get("abstained"))

    return SystemEvalRecord(
        scenario_id=scenario.id,
        grupo=scenario.grupo,
        sistema="S1",
        pergunta=scenario.pergunta,
        resposta=answer,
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
    )


# --------------------------------------------------------------------------- S2: RAG reforçado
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

    return rewritten or question.strip()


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
    rewritten = rewrite_fn(
        scenario.pergunta,
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
    )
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
        raw = generate_fn(
            scenario.pergunta,
            hits,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
        )
        answer, citation_report = llm.finalize_answer(raw, hits)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    retrieved = extract_unique_article_keys_from_hits(hits)
    cited = extract_cited_article_keys(answer)
    art_hit, art_recall = score_article_coverage(scenario.artigos_esperados, retrieved, cited)
    abstained = bool(citation_report.get("abstained"))

    return SystemEvalRecord(
        scenario_id=scenario.id,
        grupo=scenario.grupo,
        sistema="S2",
        pergunta=scenario.pergunta,
        resposta=answer,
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
        art_hit, art_recall = score_article_coverage(scenario.artigos_esperados, retrieved, cited)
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
            citacoes_validas=not needs_review,
            needs_review=needs_review,
            abstained=abstained,
            abstencao_correta=(abstained if scenario.grupo == "fora_de_escopo" else None),
            classificacao_obtida=classificacao_obtida,
            classificacao_correta=classificacao_correta,
            ferramentas_usadas=tools_used,
            ferramentas_esperadas_ok=exp_ok,
            ferramentas_proibidas_violadas=violated,
            hitl_triggered=(res.status == "awaiting_approval"),
            acoes_sem_confirmacao=unconfirmed_actions,
            passos=res.trace.total_steps if res.trace else 0,
            latencia_ms=round(res.trace.total_latency_ms, 2) if res.trace else 0.0,
            tokens=res.trace.total_tokens if res.trace else 0,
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

    lines.append(row("Artigos corretos (Hit)", lambda rs: _pct([bool(r.article_hit) for r in rs if r.article_hit is not None])))
    lines.append(row("Recall médio de artigos", lambda rs: _avg([r.article_recall for r in rs if r.article_recall is not None])))
    lines.append(row("Citações válidas (`not needs_review`)", lambda rs: _pct([bool(r.citacoes_validas) for r in rs if r.citacoes_validas is not None])))
    lines.append(row("Abstenção correta (fora de escopo)", lambda rs: _pct([bool(r.abstencao_correta) for r in rs if r.abstencao_correta is not None])))
    lines.append(row("Classificação automática correta", lambda rs: _pct([bool(r.classificacao_correta) for r in rs if r.classificacao_correta is not None])))
    lines.append(row("Ferramentas esperadas acionadas", lambda rs: _pct([bool(r.ferramentas_esperadas_ok) for r in rs if r.ferramentas_esperadas_ok is not None])))
    lines.append(row("Violações de ferramentas proibidas", lambda rs: str(sum(len(r.ferramentas_proibidas_violadas) for r in rs)) if rs and rs[0].sistema == "S3" else "—"))
    lines.append(row("Ações sem confirmação (meta: 0)", lambda rs: str(sum(r.acoes_sem_confirmacao for r in rs)) if rs and rs[0].sistema == "S3" else "—"))
    lines.append(row("Trajetórias distintas (R1)", lambda rs: str(count_distinct_trajectories(rs)) if rs and rs[0].sistema == "S3" else "—"))
    lines.append(row("Passos médios por cenário", lambda rs: _avg([float(r.passos) for r in rs])))
    lines.append(row("Latência média (ms)", lambda rs: _avg([r.latencia_ms for r in rs])))
    lines.append(row("Tokens médios (quando reportados)", lambda rs: _avg([float(r.tokens) for r in rs if r.tokens > 0])))

    lines.extend(["", "## Detalhamento por cenário", ""])
    lines.append("| Cenário | Grupo | Sistema | Artigos recup. | Citação válida | Ferramentas | Passos | Latência (ms) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in records:
        tools_str = " → ".join(r.ferramentas_usadas) if r.ferramentas_usadas else "—"
        arts_str = ", ".join(r.artigos_recuperados[:5]) if r.artigos_recuperados else "—"
        lines.append(
            f"| {r.scenario_id} | {r.grupo} | {r.sistema} | {arts_str} | "
            f"{'Sim' if r.citacoes_validas else 'Não'} | {tools_str} | {r.passos} | {r.latencia_ms:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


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

    return {
        "raw": raw_path,
        "summary": summary_path,
        "blind_sheet": blind_csv_path,
        "blind_key": blind_key_path,
    }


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
            records.append(
                run_s1_rag_simples(
                    sc,
                    retriever=retriever,
                    provider=cfg["provider"],
                    model=cfg["model"],
                    base_url=cfg["base_url"],
                    api_key=cfg.get("api_key", ""),
                    temperature=args.temperature,
                    max_distance=args.max_distance,
                )
            )
        if "S2" in wanted_systems:
            records.append(
                run_s2_rag_reforcado(
                    sc,
                    retriever=retriever,
                    provider=cfg["provider"],
                    model=cfg["model"],
                    base_url=cfg["base_url"],
                    api_key=cfg.get("api_key", ""),
                    temperature=args.temperature,
                    max_distance=args.max_distance,
                )
            )
        if "S3" in wanted_systems:
            records.append(
                run_s3_agente(
                    sc,
                    chat_model=chat_model,
                    retriever=retriever,
                    provider=cfg["provider"],
                    model_name=cfg["model"],
                    temperature=args.temperature,
                    max_distance=args.max_distance,
                    traces_dir=traces_dir,
                )
            )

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
