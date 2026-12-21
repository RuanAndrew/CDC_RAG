"""Rastreabilidade do agente CDC (R3): log JSONL por execução e formatação para UI."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_TRACES_DIR = Path("data") / "traces"
DEFAULT_MAX_RESULT_CHARS = 1500
_SAFE_RUN_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def truncate_result(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_RESULT_CHARS,
) -> tuple[str, bool, int]:
    """Trunca texto longo indicando explicitamente o tamanho original."""
    raw = str(text or "")
    original_len = len(raw)
    if original_len <= max_chars:
        return raw, False, original_len
    truncated = f"{raw[:max_chars]}... [truncado: {original_len} caracteres no total]"
    return truncated, True, original_len


def extract_token_usage(message: Any) -> tuple[int | None, int | None, int | None]:
    """Extrai (input_tokens, output_tokens, total_tokens) de respostas LangChain."""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        inp = usage.get("input_tokens")
        out = usage.get("output_tokens")
        tot = usage.get("total_tokens")
        if tot is None and isinstance(inp, int) and isinstance(out, int):
            tot = inp + out
        return (
            int(inp) if isinstance(inp, int) else None,
            int(out) if isinstance(out, int) else None,
            int(tot) if isinstance(tot, int) else None,
        )

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict):
            inp = token_usage.get("prompt_tokens") or token_usage.get("input_tokens")
            out = token_usage.get("completion_tokens") or token_usage.get("output_tokens")
            tot = token_usage.get("total_tokens")
            if tot is None and isinstance(inp, int) and isinstance(out, int):
                tot = inp + out
            return (
                int(inp) if isinstance(inp, int) else None,
                int(out) if isinstance(out, int) else None,
                int(tot) if isinstance(tot, int) else None,
            )
    return None, None, None


@dataclass
class TraceStep:
    """Um passo da trajetória do agente (chamada ao modelo, ferramenta ou HITL)."""

    step: int
    kind: str  # "model_call" | "tool_call" | "hitl_interrupt" | "hitl_decision"
    timestamp: str = field(default_factory=utc_now_iso)
    tool_name: str | None = None
    args: dict[str, Any] | None = None
    result: str | None = None
    result_truncated: bool = False
    result_original_length: int = 0
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    status: str = "ok"

    def to_record(self, run_id: str) -> dict[str, Any]:
        payload = asdict(self)
        payload["record_type"] = "step"
        payload["run_id"] = run_id
        return payload


@dataclass
class RunTrace:
    """Trajetória completa de uma execução do agente."""

    run_id: str
    thread_id: str
    user_input: str
    provider: str
    model: str
    temperature: float
    started_at: str = field(default_factory=utc_now_iso)
    finished_at: str = ""
    steps: list[TraceStep] = field(default_factory=list)
    total_latency_ms: float = 0.0
    status: str = "completed"  # "completed" | "awaiting_approval" | "iteration_limit" | "error"
    citation_report: dict[str, Any] = field(default_factory=dict)
    memory_snapshot: dict[str, Any] = field(default_factory=dict)
    trace_file: str | None = None

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def tool_calls_count(self) -> int:
        return sum(1 for s in self.steps if s.kind == "tool_call")

    @property
    def model_calls_count(self) -> int:
        return sum(1 for s in self.steps if s.kind == "model_call")

    @property
    def tools_sequence(self) -> list[str]:
        return [s.tool_name for s in self.steps if s.kind == "tool_call" and s.tool_name]

    @property
    def total_input_tokens(self) -> int:
        return sum(s.input_tokens or 0 for s in self.steps)

    @property
    def total_output_tokens(self) -> int:
        return sum(s.output_tokens or 0 for s in self.steps)

    @property
    def total_tokens(self) -> int:
        explicit = sum(s.total_tokens or 0 for s in self.steps)
        if explicit:
            return explicit
        return self.total_input_tokens + self.total_output_tokens

    def add_step(
        self,
        *,
        kind: str,
        tool_name: str | None = None,
        args: dict[str, Any] | None = None,
        result: str | None = None,
        latency_ms: float = 0.0,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        status: str = "ok",
        max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
    ) -> TraceStep:
        truncated_text: str | None = None
        was_truncated = False
        orig_len = 0
        if result is not None:
            truncated_text, was_truncated, orig_len = truncate_result(
                result, max_chars=max_result_chars
            )
        step_obj = TraceStep(
            step=len(self.steps) + 1,
            kind=kind,
            tool_name=tool_name,
            args=args,
            result=truncated_text,
            result_truncated=was_truncated,
            result_original_length=orig_len,
            latency_ms=round(float(latency_ms), 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            status=status,
        )
        self.steps.append(step_obj)
        return step_obj

    def to_summary_record(self) -> dict[str, Any]:
        return {
            "record_type": "run_summary",
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at or utc_now_iso(),
            "status": self.status,
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "total_steps": self.total_steps,
            "model_calls_count": self.model_calls_count,
            "tool_calls_count": self.tool_calls_count,
            "tools_sequence": self.tools_sequence,
            "total_latency_ms": round(float(self.total_latency_ms), 2),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "citation_report": self.citation_report,
            "memory_snapshot": self.memory_snapshot,
        }


def _safe_run_filename(run_id: str) -> str:
    cleaned = _SAFE_RUN_ID_RE.sub("_", str(run_id or "").strip()).strip("_")
    if not cleaned:
        raise ValueError("run_id inválido para nome de arquivo de trace.")
    return f"{cleaned[:96]}.jsonl"


def write_trace_jsonl(
    trace: RunTrace,
    *,
    traces_dir: Path = DEFAULT_TRACES_DIR,
) -> Path:
    """Grava a trajetória da execução em um arquivo JSONL dedicado em `data/traces/`."""
    base_dir = Path(traces_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    filename = _safe_run_filename(trace.run_id)
    target = (base_dir / filename).resolve()
    if target.parent != base_dir:
        raise ValueError("Caminho de trace fora do diretório permitido.")

    if not trace.finished_at:
        trace.finished_at = utc_now_iso()

    records: list[dict[str, Any]] = [
        {
            "record_type": "run_start",
            "run_id": trace.run_id,
            "thread_id": trace.thread_id,
            "started_at": trace.started_at,
            "user_input": trace.user_input,
            "provider": trace.provider,
            "model": trace.model,
            "temperature": trace.temperature,
        }
    ]
    records.extend(step.to_record(trace.run_id) for step in trace.steps)
    records.append(trace.to_summary_record())

    lines = [json.dumps(rec, ensure_ascii=False, default=str) for rec in records]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    trace.trace_file = str(target)
    return target


def load_trace_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lê todos os registros JSONL de um arquivo de trace."""
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def format_trace_for_ui(trace: RunTrace) -> dict[str, Any]:
    """Estrutura os dados da trajetória para exibição amigável em `st.expander`."""
    tool_steps = [
        {
            "step": s.step,
            "kind": s.kind,
            "tool_name": s.tool_name,
            "args": s.args,
            "result": s.result,
            "result_truncated": s.result_truncated,
            "result_original_length": s.result_original_length,
            "latency_ms": s.latency_ms,
            "status": s.status,
            "input_tokens": s.input_tokens,
            "output_tokens": s.output_tokens,
            "total_tokens": s.total_tokens,
        }
        for s in trace.steps
    ]
    return {
        "run_id": trace.run_id,
        "status": trace.status,
        "total_steps": trace.total_steps,
        "model_calls_count": trace.model_calls_count,
        "tool_calls_count": trace.tool_calls_count,
        "tools_sequence": trace.tools_sequence,
        "total_latency_ms": round(float(trace.total_latency_ms), 2),
        "total_input_tokens": trace.total_input_tokens,
        "total_output_tokens": trace.total_output_tokens,
        "total_tokens": trace.total_tokens,
        "trace_file": trace.trace_file,
        "steps": tool_steps,
    }
