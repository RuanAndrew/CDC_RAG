"""Consolida as notas da revisão cega (rubrica 0/1/2) cruzando planilha e chave.

Uso após os dois avaliadores preencherem `eval_agent/blind_review_sheet.csv`:
    python eval_agent/score_blind_review.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHEET = ROOT / "eval_agent" / "blind_review_sheet.csv"
DEFAULT_KEY = ROOT / "eval_agent" / "blind_review_key.json"
DEFAULT_OUT = ROOT / "eval_agent" / "blind_review_summary.md"

CRITERIA = (
    ("classificacao", "Classificação (0–2)", "avaliador_a_classificacao_0_2", "avaliador_b_classificacao_0_2"),
    ("fatos_faltantes", "Fatos faltantes (0–2)", "avaliador_a_fatos_faltantes_0_2", "avaliador_b_fatos_faltantes_0_2"),
    ("qualidade", "Qualidade geral (0–2)", "avaliador_a_qualidade_0_2", "avaliador_b_qualidade_0_2"),
)


def _parse_score(raw: str | None) -> float | None:
    text = str(raw or "").strip().replace(",", ".")
    if not text:
        return None
    val = float(text)
    if val < 0.0 or val > 2.0:
        raise ValueError(f"Nota fora da rubrica 0–2: {raw!r}")
    return val


def summarize_blind_review(sheet_path: Path, key_path: Path) -> tuple[dict[str, Any], str]:
    """Lê a planilha preenchida e a chave, retornando estatísticas por sistema e tabela Markdown."""
    key_map: dict[str, dict[str, str]] = json.loads(key_path.read_text(encoding="utf-8"))
    by_sys: dict[str, dict[str, list[float]]] = {
        sys_id: {c[0]: [] for c in CRITERIA} for sys_id in ("S1", "S2", "S3")
    }
    exact_agreements = 0
    paired_evals = 0
    total_rows = 0
    filled_rows = 0

    with sheet_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            total_rows += 1
            blind_id = row["blind_id"].strip()
            meta = key_map.get(blind_id)
            if not meta:
                continue
            sys_id = meta["sistema"]
            row_has_any = False
            for crit_key, _, col_a, col_b in CRITERIA:
                sa = _parse_score(row.get(col_a))
                sb = _parse_score(row.get(col_b))
                scores = [s for s in (sa, sb) if s is not None]
                if scores:
                    row_has_any = True
                    by_sys[sys_id][crit_key].append(sum(scores) / len(scores))
                if sa is not None and sb is not None:
                    paired_evals += 1
                    if sa == sb:
                        exact_agreements += 1
            if row_has_any:
                filled_rows += 1

    def _fmt(vals: list[float]) -> str:
        if not vals:
            return "—"
        return f"{sum(vals) / len(vals):.2f} (soma {sum(vals):.1f}, n={len(vals)})"

    lines = [
        "# Consolidação da Revisão Cega (Rubrica 0 / 1 / 2)",
        "",
        f"- **Linhas preenchidas:** {filled_rows}/{total_rows}",
        (
            f"- **Concordância exata entre avaliadores A e B:** "
            f"{(exact_agreements / paired_evals) * 100:.1f}% ({exact_agreements}/{paired_evals})"
            if paired_evals
            else "- **Concordância exata entre avaliadores A e B:** — (ainda sem notas pareadas)"
        ),
        "",
        "| Critério (média 0–2) | S1 (RAG simples) | S2 (RAG reforçado) | S3 (Agente) |",
        "|---|---|---|---|",
    ]
    for crit_key, label, _, _ in CRITERIA:
        lines.append(
            f"| {label} | {_fmt(by_sys['S1'][crit_key])} | "
            f"{_fmt(by_sys['S2'][crit_key])} | {_fmt(by_sys['S3'][crit_key])} |"
        )
    lines.append("")

    stats = {
        "total_rows": total_rows,
        "filled_rows": filled_rows,
        "paired_evals": paired_evals,
        "exact_agreements": exact_agreements,
        "by_system": by_sys,
    }
    return stats, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Consolida notas da revisão cega S1 × S2 × S3.")
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    _, md = summarize_blind_review(args.sheet, args.key)
    args.out.write_text(md, encoding="utf-8")
    print(md)
    print(f"Salvo em: {args.out}")


if __name__ == "__main__":
    main()
