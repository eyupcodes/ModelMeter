"""Export benchmark summaries to JSON, CSV, Markdown and HTML files."""

from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path

from modelmeter.scoring import ProviderSummary


def export_json(summaries: list[ProviderSummary], path: Path) -> None:
    """Save summaries to a JSON file."""
    data = [s.model_dump() for s in summaries]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _neutralise_formula(value: object) -> object:
    """Stop a spreadsheet from running a text cell as a formula.

    Cells starting with ``= + - @`` (or a tab or carriage return) are evaluated by
    Excel and Google Sheets; a leading single quote makes them plain text.
    """
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def export_csv(summaries: list[ProviderSummary], path: Path) -> None:
    """Save summaries to a CSV file.

    Text cells that a spreadsheet would read as a formula get a leading quote.
    """
    if not summaries:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(summaries[0].model_dump().keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow(
                {k: _neutralise_formula(v) for k, v in s.model_dump().items()}
            )


_MARKDOWN_HEADERS = (
    "Rank",
    "Provider",
    "Score",
    "Quality",
    "Failure rate",
    "p50 ms",
    "p95 ms",
    "Cost / test (USD)",
    "First error",
)


def _escape_cell(text: str) -> str:
    """Make arbitrary text safe inside one GitHub-flavoured Markdown table cell."""
    collapsed = re.sub(r"\s+", " ", text).strip()
    escaped = (
        collapsed.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("`", "\\`")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return escaped


def export_markdown(summaries: list[ProviderSummary], path: Path) -> None:
    """Save the leaderboard as a Markdown table, in the order given (best first)."""
    lines = [
        "| " + " | ".join(_MARKDOWN_HEADERS) + " |",
        "|" + "|".join([" --- "] * len(_MARKDOWN_HEADERS)) + "|",
    ]
    for rank, s in enumerate(summaries, start=1):
        cells = (
            str(rank),
            _escape_cell(s.provider_name),
            f"{s.weighted_score:.1f}",
            f"{s.avg_quality:.2f}",
            f"{s.failure_rate * 100:.1f}%",
            f"{s.p50_latency_ms:.0f}",
            f"{s.p95_latency_ms:.0f}",
            f"{s.cost_per_test:.6f}",
            _escape_cell(s.first_error) if s.first_error else "",
        )
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_HTML_STYLE = """\
body{font:15px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:72rem;padding:0 1rem;color:#1f2328}
table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid #d0d7de;padding:.4rem .6rem;text-align:left}
th{background:#f6f8fa}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{background:#e6eaef;border-radius:3px;min-width:6rem}
.bar span{display:block;background:#2da44e;height:.7rem;border-radius:3px}
.err{color:#cf222e}
"""

_HTML_HEADERS = _MARKDOWN_HEADERS


def _html_row(rank: int, s: ProviderSummary) -> str:
    score = min(max(s.weighted_score, 0.0), 100.0)
    error = html.escape(s.first_error) if s.first_error else ""
    cells = (
        f'<td class="num">{rank}</td>',
        f"<td>{html.escape(s.provider_name)}</td>",
        f'<td class="num">{s.weighted_score:.1f}'
        f'<div class="bar"><span style="width:{score:.1f}%"></span></div></td>',
        f'<td class="num">{s.avg_quality:.2f}</td>',
        f'<td class="num">{s.failure_rate * 100:.1f}%</td>',
        f'<td class="num">{s.p50_latency_ms:.0f}</td>',
        f'<td class="num">{s.p95_latency_ms:.0f}</td>',
        f'<td class="num">{s.cost_per_test:.6f}</td>',
        f'<td class="err">{error}</td>',
    )
    return "<tr>" + "".join(cells) + "</tr>"


def export_html(summaries: list[ProviderSummary], path: Path) -> None:
    """Save the leaderboard as one self-contained HTML file, best provider first.

    The page has inline CSS only (no scripts, no external requests) and every
    provider name and error message is HTML-escaped.
    """
    head = "".join(f"<th>{html.escape(h)}</th>" for h in _HTML_HEADERS)
    rows = "\n".join(_html_row(rank, s) for rank, s in enumerate(summaries, start=1))
    document = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>ModelMeter leaderboard</title>\n"
        f"<style>\n{_HTML_STYLE}</style>\n</head>\n<body>\n"
        "<h1>ModelMeter leaderboard</h1>\n"
        f"<table>\n<thead><tr>{head}</tr></thead>\n<tbody>\n{rows}\n</tbody>\n</table>\n"
        "</body>\n</html>\n"
    )
    path.write_text(document, encoding="utf-8")
