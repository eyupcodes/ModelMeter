"""Tests for exporting benchmark summaries to JSON and CSV."""

from __future__ import annotations

import csv
import json

import pytest

from modelmeter.export import export_csv, export_html, export_json, export_markdown
from modelmeter.scoring import ProviderSummary


def test_export_json_and_csv(tmp_path) -> None:
    summaries = [
        ProviderSummary(
            provider_name="p1",
            total_calls=2,
            successful_calls=2,
            avg_quality=1.0,
            p50_latency_ms=100.0,
            p95_latency_ms=150.0,
            total_tokens=100,
            cost_per_test=0.001,
            failure_rate=0.0,
            weighted_score=95.5,
        )
    ]

    json_path = tmp_path / "out.json"
    export_json(summaries, json_path)
    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json) == 1
    assert loaded_json[0]["provider_name"] == "p1"
    assert loaded_json[0]["weighted_score"] == 95.5

    csv_path = tmp_path / "out.csv"
    export_csv(summaries, csv_path)
    with csv_path.open(encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 1
    assert reader[0]["provider_name"] == "p1"
    assert float(reader[0]["weighted_score"]) == 95.5


def test_exports_include_first_error(tmp_path) -> None:
    summaries = [ProviderSummary(provider_name="p1", first_error="HTTP 401")]

    export_json(summaries, tmp_path / "out.json")
    export_csv(summaries, tmp_path / "out.csv")

    loaded = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert loaded[0]["first_error"] == "HTTP 401"
    with (tmp_path / "out.csv").open(encoding="utf-8") as f:
        assert list(csv.DictReader(f))[0]["first_error"] == "HTTP 401"


def test_export_markdown_table_in_given_order(tmp_path) -> None:
    summaries = [
        ProviderSummary(
            provider_name="best",
            weighted_score=91.26,
            avg_quality=1.0,
            failure_rate=0.25,
            p50_latency_ms=120.4,
            p95_latency_ms=300.6,
            cost_per_test=0.0012345,
            first_error="HTTP 500",
        ),
        ProviderSummary(provider_name="second", weighted_score=40.0),
    ]
    path = tmp_path / "out.md"

    export_markdown(summaries, path)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("| Rank | Provider | Score |")
    assert lines[1].count("---") == 9
    assert (
        lines[2]
        == "| 1 | best | 91.3 | 1.00 | 25.0% | 120 | 301 | 0.001234 | HTTP 500 |"
    )
    assert lines[3].startswith("| 2 | second | 40.0 |")
    assert lines[3].endswith("|  |")


def test_export_markdown_escapes_cell_content(tmp_path) -> None:
    summaries = [
        ProviderSummary(
            provider_name="a|b <i>x</i>",
            first_error="line one\nline | two",
        )
    ]
    path = tmp_path / "out.md"

    export_markdown(summaries, path)

    row = path.read_text(encoding="utf-8").splitlines()[2]
    assert "a\\|b &lt;i&gt;x&lt;/i&gt;" in row
    assert "line one line \\| two" in row
    assert "\n" not in row
    # Escaped pipes aside, the row keeps exactly nine cells.
    assert row.replace("\\|", "").count("|") == 10


def test_export_markdown_empty_summaries_writes_header_only(tmp_path) -> None:
    path = tmp_path / "out.md"

    export_markdown([], path)

    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", "\t", "\r"])
def test_export_csv_neutralises_spreadsheet_formulas(tmp_path, prefix) -> None:
    summaries = [
        ProviderSummary(
            provider_name=f'{prefix}cmd|"x"',
            first_error=f'{prefix}HYPERLINK("http://example.test","x")',
        )
    ]

    export_csv(summaries, tmp_path / "out.csv")

    with (tmp_path / "out.csv").open(encoding="utf-8", newline="") as f:
        row = list(csv.DictReader(f))[0]
    assert row["provider_name"] == f"'{prefix}" + 'cmd|"x"'
    assert row["first_error"] == f"'{prefix}" + 'HYPERLINK("http://example.test","x")'


def test_export_csv_leaves_ordinary_text_and_numbers_alone(tmp_path) -> None:
    summaries = [
        ProviderSummary(
            provider_name="gpt-4o-mini",
            first_error="HTTP 401: bad key",
            avg_quality=0.5,
            weighted_score=-0.0,
        )
    ]

    export_csv(summaries, tmp_path / "out.csv")

    with (tmp_path / "out.csv").open(encoding="utf-8", newline="") as f:
        row = list(csv.DictReader(f))[0]
    assert row["provider_name"] == "gpt-4o-mini"
    assert row["first_error"] == "HTTP 401: bad key"
    assert row["avg_quality"] == "0.5"
    assert row["weighted_score"] == "-0.0"


def test_export_json_keeps_raw_text(tmp_path) -> None:
    summaries = [ProviderSummary(provider_name="p", first_error="=1+1")]

    export_json(summaries, tmp_path / "out.json")

    loaded = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert loaded[0]["first_error"] == "=1+1"


def _summary(name: str, score: float, error: str | None = None) -> ProviderSummary:
    return ProviderSummary(
        provider_name=name,
        total_calls=2,
        successful_calls=1,
        failure_rate=0.5,
        avg_quality=0.75,
        p50_latency_ms=120.0,
        p95_latency_ms=180.0,
        cost_per_test=0.0005,
        weighted_score=score,
        first_error=error,
    )


def test_export_html_lists_providers_in_given_order(tmp_path) -> None:
    out = tmp_path / "report.html"
    export_html([_summary("alpha", 90.0), _summary("beta", 40.0)], out)
    page = out.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert "<script" not in page
    assert "http://" not in page and "https://" not in page
    assert page.index("alpha") < page.index("beta")
    assert "width:90.0%" in page and "width:40.0%" in page
    assert "<th>First error</th>" in page


def test_export_html_escapes_names_and_errors(tmp_path) -> None:
    out = tmp_path / "report.html"
    export_html(
        [_summary("<img src=x onerror=alert(1)>", 50.0, "bad <script>x</script> & co")],
        out,
    )
    page = out.read_text(encoding="utf-8")
    assert "<img" not in page
    assert "<script>x" not in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page
    assert "bad &lt;script&gt;x&lt;/script&gt; &amp; co" in page


def test_export_html_clamps_bar_and_handles_no_providers(tmp_path) -> None:
    out = tmp_path / "report.html"
    export_html([_summary("over", 150.0)], out)
    assert "width:100.0%" in out.read_text(encoding="utf-8")
    export_html([], out)
    assert "<tbody>\n\n</tbody>" in out.read_text(encoding="utf-8")
