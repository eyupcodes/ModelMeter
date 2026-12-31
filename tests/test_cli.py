"""CLI smoke tests: --help and check subcommands."""

from __future__ import annotations

import subprocess
import sys

import pytest
from typer.testing import CliRunner

from modelmeter import __version__
from modelmeter.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "modelmeter" in result.output.lower()


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "modelmeter" in result.output.lower()


def test_cli_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"modelmeter {__version__}"


def test_cli_version_flag_matches_subcommand() -> None:
    flag = runner.invoke(app, ["--version"])
    sub = runner.invoke(app, ["version"])
    assert flag.output == sub.output


def test_check_missing_file() -> None:
    result = runner.invoke(app, ["check", "--config", "nonexistent.json"])
    assert result.exit_code == 1


def test_check_invalid_config(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"dataset": "tasks.jsonl"}', encoding="utf-8")
    result = runner.invoke(app, ["check", "--config", str(bad)])
    assert result.exit_code == 1


def test_run_missing_config() -> None:
    result = runner.invoke(app, ["run", "--config", "missing.json"])
    assert result.exit_code == 1


def test_run_missing_dataset(tmp_path) -> None:
    cfg = tmp_path / "bench.json"
    cfg.write_text(
        """
        {
          "providers": [{"name": "p1", "base_url": "http://x", "model": "m", "api_key_env": "K"}],
          "dataset": "missing_tasks.jsonl"
        }
        """,
        encoding="utf-8",
    )
    result = runner.invoke(app, ["run", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "dataset file not found" in result.output.lower()


def test_run_end_to_end_with_exports(tmp_path, monkeypatch) -> None:
    import modelmeter.runner as runner_mod
    from modelmeter.providers import BaseProvider, ProviderResponse

    class FakeProvider(BaseProvider):
        def execute(self, prompt: str) -> ProviderResponse:
            return ProviderResponse(
                text="4",
                input_tokens=10,
                output_tokens=5,
                latency_ms=80.0,
            )

    monkeypatch.setattr(
        runner_mod, "get_provider_adapter", lambda cfg: FakeProvider(cfg)
    )

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        '{"id": "t1", "prompt": "2+2?", "expected": "4"}\n', encoding="utf-8"
    )

    cfg_file = tmp_path / "bench.json"
    cfg_file.write_text(
        f"""
        {{
          "providers": [{{"name": "mock-p1", "base_url": "http://x", "model": "m", "api_key_env": "K"}}],
          "dataset": "{tasks_file.name}"
        }}
        """,
        encoding="utf-8",
    )

    out_json = tmp_path / "results.json"
    out_csv = tmp_path / "results.csv"
    out_md = tmp_path / "results.md"
    out_html = tmp_path / "results.html"

    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(cfg_file),
            "--json",
            str(out_json),
            "--csv",
            str(out_csv),
            "--markdown",
            str(out_md),
            "--html",
            str(out_html),
        ],
    )
    assert result.exit_code == 0
    assert "Leaderboard" in result.output
    assert "mock-p1" in result.output
    assert out_json.is_file()
    assert out_csv.is_file()
    markdown_rows = out_md.read_text(encoding="utf-8").splitlines()
    assert markdown_rows[0].startswith("| Rank | Provider |")
    assert markdown_rows[2].startswith("| 1 | mock-p1 |")
    page = out_html.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert "<td>mock-p1</td>" in page


def test_check_rejects_duplicate_provider_names(tmp_path) -> None:
    provider = (
        '{"name": "p1", "base_url": "http://x", "model": "m", "api_key_env": "K"}'
    )
    cfg = tmp_path / "dup.json"
    cfg.write_text(
        f'{{"providers": [{provider}, {provider}], "dataset": "tasks.jsonl"}}',
        encoding="utf-8",
    )
    result = runner.invoke(app, ["check", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "duplicate provider names" in result.output


def test_run_shows_why_calls_failed(tmp_path, monkeypatch) -> None:
    import modelmeter.runner as runner_mod
    from modelmeter.providers import BaseProvider, ProviderResponse

    class FailingProvider(BaseProvider):
        def execute(self, prompt: str) -> ProviderResponse:
            raise ValueError("Missing environment variable 'K' [for p1]")

    monkeypatch.setattr(
        runner_mod, "get_provider_adapter", lambda cfg: FailingProvider(cfg)
    )
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?"}\n', encoding="utf-8"
    )
    cfg_file = tmp_path / "bench.json"
    cfg_file.write_text(
        '{"providers": [{"name": "p1", "base_url": "http://x", "model": "m", '
        '"api_key_env": "K"}], "dataset": "tasks.jsonl"}',
        encoding="utf-8",
    )

    result = runner.invoke(app, ["run", "--config", str(cfg_file)])

    assert result.exit_code == 0
    assert "1/1 calls failed" in result.output
    assert "Missing environment variable 'K' [for p1]" in result.output


def _patch_provider(monkeypatch, fail: bool, latency_ms: float = 1.0) -> None:
    import modelmeter.runner as runner_mod
    from modelmeter.providers import BaseProvider, ProviderResponse

    class Provider(BaseProvider):
        def execute(self, prompt: str) -> ProviderResponse:
            if fail:
                raise ValueError("boom")
            return ProviderResponse(
                text="4", input_tokens=1, output_tokens=1, latency_ms=latency_ms
            )

    monkeypatch.setattr(runner_mod, "get_provider_adapter", lambda cfg: Provider(cfg))


def test_run_max_failure_rate_fails_when_calls_failed(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=True)
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?"}\n', encoding="utf-8"
    )
    cfg = _write_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-failure-rate", "0"]
    )

    assert result.exit_code == 1
    assert "--max-failure-rate" in result.output
    assert "p1 (100.0%)" in result.output


def test_run_max_failure_rate_passes_when_within_limit(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=False)
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?"}\n', encoding="utf-8"
    )
    cfg = _write_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-failure-rate", "0"]
    )

    assert result.exit_code == 0


def test_run_rejects_out_of_range_max_failure_rate(tmp_path) -> None:
    cfg = _write_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-failure-rate", "2"]
    )

    assert result.exit_code == 2


def test_run_min_quality_fails_when_answers_are_wrong(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=False)
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?", "expected": "5"}\n', encoding="utf-8"
    )
    cfg = _write_config(tmp_path)

    result = runner.invoke(app, ["run", "--config", str(cfg), "--min-quality", "0.5"])

    assert result.exit_code == 1
    assert "--min-quality" in result.output
    assert "p1 (0.0%)" in result.output


def test_run_min_quality_passes_at_threshold(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=False)
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?", "expected": "4"}\n', encoding="utf-8"
    )
    cfg = _write_config(tmp_path)

    result = runner.invoke(app, ["run", "--config", str(cfg), "--min-quality", "1"])

    assert result.exit_code == 0


def test_run_min_quality_fails_when_every_call_failed(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=True)
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?"}\n', encoding="utf-8"
    )
    cfg = _write_config(tmp_path)

    result = runner.invoke(app, ["run", "--config", str(cfg), "--min-quality", "0.1"])

    assert result.exit_code == 1


def test_run_rejects_out_of_range_min_quality(tmp_path) -> None:
    cfg = _write_config(tmp_path)

    result = runner.invoke(app, ["run", "--config", str(cfg), "--min-quality", "1.5"])

    assert result.exit_code == 2


def test_run_max_p95_latency_fails_when_provider_is_slow(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=False, latency_ms=250.0)
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?"}\n', encoding="utf-8"
    )
    cfg = _write_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-p95-latency-ms", "100"]
    )

    assert result.exit_code == 1
    assert "--max-p95-latency-ms" in result.output
    assert "p1 (250 ms)" in result.output


def test_run_max_p95_latency_passes_at_limit(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=False, latency_ms=250.0)
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?"}\n', encoding="utf-8"
    )
    cfg = _write_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-p95-latency-ms", "250"]
    )

    assert result.exit_code == 0


def test_run_rejects_non_positive_max_p95_latency(tmp_path) -> None:
    cfg = _write_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-p95-latency-ms", "0"]
    )

    assert result.exit_code == 2


def _write_config(tmp_path, dataset="tasks.jsonl"):
    cfg = tmp_path / "bench.json"
    cfg.write_text(
        '{"providers": [{"name": "p1", "base_url": "http://x", "model": "m",'
        f' "api_key_env": "K"}}], "dataset": "{dataset}"}}',
        encoding="utf-8",
    )
    return cfg


def test_run_empty_dataset(tmp_path) -> None:
    (tmp_path / "tasks.jsonl").write_text("", encoding="utf-8")
    result = runner.invoke(app, ["run", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 1
    assert "dataset is empty" in result.output.lower()


def test_run_unreadable_dataset(tmp_path) -> None:
    (tmp_path / "tasks.jsonl").write_text("not json\n", encoding="utf-8")
    result = runner.invoke(app, ["run", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 1
    assert "failed loading dataset" in result.output.lower()


def test_run_invalid_config(tmp_path) -> None:
    cfg = tmp_path / "bench.json"
    cfg.write_text('{"dataset": "tasks.jsonl"}', encoding="utf-8")
    result = runner.invoke(app, ["run", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "invalid config" in result.output.lower()


def test_run_bad_export_path_fails_before_calling_providers(
    tmp_path, monkeypatch
) -> None:
    import modelmeter.runner as runner_mod

    def boom(cfg):
        raise AssertionError("provider must not be called")

    monkeypatch.setattr(runner_mod, "get_provider_adapter", boom)
    (tmp_path / "tasks.jsonl").write_text('{"id": "t1", "prompt": "p"}\n')
    cfg = str(_write_config(tmp_path))

    missing_dir = tmp_path / "nope" / "out.json"
    result = runner.invoke(app, ["run", "--config", cfg, "--json", str(missing_dir)])
    assert result.exit_code == 1
    assert "directory does not exist" in result.output

    result = runner.invoke(app, ["run", "--config", cfg, "--csv", str(tmp_path)])
    assert result.exit_code == 1
    assert "is a directory" in result.output

    result = runner.invoke(
        app, ["run", "--config", cfg, "--markdown", str(tmp_path / "nope" / "o.md")]
    )
    assert result.exit_code == 1
    assert "directory does not exist" in result.output

    result = runner.invoke(
        app, ["run", "--config", cfg, "--html", str(tmp_path / "nope" / "o.html")]
    )
    assert result.exit_code == 1
    assert "directory does not exist" in result.output

    page = tmp_path / "same.html"
    result = runner.invoke(
        app,
        ["run", "--config", cfg, "--html", str(page), "--markdown", str(page)],
    )
    assert result.exit_code == 1
    assert "point at the same file" in result.output


def test_run_export_write_error_is_reported(tmp_path, monkeypatch) -> None:
    import modelmeter.cli as cli_mod

    monkeypatch.setattr(cli_mod, "run_benchmark", lambda cfg, tasks, **kwargs: [])

    def deny(summaries, path):
        raise PermissionError("denied")

    monkeypatch.setattr(cli_mod, "export_json", deny)
    (tmp_path / "tasks.jsonl").write_text('{"id": "t1", "prompt": "p"}\n')
    out = tmp_path / "out.json"
    result = runner.invoke(
        app,
        ["run", "--config", str(_write_config(tmp_path)), "--json", str(out)],
    )
    assert result.exit_code == 1
    assert "cannot write export" in result.output


def test_leaderboard_shows_provider_names_verbatim(capsys) -> None:
    from modelmeter.cli import print_leaderboard
    from modelmeter.scoring import ProviderSummary

    names = ["gpt[bold red]x", "m[/]odel", "llama[3]-8b"]
    print_leaderboard([ProviderSummary(provider_name=n) for n in names])

    out = capsys.readouterr().out
    for name in names:
        assert name in out


_PROVIDER = '{"name": "p1", "base_url": "http://x", "model": "m", "api_key_env": "K"}'


def _write_config(tmp_path, dataset: str = "tasks.jsonl"):
    cfg = tmp_path / "bench.json"
    cfg.write_text(
        f'{{"providers": [{_PROVIDER}], "dataset": "{dataset}"}}', encoding="utf-8"
    )
    return cfg


def test_check_reports_task_count(tmp_path) -> None:
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "a", "prompt": "hi"}\n{"id": "b", "prompt": "yo"}\n',
        encoding="utf-8",
    )
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 0
    assert "2 task(s)" in result.output


def test_check_fails_on_missing_dataset(tmp_path) -> None:
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 1
    assert "dataset file not found" in result.output.lower()


def test_check_fails_on_invalid_dataset(tmp_path) -> None:
    (tmp_path / "tasks.jsonl").write_text("not json\n", encoding="utf-8")
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 1
    assert "failed loading dataset" in result.output.lower()


def test_check_fails_on_empty_dataset(tmp_path) -> None:
    (tmp_path / "tasks.jsonl").write_text("\n", encoding="utf-8")
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 1
    assert "dataset is empty" in result.output.lower()


def test_check_warns_about_unset_api_key_variable(tmp_path, monkeypatch) -> None:
    (tmp_path / "tasks.jsonl").write_text('{"id": "a", "prompt": "hi"}\n', "utf-8")
    monkeypatch.delenv("K", raising=False)
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 0
    assert "warning: provider 'p1': environment variable K is not set" in result.output


def test_check_is_quiet_when_api_key_variable_is_set(tmp_path, monkeypatch) -> None:
    (tmp_path / "tasks.jsonl").write_text('{"id": "a", "prompt": "hi"}\n', "utf-8")
    monkeypatch.setenv("K", "secret")
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 0
    assert "warning" not in result.output


def test_run_warns_about_unset_api_key_variable(tmp_path, monkeypatch) -> None:
    (tmp_path / "tasks.jsonl").write_text('{"id": "a", "prompt": "hi"}\n', "utf-8")
    monkeypatch.delenv("K", raising=False)
    result = runner.invoke(app, ["run", "--config", str(_write_config(tmp_path))])
    assert "warning: provider 'p1': environment variable K is not set" in result.output
    assert "Failures" in result.output  # the run still proceeds and reports failures


def _progress_setup(monkeypatch):
    import modelmeter.cli as cli_mod
    from modelmeter.config import BenchmarkConfig, ProviderConfig, Task
    from modelmeter.providers import BaseProvider, ProviderResponse

    class Echo(BaseProvider):
        def execute(self, prompt: str) -> ProviderResponse:
            return ProviderResponse(
                text="ok", input_tokens=1, output_tokens=1, latency_ms=1.0
            )

    monkeypatch.setattr("modelmeter.runner.get_provider_adapter", lambda c: Echo(c))
    config = BenchmarkConfig(
        providers=[
            ProviderConfig(name="alpha[x]", base_url="http://x", model="m"),
            ProviderConfig(name="beta", base_url="http://x", model="m"),
        ],
        dataset="tasks.jsonl",
    )
    tasks = [Task(id="t1", prompt="p"), Task(id="t2", prompt="q")]
    return cli_mod, config, tasks


def test_run_with_progress_shows_each_provider_on_a_terminal(monkeypatch) -> None:
    import io

    from rich.console import Console

    cli_mod, config, tasks = _progress_setup(monkeypatch)
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, width=100)
    summaries = cli_mod.run_with_progress(config, tasks, console)
    assert {s.provider_name for s in summaries} == {"alpha[x]", "beta"}
    assert all(s.total_calls == 2 for s in summaries)
    assert "alpha[x]" in buf.getvalue()
    assert "beta" in buf.getvalue()


def test_run_with_progress_is_silent_when_not_a_terminal(monkeypatch) -> None:
    import io

    from rich.console import Console

    cli_mod, config, tasks = _progress_setup(monkeypatch)
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    cli_mod.run_with_progress(config, tasks, console)
    assert buf.getvalue() == ""


def test_check_accepts_absolute_dataset_path(tmp_path) -> None:
    dataset = tmp_path / "data" / "tasks.jsonl"
    dataset.parent.mkdir()
    dataset.write_text('{"id": "t1", "prompt": "hi"}\n', encoding="utf-8")
    config = _write_config(tmp_path, dataset=dataset.as_posix())
    result = runner.invoke(app, ["check", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert "ok" in result.output.lower()


def test_module_entry_point_runs_the_cli() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "modelmeter", "version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("modelmeter ")


def _fail_if_provider_called(monkeypatch) -> None:
    import modelmeter.runner as runner_mod

    def boom(cfg):
        raise AssertionError("provider must not be called")

    monkeypatch.setattr(runner_mod, "get_provider_adapter", boom)


def test_run_export_over_config_or_dataset_fails_before_providers(
    tmp_path, monkeypatch
) -> None:
    _fail_if_provider_called(monkeypatch)
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text('{"id": "t1", "prompt": "p"}\n')
    config = _write_config(tmp_path)
    original_config = config.read_text()

    result = runner.invoke(app, ["run", "-c", str(config), "--json", str(config)])
    assert result.exit_code == 1
    assert "same file as the config" in result.output
    assert config.read_text() == original_config

    result = runner.invoke(app, ["run", "-c", str(config), "--csv", str(dataset)])
    assert result.exit_code == 1
    assert "same file as the dataset" in result.output
    assert dataset.read_text() == '{"id": "t1", "prompt": "p"}\n'


def test_run_two_exports_at_one_path_fail_before_providers(
    tmp_path, monkeypatch
) -> None:
    _fail_if_provider_called(monkeypatch)
    (tmp_path / "tasks.jsonl").write_text('{"id": "t1", "prompt": "p"}\n')
    cfg = str(_write_config(tmp_path))
    out = str(tmp_path / "out.dat")

    result = runner.invoke(app, ["run", "-c", cfg, "--json", out, "--csv", out])
    assert result.exit_code == 1
    assert "--json and --csv point at the same file" in result.output


def test_check_rejects_base_url_without_scheme(tmp_path) -> None:
    (tmp_path / "t.jsonl").write_text('{"id": "a", "prompt": "hi"}\n', encoding="utf-8")
    cfg = tmp_path / "c.json"
    cfg.write_text(
        '{"providers": [{"name": "ollama", "base_url": "localhost:11434/v1", '
        '"model": "m"}], "dataset": "t.jsonl"}',
        encoding="utf-8",
    )
    result = runner.invoke(app, ["check", "--config", str(cfg)])
    assert result.exit_code == 1
    assert "base_url must start with http" in result.output


def test_check_warns_when_api_key_variable_is_blank(tmp_path, monkeypatch) -> None:
    (tmp_path / "tasks.jsonl").write_text('{"id": "a", "prompt": "hi"}\n', "utf-8")
    monkeypatch.setenv("K", "  \n")
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 0
    assert "warning: provider 'p1': environment variable K is not set" in result.output


def test_check_warns_when_api_key_contains_whitespace(tmp_path, monkeypatch) -> None:
    (tmp_path / "tasks.jsonl").write_text('{"id": "a", "prompt": "hi"}\n', "utf-8")
    monkeypatch.setenv("K", "two words")
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 0
    assert "environment variable K contains whitespace or control" in result.output
    assert "two words" not in result.output


def test_check_is_quiet_when_api_key_only_has_a_trailing_newline(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "tasks.jsonl").write_text('{"id": "a", "prompt": "hi"}\n', "utf-8")
    monkeypatch.setenv("K", "secret\n")
    result = runner.invoke(app, ["check", "--config", str(_write_config(tmp_path))])
    assert result.exit_code == 0
    assert "warning" not in result.output


def _write_priced_config(tmp_path, out_json=None):
    cfg = tmp_path / "priced.json"
    cfg.write_text(
        '{"providers": [{"name": "p1", "base_url": "http://x", "model": "m",'
        ' "api_key_env": "K", "input_cost_per_1m": 1000000,'
        ' "output_cost_per_1m": 1000000}], "dataset": "tasks.jsonl"}',
        encoding="utf-8",
    )
    return cfg


def _one_task(tmp_path) -> None:
    (tmp_path / "tasks.jsonl").write_text(
        '{"id": "t1", "prompt": "2+2?"}\n', encoding="utf-8"
    )


def test_run_max_cost_per_test_fails_when_provider_is_expensive(
    tmp_path, monkeypatch
) -> None:
    _patch_provider(monkeypatch, fail=False)
    _one_task(tmp_path)
    cfg = _write_priced_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-cost-per-test", "1.5"]
    )

    assert result.exit_code == 1
    assert "--max-cost-per-test" in result.output
    assert "p1 ($2)" in result.output


def test_run_max_cost_per_test_passes_at_limit(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=False)
    _one_task(tmp_path)
    cfg = _write_priced_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-cost-per-test", "2"]
    )

    assert result.exit_code == 0


def test_run_max_cost_per_test_zero_passes_for_free_providers(
    tmp_path, monkeypatch
) -> None:
    _patch_provider(monkeypatch, fail=False)
    _one_task(tmp_path)
    cfg = _write_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-cost-per-test", "0"]
    )

    assert result.exit_code == 0


def test_run_max_cost_per_test_zero_fails_on_any_paid_call(
    tmp_path, monkeypatch
) -> None:
    _patch_provider(monkeypatch, fail=False)
    _one_task(tmp_path)
    cfg = _write_priced_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-cost-per-test", "0"]
    )

    assert result.exit_code == 1


def test_run_max_cost_per_test_still_writes_exports(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=False)
    _one_task(tmp_path)
    cfg = _write_priced_config(tmp_path)
    out = tmp_path / "out.json"

    result = runner.invoke(
        app,
        ["run", "--config", str(cfg), "--json", str(out)]
        + ["--max-cost-per-test", "1"],
    )

    assert result.exit_code == 1
    assert out.is_file()


@pytest.mark.parametrize("bad", ["-0.1", "nan", "inf"])
def test_run_rejects_invalid_max_cost_per_test(tmp_path, bad) -> None:
    cfg = _write_config(tmp_path)

    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--max-cost-per-test", bad]
    )

    assert result.exit_code == 2


def test_run_export_path_with_markup_is_printed_verbatim(tmp_path, monkeypatch) -> None:
    _patch_provider(monkeypatch, fail=False)
    (tmp_path / "tasks.jsonl").write_text('{"id": "t1", "prompt": "p"}\n')
    base = tmp_path / "out["
    base.mkdir()
    args = ["run", "--config", str(_write_config(tmp_path))]
    names = {}
    for flag in ("json", "csv", "markdown", "html"):
        names[flag] = base / f"x].{flag}"
        args += [f"--{flag}", str(names[flag])]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert result.exception is None
    flat = "".join(result.output.split())
    for path in names.values():
        assert path.is_file()
        assert "".join(str(path).split()) in flat
