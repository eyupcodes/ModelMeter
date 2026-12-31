"""Typer CLI entrypoint.

IO layer only — argument parsing, file loading, output rendering.
Core logic lives in the package modules it calls.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from modelmeter import __version__
from modelmeter.config import BenchmarkConfig, Task, load_benchmark_config
from modelmeter.dataset import load_tasks
from modelmeter.export import export_csv, export_html, export_json, export_markdown
from modelmeter.providers import read_api_key
from modelmeter.runner import run_benchmark
from modelmeter.scoring import ProviderSummary

app = typer.Typer(
    name="modelmeter",
    help="Compare LLMs on quality, latency, token usage and cost.",
    no_args_is_help=True,
)
console = Console(width=160)
# Progress goes to stderr so stdout, exports and piped output stay unchanged.
# The bar is disabled when stderr is not a terminal (CI logs, redirects).
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"modelmeter {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Compare LLMs on quality, latency, token usage and cost."""


def print_leaderboard(summaries: list[ProviderSummary]) -> None:
    """Render a Rich leaderboard table sorted by weighted score."""
    table = Table(title="🏆 ModelMeter Benchmark Leaderboard", header_style="bold cyan")
    table.add_column("Rank", justify="center", style="dim")
    table.add_column("Provider", style="bold")
    table.add_column("Score", justify="right", style="green bold")
    table.add_column("Avg Quality", justify="right")
    table.add_column("p50 Latency", justify="right")
    table.add_column("p95 Latency", justify="right")
    table.add_column("Total Tokens", justify="right")
    table.add_column("Cost / Test", justify="right")
    table.add_column("Failure Rate", justify="right")

    for idx, s in enumerate(summaries, start=1):
        fail_style = "red" if s.failure_rate > 0 else "dim"
        table.add_row(
            str(idx),
            escape(s.provider_name),
            f"{s.weighted_score:.2f}",
            f"{s.avg_quality * 100:.1f}%",
            f"{s.p50_latency_ms:.1f}ms",
            f"{s.p95_latency_ms:.1f}ms",
            f"{s.total_tokens:,}",
            f"${s.cost_per_test:.5f}",
            f"[{fail_style}]{s.failure_rate * 100:.1f}%[/{fail_style}]",
        )
    console.print(table)


def print_failure_reasons(summaries: list[ProviderSummary]) -> None:
    """List the first error of each provider that had failed calls."""
    failed = [s for s in summaries if s.failure_rate > 0 and s.first_error]
    if not failed:
        return
    console.print()
    console.print("[red]Failures[/]")
    for s in failed:
        failures = s.total_calls - s.successful_calls
        console.print(
            f"  [bold]{escape(s.provider_name)}[/]: {failures}/{s.total_calls} "
            f"calls failed, first error: {escape(s.first_error or '')}",
            soft_wrap=True,
        )


def run_with_progress(
    bench_cfg: BenchmarkConfig, tasks: list[Task], progress_console: Console
) -> list[ProviderSummary]:
    """Run the benchmark and show a per-provider progress bar on ``progress_console``."""
    with Progress(
        TextColumn("[bold]{task.fields[provider]}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=progress_console,
        transient=True,
        disable=not progress_console.is_terminal,
    ) as progress:
        bars: dict[str, TaskID] = {}

        def on_progress(provider: str, done: int, total: int) -> None:
            if provider not in bars:
                bars[provider] = progress.add_task(
                    "", total=total, provider=escape(provider)
                )
            progress.update(bars[provider], completed=done)

        return run_benchmark(bench_cfg, tasks, on_progress=on_progress)


def _load_dataset(config: Path, bench_cfg: BenchmarkConfig) -> list[Task]:
    """Load the dataset named by ``bench_cfg``, resolved relative to the config file.

    Exits with an error message when the file is missing, invalid or empty.
    """
    dataset_path = bench_cfg.dataset
    if not dataset_path.is_absolute():
        dataset_path = config.parent / dataset_path

    if not dataset_path.is_file():
        typer.secho(
            f"error: dataset file not found: {dataset_path}", fg=typer.colors.RED
        )
        raise typer.Exit(code=1)

    try:
        tasks = load_tasks(dataset_path)
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports all load errors
        typer.secho(f"error: failed loading dataset: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if not tasks:
        typer.secho("error: dataset is empty", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    return tasks


def _warn_missing_api_keys(bench_cfg: BenchmarkConfig) -> None:
    """Warn (stderr, exit code unchanged) about providers whose key variable is unset."""
    for provider in bench_cfg.providers:
        env = provider.api_key_env
        if env is None:
            continue
        try:
            read_api_key(env, provider.name)
        except ValueError:
            blank = not (os.environ.get(env) or "").strip()
            reason = (
                "is not set" if blank else "contains whitespace or control characters"
            )
            typer.secho(
                f"warning: provider {provider.name!r}: environment variable {env} "
                f"{reason}; every call will fail",
                fg=typer.colors.YELLOW,
                err=True,
            )


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(f"modelmeter {__version__}")


@app.command()
def check(
    config: Annotated[
        Path, typer.Option(help="Path to benchmark config JSON to validate.")
    ],
) -> None:
    """Validate a benchmark config file and report problems."""
    if not config.is_file():
        typer.secho(f"error: config file not found: {config}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    try:
        parsed = load_benchmark_config(config)
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports all parse errors
        typer.secho(f"error: invalid config: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc
    tasks = _load_dataset(config, parsed)
    _warn_missing_api_keys(parsed)
    typer.echo(
        f"ok: {len(parsed.providers)} provider(s), {len(tasks)} task(s), "
        f"repeats={parsed.repeats}, dataset={parsed.dataset}"
    )


def _check_export_path(path: Path | None) -> None:
    """Exit with an error if ``path`` cannot be written, before any provider is called."""
    if path is None:
        return
    if path.is_dir():
        problem = "is a directory"
    elif not path.parent.is_dir():
        problem = f"directory does not exist: {path.parent}"
    else:
        return
    typer.secho(f"error: cannot write export {path}: {problem}", fg=typer.colors.RED)
    raise typer.Exit(code=1)


def _same_file(first: Path, second: Path) -> bool:
    if first.exists() and second.exists():
        return os.path.samefile(first, second)
    return first.absolute().resolve() == second.absolute().resolve()


def _check_export_clash(
    exports: list[tuple[str, Path | None]], inputs: list[tuple[str, Path]]
) -> None:
    """Exit with an error if an export would overwrite an input or another export."""
    named = [(flag, path) for flag, path in exports if path is not None]
    for flag, path in named:
        for label, other in inputs:
            if _same_file(path, other):
                typer.secho(
                    f"error: {flag} path {path} is the same file as the {label}",
                    fg=typer.colors.RED,
                )
                raise typer.Exit(code=1)
    for index, (flag, path) in enumerate(named):
        for other_flag, other in named[index + 1 :]:
            if _same_file(path, other):
                typer.secho(
                    f"error: {flag} and {other_flag} point at the same file: {path}",
                    fg=typer.colors.RED,
                )
                raise typer.Exit(code=1)


@app.command()
def run(
    config: Annotated[
        Path, typer.Option("--config", "-c", help="Path to benchmark config JSON.")
    ],
    export_json_path: Annotated[
        Path | None, typer.Option("--json", help="Path to export results as JSON.")
    ] = None,
    export_csv_path: Annotated[
        Path | None, typer.Option("--csv", help="Path to export results as CSV.")
    ] = None,
    export_markdown_path: Annotated[
        Path | None,
        typer.Option("--markdown", help="Path to export the leaderboard as Markdown."),
    ] = None,
    export_html_path: Annotated[
        Path | None,
        typer.Option(
            "--html",
            help="Path to export the leaderboard as a self-contained HTML page.",
        ),
    ] = None,
    max_failure_rate: Annotated[
        float | None,
        typer.Option(
            "--max-failure-rate",
            min=0.0,
            max=1.0,
            help="Exit 1 if any provider's failure rate is above this value (0..1).",
        ),
    ] = None,
    min_quality: Annotated[
        float | None,
        typer.Option(
            "--min-quality",
            min=0.0,
            max=1.0,
            help="Exit 1 if any provider's average quality is below this value (0..1).",
        ),
    ] = None,
    max_p95_latency_ms: Annotated[
        float | None,
        typer.Option(
            "--max-p95-latency-ms",
            help="Exit 1 if any provider's p95 latency in ms is above this value (> 0).",
        ),
    ] = None,
    max_cost_per_test: Annotated[
        float | None,
        typer.Option(
            "--max-cost-per-test",
            help="Exit 1 if any provider's cost per test (USD) is above this value (>= 0).",
        ),
    ] = None,
) -> None:
    """Execute a benchmark across all configured providers and show leaderboard."""
    if max_p95_latency_ms is not None and not max_p95_latency_ms > 0:
        raise typer.BadParameter(
            "must be a number greater than 0", param_hint="--max-p95-latency-ms"
        )
    if max_cost_per_test is not None and not 0 <= max_cost_per_test < math.inf:
        raise typer.BadParameter(
            "must be a finite number >= 0", param_hint="--max-cost-per-test"
        )

    if not config.is_file():
        typer.secho(f"error: config file not found: {config}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    _check_export_path(export_json_path)
    _check_export_path(export_csv_path)
    _check_export_path(export_markdown_path)
    _check_export_path(export_html_path)

    try:
        bench_cfg = load_benchmark_config(config)
    except Exception as exc:  # noqa: BLE001
        typer.secho(f"error: invalid config: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    dataset_path = bench_cfg.dataset
    if not dataset_path.is_absolute():
        dataset_path = config.parent / dataset_path
    _check_export_clash(
        [
            ("--json", export_json_path),
            ("--csv", export_csv_path),
            ("--markdown", export_markdown_path),
            ("--html", export_html_path),
        ],
        [("config", config), ("dataset", dataset_path)],
    )

    tasks = _load_dataset(config, bench_cfg)
    _warn_missing_api_keys(bench_cfg)

    console.print(
        f"[cyan]Starting benchmark:[/] {len(bench_cfg.providers)} provider(s), "
        f"{len(tasks)} task(s), {bench_cfg.repeats} repeat(s)"
    )

    summaries = run_with_progress(bench_cfg, tasks, err_console)

    console.print()
    print_leaderboard(summaries)
    print_failure_reasons(summaries)

    try:
        if export_json_path:
            export_json(summaries, export_json_path)
            console.print(f"[dim]Exported JSON -> {escape(str(export_json_path))}[/]")

        if export_csv_path:
            export_csv(summaries, export_csv_path)
            console.print(f"[dim]Exported CSV -> {escape(str(export_csv_path))}[/]")

        if export_markdown_path:
            export_markdown(summaries, export_markdown_path)
            console.print(
                f"[dim]Exported Markdown -> {escape(str(export_markdown_path))}[/]"
            )

        if export_html_path:
            export_html(summaries, export_html_path)
            console.print(f"[dim]Exported HTML -> {escape(str(export_html_path))}[/]")
    except OSError as exc:
        typer.secho(f"error: cannot write export: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if max_failure_rate is not None:
        over = [s for s in summaries if s.failure_rate > max_failure_rate]
        if over:
            names = ", ".join(
                f"{s.provider_name} ({s.failure_rate * 100:.1f}%)" for s in over
            )
            typer.secho(
                f"error: failure rate above --max-failure-rate "
                f"{max_failure_rate:g}: {names}",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)

    if min_quality is not None:
        below = [s for s in summaries if s.avg_quality < min_quality]
        if below:
            names = ", ".join(
                f"{s.provider_name} ({s.avg_quality * 100:.1f}%)" for s in below
            )
            typer.secho(
                f"error: average quality below --min-quality {min_quality:g}: {names}",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)

    if max_p95_latency_ms is not None:
        slow = [s for s in summaries if s.p95_latency_ms > max_p95_latency_ms]
        if slow:
            names = ", ".join(
                f"{s.provider_name} ({s.p95_latency_ms:g} ms)" for s in slow
            )
            typer.secho(
                f"error: p95 latency above --max-p95-latency-ms "
                f"{max_p95_latency_ms:g}: {names}",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)

    if max_cost_per_test is not None:
        costly = [s for s in summaries if s.cost_per_test > max_cost_per_test]
        if costly:
            names = ", ".join(
                f"{s.provider_name} (${s.cost_per_test:g})" for s in costly
            )
            typer.secho(
                f"error: cost per test above --max-cost-per-test "
                f"{max_cost_per_test:g}: {names}",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
