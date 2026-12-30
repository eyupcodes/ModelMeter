"""Benchmark execution orchestrator.

Coordinates dataset loading, provider invocations, metric collection,
and summary aggregation across all configured models.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from modelmeter.config import BenchmarkConfig, ProviderConfig, Task
from modelmeter.providers import BaseProvider, get_provider_adapter
from modelmeter.scoring import (
    CallResult,
    ProviderSummary,
    aggregate_provider_results,
    compute_weighted_scores,
)


def _normalize(text: str) -> str:
    # casefold() turns the Turkish dotted capital "İ" into "i" + U+0307; drop the
    # stray dot so "İstanbul" contains "istanbul". The dotless "ı" (Turkish
    # lowercase of "I") becomes "i" too, so "ısparta" matches "ISPARTA".
    folded = unicodedata.normalize("NFKC", text).strip().casefold()
    return folded.replace("i\u0307", "i").replace("\u0131", "i")


def evaluate_quality(actual: str, expected: str | None) -> float:
    """Deterministic quality evaluation for a single answer.

    - If no expected answer is set, return 1.0 (prompt succeeded).
    - If expected is set, return 1.0 when it appears in the answer after Unicode
      NFKC normalization and case folding (the Turkish dotted İ and dotless ı count as i), else 0.0.
    """
    if expected is None:
        return 1.0
    norm_actual = _normalize(actual)
    norm_expected = _normalize(expected)
    if norm_expected in norm_actual:
        return 1.0
    return 0.0


def calculate_cost(
    in_tokens: int,
    out_tokens: int,
    in_cost_per_1m: float,
    out_cost_per_1m: float,
) -> float:
    """Calculate USD cost for a token count based on per-1M-token pricing."""
    in_cost = (in_tokens / 1_000_000.0) * in_cost_per_1m
    out_cost = (out_tokens / 1_000_000.0) * out_cost_per_1m
    return in_cost + out_cost


def _call_provider(
    adapter: BaseProvider, p_cfg: ProviderConfig, task: Task
) -> CallResult:
    """Run one task on one provider; a failure becomes a failed ``CallResult``."""
    try:
        resp = adapter.execute(task.prompt)
        return CallResult(
            task_id=task.id,
            provider_name=p_cfg.name,
            latency_ms=resp.latency_ms,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost=calculate_cost(
                resp.input_tokens,
                resp.output_tokens,
                p_cfg.input_cost_per_1m,
                p_cfg.output_cost_per_1m,
            ),
            quality=evaluate_quality(resp.text, task.expected),
            success=True,
        )
    except Exception as exc:  # noqa: BLE001 - benchmark traps errors to report failure rate
        return CallResult(
            task_id=task.id,
            provider_name=p_cfg.name,
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            quality=0.0,
            success=False,
            # Some exceptions (e.g. httpx timeouts) have no message.
            error=str(exc) or type(exc).__name__,
        )


def _run_provider(
    config: BenchmarkConfig,
    p_cfg: ProviderConfig,
    tasks: list[Task],
    on_progress: Callable[[str, int, int], None] | None,
) -> list[CallResult]:
    """Call one provider for every task and repeat, in task order."""
    adapter = get_provider_adapter(p_cfg)
    jobs = [task for _ in range(config.repeats) for task in tasks]
    results: list[CallResult] = []

    def finish(result: CallResult) -> None:
        results.append(result)
        if on_progress:
            on_progress(p_cfg.name, len(results), len(jobs))

    if config.concurrency == 1:
        for task in jobs:
            finish(_call_provider(adapter, p_cfg, task))
    else:
        with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
            for result in pool.map(
                lambda task: _call_provider(adapter, p_cfg, task), jobs
            ):
                finish(result)
    return results


def run_benchmark(
    config: BenchmarkConfig,
    tasks: list[Task],
    on_progress: Callable[[str, int, int], None] | None = None,
) -> list[ProviderSummary]:
    """Execute all tasks against all configured providers.

    Catches individual call failures gracefully so the benchmark continues.
    With ``config.concurrency > 1`` up to that many calls per provider are in
    flight at once; results are still collected in task order and ``on_progress``
    is always called from the calling thread.
    Returns ranked ProviderSummary list sorted by weighted score.
    """
    all_summaries = [
        aggregate_provider_results(
            p_cfg.name, _run_provider(config, p_cfg, tasks, on_progress)
        )
        for p_cfg in config.providers
    ]
    return compute_weighted_scores(all_summaries, config.weights)
