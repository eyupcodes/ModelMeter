# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `python -m modelmeter` is documented in the README and covered by a test (#99).

### Fixed

- A provider reply that redirects (`301`, `302`, `303`, `307`, `308`) is reported as `returned HTTP <status> redirect to <Location>; update base_url` instead of the misleading `returned a non-JSON reply`; redirects are still not followed (#101).
- `modelmeter run` no longer crashes with `MarkupError` (skipping the exit-code gates) when an export path contains Rich markup such as `out[/x].json`; the `Exported ... ->` message prints the path verbatim (#97).
- An `expected` answer written with the Turkish dotless `ı` (`ısparta`) now matches `ISPARTA` or `Isparta` in the reply, like the dotted `İ` already did; words that differ only in `ı` versus `i` are no longer told apart (#95).
- The README no longer claims that the `Retry-After` wait and the rejected attempt of an HTTP 429 retry are part of the measured latency; they are excluded, as implemented since #31 (#93).

### Security

- The CSV export prefixes text cells that start with `=`, `+`, `-`, `@`, tab or carriage return with a single quote, so a provider name or an error message from an endpoint cannot run as a spreadsheet formula (#81).

### Added
- `modelmeter run --html PATH` exports the leaderboard as one self-contained HTML page (inline CSS, no scripts or external requests) with score bars; provider names and error text are escaped (#91).
- `modelmeter run --max-cost-per-test <USD>` exits 1 and names every provider whose cost per test is above the limit (`0` fails on any paid call), so CI can gate on cost as well as on failure rate, quality and p95 latency (#89).
- A provider accepts `max_retries` (0-5, default 0) to retry `500`/`502`/`503`/`504` replies and connection errors with exponential backoff before the call counts as failed; timeouts and client errors are never retried and the default behaviour is unchanged (#87).
- The benchmark config accepts `concurrency` (1-16, default 1) to run up to that many requests per provider at once; results keep the task order and the default behaviour is unchanged (#79).
- `modelmeter --version` prints the installed version, like the `version` subcommand, matching the other eyupcodes CLIs (#77).
- The package ships a PEP 561 `py.typed` marker (included in the wheel), so type checkers use its annotations in downstream projects (#71).
- `modelmeter run --max-p95-latency-ms <ms>` exits 1 and names every provider whose p95 latency (over successful calls) is above the limit, so CI can gate on latency as well as on `--max-failure-rate` and `--min-quality` (#67).
- `modelmeter run` shows a live per-provider progress bar on stderr while it calls the providers; it is disabled when stderr is not a terminal, so CI logs, stdout and exports are unchanged (#57).
- `modelmeter run --min-quality <0..1>` exits 1 and names every provider whose average quality is below the threshold, so CI can gate on answer quality as well as on `--max-failure-rate` (#55).
- `modelmeter check` and `modelmeter run` warn on stderr when a provider's `api_key_env` variable is unset or empty, instead of letting every call of that provider fail silently into the failure table; exit codes are unchanged (#47).
- `modelmeter run --markdown PATH` exports the leaderboard as a Markdown table in rank order; provider names and error text are escaped so they cannot break the table (#43).

### Changed
- Dependabot proposes monthly, grouped updates for GitHub Actions and Python dependencies (#63).
- `mypy` runs in strict mode and CI fails when branch coverage drops below 90% (#53).
- CI runs the format, lint, type and test steps on Python 3.11, 3.12 and 3.13; the 3.13 classifier is added (#49).

### Fixed
- The API key read from `api_key_env` is stripped of surrounding whitespace (such as a trailing newline) instead of failing every call with `Illegal header value`; a blank value counts as unset and a key with inner whitespace or control characters fails with an error naming the variable, and `modelmeter check`/`run` warn about both without printing the key (#85).
- `modelmeter check` and `run` reject a provider `base_url` without an `http://` or `https://` scheme and host (such as `localhost:11434/v1`) and strip surrounding whitespace, instead of passing validation and failing every call (#83).
- `modelmeter run` exits 1 before calling any provider when `--json`, `--csv` or `--markdown` points at the config file, the dataset or another export, instead of overwriting it with results (#75).
- `evaluate_quality` treats the Turkish dotted capital `İ` as `i`, so an answer containing `İstanbul` matches the expected `istanbul` (and vice versa) instead of scoring 0 (#73).
- An HTTP error from a provider reports `Provider '<name>' returned HTTP <status>: <message>` with the server's error message (first 200 characters), instead of httpx's generic text that hid the reason, such as an invalid API key or an unknown model (#65).
- `modelmeter check` and `run` reject `Infinity` (and `NaN`) for `input_cost_per_1m`, `output_cost_per_1m` and `timeout_seconds`, which produced `inf` costs, invalid JSON exports and calls that could never time out (#61).
- A reply whose `choices[0].message` is not an object, or whose body is not JSON (such as an HTML error page), fails with `Provider '<name>' returned a malformed message` / `a non-JSON reply` instead of an `AttributeError` or a raw JSON decode error (#59).
- A reply whose `message.content` is a list of typed parts is joined into text instead of failing with `'list' object has no attribute 'strip'`; other non-string content raises a clear provider error (#51).
- `modelmeter check` now loads the dataset like `run` does, so a missing, invalid or empty dataset fails the check instead of printing `ok`; the success line reports the task count (#45).
- A provider whose every call failed no longer lowers other providers' latency and cost scores; normalization only compares providers with at least one successful call (#41).
- The leaderboard prints provider names verbatim; names containing square brackets such as `llama[3]` or `m[/]odel` were mangled or raised `MarkupError` after the run, before any export was written (#37).
- The weighted score no longer gives zero latency or cost credit when providers tie on that metric, so a single provider or two identical providers are not capped below 100 (#35).

### Added
- `modelmeter run --max-failure-rate` exits 1 after the leaderboard and exports when a provider's failure rate is above the threshold, so CI can catch bad keys or outages (#29).

### Fixed
- A failed call whose exception has no message (such as an httpx timeout) is recorded under the exception type instead of an empty error, so the provider's first error is shown (#33).
- Reported latency no longer includes the `Retry-After` cooldown and the rejected attempt after an HTTP 429; only the request that produced the reply is timed (#31).
- A blank `expected` in a task dataset is rejected with a line-numbered error instead of scoring every reply as correct (#27).
- Expected answers are matched after Unicode NFKC normalization and case folding, so composed and decomposed accents (and `ß`/`SS`) no longer count as wrong (#27).
- Task datasets and benchmark configs with a UTF-8 BOM (Excel, Windows editors) now load instead of failing as invalid JSON (#25).
- A `null`, negative or non-integer token count in a provider's `usage` is read as 0 instead of failing an otherwise successful call (#23).

### Added
- Regression coverage verifies repeated benchmarks keep accurate progress, failure diagnostics, token costs, and rankings when a provider fails between successful calls.
- Regression tests now verify exact leaderboard scores for individual and combined metric weights, partial and complete failures, and interpolated p50/p95 latencies.
- OpenAI-compatible providers retry HTTP 429 once, respecting `Retry-After` seconds or HTTP dates up to 30 seconds; retry time is included in measured latency.
- `api_key_env` is optional in provider configs, so keyless OpenAI-compatible endpoints such as a local Ollama or vLLM server can be benchmarked; no `Authorization` header is sent without it (#16).
- Providers with failed calls now show the first error message under the leaderboard, and `ProviderSummary` and the JSON/CSV exports gain a `first_error` field (#10).

### Fixed
- Task datasets are split on `\n` only, so a prompt containing U+2028, U+0085 or similar characters loads instead of failing with `invalid JSON`, and error line numbers match the file (#21).
- Provider replies without a completion (no `choices`, error payloads with HTTP 200, non-object bodies) are now recorded as failed calls with the provider's message, instead of successful calls with quality 1.0; `"usage": null` is treated as missing (#14).
- `modelmeter run` checks `--json`/`--csv` paths before calling any provider and reports an unwritable export path as a one-line error with exit code 1, instead of a traceback after the benchmark has finished (#12).
- Benchmark configs with duplicate provider names and datasets with duplicate task ids are now rejected with a clear error instead of producing ambiguous results (#8).

## [0.1.1] - 2026-10-17

### Changed
- CI now runs `ruff format --check` and `ruff check`; existing findings were fixed (#3).

## [0.1.0] - 2026-08-31

### Added
- Benchmark configuration model with Pydantic validation (providers, datasets, weights, repeats).
- OpenAI-compatible provider adapter supporting any standard `/v1/chat/completions` endpoint (OpenAI, Groq, Mistral, vLLM, etc.).
- JSONL task dataset loader with line-numbered validation errors.
- Benchmark runner tracking latency (p50/p95), input/output tokens, per-test cost, failure rate, and deterministic quality scoring.
- Weighted multi-metric scoring algorithm normalizing quality, latency, and cost into a 0-100 scale penalized by failures.
- Rich CLI leaderboard with sorted rankings and color-coded metrics.
- JSON and CSV benchmark results export.
- Config validation command (`modelmeter check --config <file>`).
- Ready-to-use example config and dataset under `examples/`.
- 39 automated tests with 95% code coverage.
- GitHub Actions CI workflow for automated testing on Python 3.11.
