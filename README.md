# ModelMeter

Compare LLMs on **quality**, **latency**, **token usage**, and **cost** over the exact same test dataset — from a single CLI command.

```
🏆 ModelMeter Benchmark Leaderboard
┏━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┓
┃ Rank ┃ Provider            ┃  Score ┃ Avg Quality ┃ p50 Latency ┃ p95 Latency ┃ Total Tokens ┃ Cost / Test ┃ Failure Rate ┃
┡━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━┩
│  1   │ groq-llama-3.3-70b  │  88.45 │      100.0% │     180.2ms │     240.5ms │          420 │    $0.00012 │         0.0% │
│  2   │ openai-gpt4o-mini   │  85.20 │      100.0% │     420.0ms │     510.0ms │          390 │    $0.00008 │         0.0% │
│  3   │ mistral-small       │  76.10 │       80.0% │     350.0ms │     490.0ms │          410 │    $0.00011 │         0.0% │
└──────┴─────────────────────┴────────┴─────────────┴─────────────┴─────────────┴──────────────┴─────────────┴──────────────┘
```

---

## 1. Why ModelMeter?

Model selection in most teams relies on brand reputation or subjective vibes. ModelMeter replaces guesswork with reproducible numbers:

- **Same prompts, same time:** Evaluates every model against the identical task suite.
- **Multi-metric score:** Balances quality, speed, and API pricing using customizable weights.
- **Provider abstraction:** Uses a single standard OpenAI-compatible protocol to test OpenAI, Groq, Mistral, Together, vLLM, or any self-hosted endpoint.
- **Zero vendor lock-in:** Local-first CLI, no cloud account, no SaaS subscription, no telemetry.

---

## 2. Quick Start (30 seconds)

### Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com/eyupcodes/ModelMeter.git
cd ModelMeter
python -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Validate Configuration

```bash
modelmeter check --config examples/benchmark.example.json
```

### Run Benchmark

Set your API keys via environment variables (ModelMeter never stores secrets in files):

```bash
export OPENAI_API_KEY="sk-..."
export GROQ_API_KEY="gsk_..."
export MISTRAL_API_KEY="..."

modelmeter run --config examples/benchmark.example.json --json results.json --csv results.csv --markdown results.md --html results.html
```

---

## 3. Configuration

A benchmark config is a standard JSON file (`benchmark.json`):

```json
{
  "providers": [
    {
      "name": "openai-gpt4o-mini",
      "kind": "openai-compatible",
      "base_url": "https://api.openai.com/v1",
      "model": "gpt-4o-mini",
      "api_key_env": "OPENAI_API_KEY",
      "input_cost_per_1m": 0.15,
      "output_cost_per_1m": 0.60,
      "timeout_seconds": 30.0
    },
    {
      "name": "groq-llama-3.3-70b",
      "kind": "openai-compatible",
      "base_url": "https://api.groq.com/openai/v1",
      "model": "llama-3.3-70b-versatile",
      "api_key_env": "GROQ_API_KEY",
      "input_cost_per_1m": 0.59,
      "output_cost_per_1m": 0.79,
      "timeout_seconds": 30.0
    }
  ],
  "dataset": "tasks.jsonl",
  "weights": {
    "quality": 0.5,
    "latency": 0.3,
    "cost": 0.2
  },
  "repeats": 3,
  "concurrency": 4
}
```

### Concurrency

`concurrency` (1-16, default 1) sets how many requests per provider are in flight at once. Raise it to finish large datasets or many `repeats` sooner; results, rankings and exports keep the task order whatever the value. Parallel calls can raise each request's latency and hit provider rate limits (a `429` is retried once), so keep the default of 1 when you compare latency and use a higher value mainly for quality and cost runs.

### Retrying transient failures

A provider can set `"max_retries"` (0-5, default 0) to retry a `500`, `502`, `503` or `504` reply, or a dropped connection, before the call counts as failed. Retries wait 0.5 s, 1 s, 2 s ... (at most 8 s) and the reported latency covers only the attempt that produced the reply. Timeouts and other HTTP errors such as `400` or `401` are never retried, because they say something about the provider or the request. With the default of 0 a single `503` is a failure, which is what you want when the failure rate itself is the measurement; raise it when a flaky endpoint should not trip `--max-failure-rate`. A `429` is retried once whatever the setting.

```json
{ "name": "flaky-endpoint", "base_url": "https://example.com/v1", "model": "m", "max_retries": 2 }
```

### Local providers without an API key

`api_key_env` is optional. Leave it out for endpoints that need no key, such as [Ollama](https://ollama.com) (which serves an OpenAI-compatible API under `/v1`) or a local vLLM server; no `Authorization` header is sent:

```json
{
  "name": "ollama-llama3.2",
  "base_url": "http://localhost:11434/v1",
  "model": "llama3.2"
}
```

`base_url` must start with `http://` or `https://` and include a host; `modelmeter check` and `run` reject values such as `localhost:11434/v1` instead of letting every call fail.

### Task Dataset (`tasks.jsonl`)

Each line is a JSON object with a prompt and an optional `expected` answer:

```jsonl
{"id": "math-1", "prompt": "What is 17 multiplied by 6? Answer with just the number.", "expected": "102"}
{"id": "geo-1", "prompt": "What is the capital of Japan?", "expected": "Tokyo"}
{"id": "code-1", "prompt": "Write a Python lambda that doubles x.", "expected": "lambda x: x * 2"}
```

---

## 4. Scoring Algorithm

Weighted scores are normalized between **0 and 100**:

$$\text{Score} = \left( w_q \cdot \text{Quality} + w_l \cdot \text{SpeedScore} + w_c \cdot \text{CostScore} \right) \times 100 \times (1 - \text{FailureRate})$$

- $\text{Quality}$: Ratio of answers matching the expected target (1.0 if no target specified). An answer matches when it contains the target after Unicode normalization and case folding (the Turkish `İ` and dotless `ı` count as `i`); a blank `expected` is rejected.
- $\text{SpeedScore}$: Relative $p50$ latency ($1 - \frac{p50}{\max(p50)}$).
- $\text{CostScore}$: Relative cost per test ($1 - \frac{\text{cost}}{\max(\text{cost})}$).
- When all providers tie on latency (or cost), including a single provider, that metric gives each of them full credit (1.0).
- $\text{FailureRate}$: Penalizes timeouts and API errors directly.

When calls fail, the CLI lists the first error message of each affected provider under the leaderboard (for example a missing API key or an HTTP 401), and the JSON/CSV exports carry it in the `first_error` column. In the CSV export, text cells that start with `=`, `+`, `-` or `@` get a leading `'` so a spreadsheet shows them as text instead of running them as a formula; the JSON export keeps the raw text.

HTTP 429 (rate limit) responses are retried once. ModelMeter waits for `Retry-After` (seconds or an HTTP date), falling back to one second if the header is missing or invalid. If the requested wait exceeds 30 seconds, the call fails without retrying rather than retrying too early. A failed retry is recorded as one failed benchmark call; other HTTP errors and network failures are not retried. Redirects (`301`, `302`, `303`, `307`, `308`) are never followed, so the API key is not sent to another host; the call fails with a message that names the `Location` target, which usually means `base_url` should be updated (for example from `http://` to `https://`). The measured latency covers only the request that produced the reply: the rejected attempt and the `Retry-After` wait are not counted.

---

## 5. CLI Commands

| Command | Description |
|---|---|
| `modelmeter --help` | Show available options and commands |
| `modelmeter version` (or `--version`) | Print installed version |
| `modelmeter check --config <file>` | Validate benchmark configuration and dataset path; warns if a provider's `api_key_env` variable is unset |
| `modelmeter run --config <file>` | Run benchmark and render Rich leaderboard table (a live per-provider progress bar goes to stderr in a terminal) |
| `modelmeter run --config <file> --json <out.json>` | Export full results to JSON |
| `modelmeter run --config <file> --csv <out.csv>` | Export summary table to CSV |
| `modelmeter run --config <file> --markdown <out.md>` | Export the leaderboard as a Markdown table (PR comments, READMEs, CI summaries) |
| `modelmeter run --config <file> --html <out.html>` | Export the leaderboard as one self-contained HTML page (inline CSS, no scripts; share it or upload it as a CI artifact) |
| `modelmeter run --config <file> --max-failure-rate <0..1>` | Exit 1 if any provider's failure rate is above the value (e.g. `0` fails on any failed call) |
| `modelmeter run --config <file> --min-quality <0..1>` | Exit 1 if any provider's average quality is below the value (e.g. `0.8`), after the leaderboard and exports are written |
| `modelmeter run --config <file> --max-p95-latency-ms <ms>` | Exit 1 if any provider's p95 latency (successful calls) is above the value in milliseconds (must be > 0) |
| `modelmeter run --config <file> --max-cost-per-test <usd>` | Exit 1 if any provider's cost per test (USD) is above the value; `0` fails on any paid call, negative, NaN and infinite values are rejected |

`python -m modelmeter` runs the same CLI when the `modelmeter` script is not on your `PATH`.

Export paths are checked before any provider is called: `run` exits 1 if an export would overwrite the config, the dataset or another export.

---

## 6. Architecture & Principles

- **Separation of Concerns:** Pure computation (metrics, scoring, config validation) has zero IO and zero external dependencies.
- **Resilience:** Individual provider failures (timeouts, network glitches) are captured and reflected in the failure rate without stopping the benchmark.
- **Security:** API keys are read strictly from environment variables at execution time. No credentials are saved in config files, logs, or exports.

---

## 7. Testing

```bash
# Run unit, integration and hardening tests with coverage
pytest --cov=modelmeter --cov-report=term-missing
```

Currently **39 tests** covering **95%** of the codebase.

---

## 8. License

[MIT](LICENSE) © 2026 ModelMeter contributors.
