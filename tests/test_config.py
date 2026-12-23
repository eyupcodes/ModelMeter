"""Tests for config models: valid data, validation failures, weight rules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from modelmeter.config import (
    BenchmarkConfig,
    ProviderConfig,
    Task,
    Weights,
    load_benchmark_config,
)

PROVIDER = {
    "name": "prov-a",
    "base_url": "https://api.example.com/v1",
    "model": "m-1",
    "api_key_env": "PROV_A_KEY",
}


def test_task_minimal() -> None:
    task = Task(id="t1", prompt="hello")
    assert task.expected is None


def test_task_rejects_empty_prompt() -> None:
    with pytest.raises(ValidationError):
        Task(id="t1", prompt="")


def test_provider_defaults() -> None:
    provider = ProviderConfig(**PROVIDER)
    assert provider.kind == "openai-compatible"
    assert provider.timeout_seconds == 30.0
    assert provider.max_retries == 0
    assert provider.input_cost_per_1m == 0.0


@pytest.mark.parametrize("value", [-1, 6, 1.5, "many", None])
def test_provider_rejects_invalid_max_retries(value) -> None:
    with pytest.raises(ValidationError):
        ProviderConfig(**PROVIDER, max_retries=value)


@pytest.mark.parametrize("value", [0, 1, 5])
def test_provider_accepts_max_retries_in_range(value) -> None:
    assert ProviderConfig(**PROVIDER, max_retries=value).max_retries == value


def test_provider_rejects_unknown_kind() -> None:
    with pytest.raises(ValidationError, match="unknown provider kind"):
        ProviderConfig(**PROVIDER, kind="mystery")


def test_weights_must_sum_to_one() -> None:
    with pytest.raises(ValidationError, match="sum to 1.0"):
        Weights(quality=0.5, latency=0.4, cost=0.0)


def test_weights_valid() -> None:
    weights = Weights(quality=0.6, latency=0.2, cost=0.2)
    assert weights.quality == pytest.approx(0.6)


def test_config_requires_provider() -> None:
    with pytest.raises(ValidationError):
        BenchmarkConfig(providers=[], dataset="tasks.jsonl")


def test_load_benchmark_config_roundtrip(tmp_path) -> None:
    config_file = tmp_path / "bench.json"
    config_file.write_text(
        """
        {
          "providers": [{"name": "prov-a", "base_url": "https://api.example.com/v1",
                         "model": "m-1", "api_key_env": "PROV_A_KEY"}],
          "dataset": "tasks.jsonl"
        }
        """,
        encoding="utf-8",
    )
    parsed = load_benchmark_config(config_file)
    assert len(parsed.providers) == 1
    assert str(parsed.dataset) == "tasks.jsonl"


def test_load_benchmark_config_accepts_utf8_bom(tmp_path) -> None:
    config_file = tmp_path / "bench.json"
    body = (
        '{"providers": [{"name": "a", "base_url": "https://x/v1", "model": "m"}],'
        ' "dataset": "tasks.jsonl"}'
    )
    config_file.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))

    assert load_benchmark_config(config_file).providers[0].name == "a"


def test_load_benchmark_config_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_benchmark_config(tmp_path / "nope.json")


def test_config_rejects_duplicate_provider_names() -> None:
    other = {**PROVIDER, "model": "m-2"}
    with pytest.raises(ValidationError, match="duplicate provider names: prov-a"):
        BenchmarkConfig(providers=[PROVIDER, other], dataset="tasks.jsonl")


def test_config_allows_distinct_provider_names() -> None:
    other = {**PROVIDER, "name": "prov-b"}
    cfg = BenchmarkConfig(providers=[PROVIDER, other], dataset="tasks.jsonl")
    assert [p.name for p in cfg.providers] == ["prov-a", "prov-b"]


def test_provider_api_key_env_is_optional() -> None:
    provider = ProviderConfig(name="ollama", base_url="http://x/v1", model="m")
    assert provider.api_key_env is None


def test_provider_api_key_env_cannot_be_empty() -> None:
    with pytest.raises(ValueError):
        ProviderConfig(name="p", base_url="http://x/v1", model="m", api_key_env="")


@pytest.mark.parametrize(
    "field", ["input_cost_per_1m", "output_cost_per_1m", "timeout_seconds"]
)
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_provider_rejects_non_finite_numbers(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=field):
        ProviderConfig(**PROVIDER, **{field: value})


@pytest.mark.parametrize(
    "url", ["localhost:11434/v1", "ftp://x/v1", "https://", "//x/v1", "http://[bad"]
)
def test_provider_rejects_base_url_without_http_scheme(url: str) -> None:
    with pytest.raises(ValidationError, match="base_url must start with http"):
        ProviderConfig(name="p", base_url=url, model="m")


def test_provider_strips_base_url_whitespace() -> None:
    provider = ProviderConfig(
        name="p", base_url=" http://localhost:11434/v1\n", model="m"
    )
    assert provider.base_url == "http://localhost:11434/v1"


def test_load_benchmark_config_rejects_infinity_literal(tmp_path) -> None:
    config_file = tmp_path / "bench.json"
    config_file.write_text(
        '{"providers": [{"name": "p", "base_url": "http://x/v1", "model": "m",'
        ' "input_cost_per_1m": Infinity}], "dataset": "tasks.jsonl"}',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="input_cost_per_1m"):
        load_benchmark_config(config_file)


def test_provider_accepts_explicit_known_kind() -> None:
    provider = ProviderConfig(**PROVIDER, kind="openai-compatible")
    assert provider.kind == "openai-compatible"


def _benchmark_payload(**extra: object) -> dict[str, object]:
    return {
        "providers": [{"name": "p", "base_url": "http://x/v1", "model": "m"}],
        "dataset": "tasks.jsonl",
        **extra,
    }


def test_concurrency_defaults_to_one() -> None:
    assert BenchmarkConfig.model_validate(_benchmark_payload()).concurrency == 1


@pytest.mark.parametrize("value", [1, 4, 16])
def test_concurrency_accepts_values_in_range(value: int) -> None:
    config = BenchmarkConfig.model_validate(_benchmark_payload(concurrency=value))
    assert config.concurrency == value


@pytest.mark.parametrize("value", [0, -1, 17])
def test_concurrency_rejects_values_out_of_range(value: int) -> None:
    with pytest.raises(ValueError, match="concurrency"):
        BenchmarkConfig.model_validate(_benchmark_payload(concurrency=value))
