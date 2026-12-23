"""Configuration models for benchmarks.

Pure data definitions — no IO, no CLI. Loaded/validated from JSON files by
the CLI layer; the core consumes validated instances only.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator


class Task(BaseModel):
    """A single benchmark task: prompt sent to every provider."""

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    expected: str | None = None

    @field_validator("expected")
    @classmethod
    def _expected_not_blank(cls, value: str | None) -> str | None:
        # A blank string is a substring of every reply and would score 1.0 always.
        if value is not None and not value.strip():
            raise ValueError("expected must not be blank; omit it to skip the check")
        return value


class ProviderConfig(BaseModel):
    """Connection + pricing definition for one provider/model pair.

    ``api_key_env`` names the environment variable holding the API key. Leave it
    out for endpoints that need no key, such as a local Ollama or vLLM server.
    ``max_retries`` (0-5, default 0) retries a 5xx reply or a connection error
    that many times with exponential backoff before the call counts as failed.
    """

    name: str = Field(min_length=1)
    kind: str = Field(default="openai-compatible")
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key_env: str | None = Field(default=None, min_length=1)
    input_cost_per_1m: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    output_cost_per_1m: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    timeout_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    max_retries: int = Field(default=0, ge=0, le=5)

    @field_validator("base_url")
    @classmethod
    def _http_base_url(cls, value: str) -> str:
        # Without a scheme (e.g. "localhost:11434/v1") every call would fail.
        value = value.strip()
        try:
            parts = urlsplit(value)
            valid = parts.scheme in {"http", "https"} and bool(parts.hostname)
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(
                f"base_url must start with http:// or https:// and include a host, "
                f"got {value!r}"
            )
        return value

    @field_validator("kind")
    @classmethod
    def _known_kind(cls, value: str) -> str:
        allowed = {"openai-compatible"}
        if value not in allowed:
            raise ValueError(
                f"unknown provider kind {value!r}; allowed: {sorted(allowed)}"
            )
        return value


class Weights(BaseModel):
    """Relative importance of each metric in the weighted score.

    Normalized so that quality + latency + cost == 1.0.
    """

    quality: float = Field(ge=0, le=1)
    latency: float = Field(ge=0, le=1)
    cost: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _sums_to_one(self) -> Weights:
        total = self.quality + self.latency + self.cost
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"weights must sum to 1.0, got {total}")
        return self


class BenchmarkConfig(BaseModel):
    """Top-level benchmark definition."""

    providers: list[ProviderConfig] = Field(min_length=1)
    dataset: Path
    weights: Weights = Field(
        default_factory=lambda: Weights(quality=1.0, latency=0.0, cost=0.0)
    )
    repeats: int = Field(default=1, ge=1, le=10)
    # Requests in flight at once per provider; 1 keeps the calls strictly sequential.
    concurrency: int = Field(default=1, ge=1, le=16)

    @model_validator(mode="after")
    def _unique_provider_names(self) -> BenchmarkConfig:
        seen: set[str] = set()
        duplicates: list[str] = []
        for provider in self.providers:
            if provider.name in seen and provider.name not in duplicates:
                duplicates.append(provider.name)
            seen.add(provider.name)
        if duplicates:
            raise ValueError(f"duplicate provider names: {', '.join(duplicates)}")
        return self


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    """Parse and validate a benchmark config JSON file."""
    import json

    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return BenchmarkConfig.model_validate(raw)
