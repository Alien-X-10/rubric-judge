"""Token, cost, latency telemetry tracking and budget guardrail enforcement."""

from collections.abc import Mapping
import logging
from typing import Any

import numpy as np
from pydantic import Field

from rubric_judge.schemas import StrictBaseModel, UsageMetadata

logger = logging.getLogger(__name__)

DEFAULT_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
}

_BUDGET_EPSILON_USD = 1e-12


class BudgetExceededError(RuntimeError):
    """Raised immediately when cumulative LLM spend exceeds ``max_budget_usd``."""

    def __init__(self, total_cost_usd: float, max_budget_usd: float) -> None:
        self.total_cost_usd = total_cost_usd
        self.max_budget_usd = max_budget_usd
        super().__init__(
            f"Cumulative LLM spend ${total_cost_usd:.6f} exceeded max_budget_usd=${max_budget_usd:.6f}."
        )


class ModelPricing(StrictBaseModel):
    """Per-1M-token USD pricing rates for input and output tokens."""

    input: float = Field(ge=0.0)
    output: float = Field(ge=0.0)


class TelemetrySummary(StrictBaseModel):
    """Aggregated token usage, cost, and latency percentile summary payload."""

    total_calls: int = Field(ge=0)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    latency_p50_ms: float = Field(ge=0.0)
    latency_p95_ms: float = Field(ge=0.0)
    latency_p99_ms: float = Field(ge=0.0)


class TelemetryTracker:
    """Tracks cumulative LLM call counts, tokens, USD costs, latencies, and budget limits."""

    def __init__(
        self,
        max_budget_usd: float | None = None,
        pricing_table: Mapping[str, Mapping[str, float]] | None = None,
        *,
        strict_pricing: bool = False,
    ) -> None:
        if max_budget_usd is not None and max_budget_usd < 0.0:
            raise ValueError("max_budget_usd must be >= 0.0.")

        merged_raw: dict[str, dict[str, float]] = {
            model: dict(rates) for model, rates in DEFAULT_PRICING_PER_1M.items()
        }
        if pricing_table is not None:
            for model, rates in pricing_table.items():
                merged_raw[model] = dict(rates)

        self._pricing: dict[str, ModelPricing] = {}
        self.pricing_table: dict[str, dict[str, float]] = {}
        for model, rates in merged_raw.items():
            validated = ModelPricing.model_validate(rates)
            self._pricing[model.strip().lower()] = validated
            self.pricing_table[model] = validated.model_dump()

        self.max_budget_usd = max_budget_usd
        self.strict_pricing = strict_pricing
        self.total_calls: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cost_usd: float = 0.0
        self.latencies_ms: list[float] = []

    def _resolve_pricing(self, model: str) -> ModelPricing | None:
        """Resolve pricing by exact model name, provider-stripped suffix, or versioned prefix."""
        normalized = model.strip().lower()
        if normalized in self._pricing:
            return self._pricing[normalized]

        suffix = normalized.rsplit("/", 1)[-1]
        if suffix in self._pricing:
            return self._pricing[suffix]

        for candidate in sorted(self._pricing, key=len, reverse=True):
            prefixes = (f"{candidate}-", f"{candidate}:", f"{candidate}@")
            if suffix.startswith(prefixes) or normalized.startswith(prefixes):
                return self._pricing[candidate]

        if self.strict_pricing:
            raise KeyError(f"No pricing entry found for model '{model}'.")

        logger.warning("No pricing entry found for model %r; recording $0.00 cost.", model)
        return None

    @property
    def is_budget_exceeded(self) -> bool:
        """Return True when cumulative spend exceeds ``max_budget_usd``."""
        return (
            self.max_budget_usd is not None
            and self.total_cost_usd - self.max_budget_usd > _BUDGET_EPSILON_USD
        )

    def record(self, usage: UsageMetadata) -> float:
        """Record one LLM call's usage, enforce ``max_budget_usd``, and return call cost in USD."""
        if not isinstance(usage, UsageMetadata):
            raise TypeError(f"Expected UsageMetadata instance, got {type(usage).__name__}.")

        pricing = self._resolve_pricing(usage.model)
        if pricing is None:
            call_cost = 0.0
        else:
            call_cost = (
                (usage.input_tokens / 1_000_000.0) * pricing.input
                + (usage.output_tokens / 1_000_000.0) * pricing.output
            )

        self.total_calls += 1
        self.total_input_tokens += usage.input_tokens
        self.total_output_tokens += usage.output_tokens
        self.total_cost_usd += call_cost
        self.latencies_ms.append(usage.latency_ms)

        if self.is_budget_exceeded:
            raise BudgetExceededError(self.total_cost_usd, self.max_budget_usd)  # type: ignore[arg-type]

        return call_cost

    def summary(self) -> dict[str, Any]:
        """Return aggregated token counts, spend, and p50/p95/p99 latency metrics."""
        if self.latencies_ms:
            p50, p95, p99 = (
                float(val) for val in np.percentile(self.latencies_ms, [50, 95, 99])
            )
        else:
            p50 = p95 = p99 = 0.0

        payload = TelemetrySummary(
            total_calls=self.total_calls,
            total_input_tokens=self.total_input_tokens,
            total_output_tokens=self.total_output_tokens,
            total_cost_usd=self.total_cost_usd,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            latency_p99_ms=p99,
        )
        return payload.model_dump()
