"""Unit tests for TelemetryTracker pricing, latency percentiles, and budget guardrails."""

import numpy as np
import pytest
from pydantic import ValidationError

from rubric_judge.schemas import UsageMetadata
from rubric_judge.telemetry import (
    DEFAULT_PRICING_PER_1M,
    BudgetExceededError,
    TelemetryTracker,
)


def test_default_pricing_table_contains_expected_models() -> None:
    expected = {
        "gpt-4o-mini",
        "gpt-4o",
        "claude-3-5-sonnet",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-pro",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    }
    assert expected.issubset(DEFAULT_PRICING_PER_1M.keys())
    for model in expected:
        rates = DEFAULT_PRICING_PER_1M[model]
        assert isinstance(rates["input"], float)
        assert isinstance(rates["output"], float)


@pytest.mark.parametrize(
    ("model", "input_tokens", "output_tokens", "expected_cost"),
    [
        ("gemini-2.5-flash-lite", 1_000_000, 500_000, 0.10 + 0.20),
        ("gemini/gemini-2.5-flash-lite", 500_000, 250_000, 0.05 + 0.10),
        ("gemini-3.1-flash-lite", 1_000_000, 500_000, 0.25 + 0.75),
        ("gemini/gemini-3.1-flash-lite", 400_000, 200_000, 0.10 + 0.30),
        ("gemini-3.5-flash-lite", 1_000_000, 400_000, 0.30 + 1.00),
        ("gemini/gemini-3.5-flash-lite", 500_000, 200_000, 0.15 + 0.50),
    ],
)
def test_gemini_flash_lite_models_cost_calculation(
    model: str,
    input_tokens: int,
    output_tokens: int,
    expected_cost: float,
) -> None:
    tracker = TelemetryTracker()
    cost = tracker.record(
        UsageMetadata(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=45.0,
        )
    )
    assert cost == pytest.approx(expected_cost)
    assert tracker.total_cost_usd == pytest.approx(expected_cost)


def test_record_calculates_exact_and_suffix_matched_usd_costs() -> None:
    tracker = TelemetryTracker()

    # Exact match: gpt-4o-mini ($0.15/1M in, $0.60/1M out)
    cost_1 = tracker.record(
        UsageMetadata(
            model="gpt-4o-mini",
            input_tokens=1_000_000,
            output_tokens=500_000,
            latency_ms=100.0,
        )
    )
    assert cost_1 == pytest.approx(0.15 + 0.30)

    # Provider prefix + dated suffix should match gpt-4o-mini, NOT gpt-4o
    cost_2 = tracker.record(
        UsageMetadata(
            model="openai/gpt-4o-mini-2024-07-18",
            input_tokens=2_000_000,
            output_tokens=1_000_000,
            latency_ms=200.0,
        )
    )
    assert cost_2 == pytest.approx(0.30 + 0.60)

    # Anthropic provider prefix + versioned suffix
    cost_3 = tracker.record(
        UsageMetadata(
            model="anthropic/claude-3-5-sonnet-20241022",
            input_tokens=500_000,
            output_tokens=100_000,
            latency_ms=300.0,
        )
    )
    assert cost_3 == pytest.approx(1.50 + 1.50)

    assert tracker.total_calls == 3
    assert tracker.total_input_tokens == 3_500_000
    assert tracker.total_output_tokens == 1_600_000
    assert tracker.total_cost_usd == pytest.approx(cost_1 + cost_2 + cost_3)


def test_custom_pricing_table_overrides_and_validation() -> None:
    baseline = dict(DEFAULT_PRICING_PER_1M["gpt-4o-mini"])
    tracker = TelemetryTracker(
        pricing_table={
            "gpt-4o-mini": {"input": 1.0, "output": 2.0},
            "custom/judge-v1": {"input": 0.5, "output": 1.5},
        }
    )

    override_cost = tracker.record(
        UsageMetadata(
            model="gpt-4o-mini",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
            latency_ms=50.0,
        )
    )
    custom_cost = tracker.record(
        UsageMetadata(
            model="custom/judge-v1",
            input_tokens=2_000_000,
            output_tokens=1_000_000,
            latency_ms=75.0,
        )
    )

    assert override_cost == pytest.approx(3.0)
    assert custom_cost == pytest.approx(2.5)
    assert DEFAULT_PRICING_PER_1M["gpt-4o-mini"] == baseline

    with pytest.raises(ValidationError):
        TelemetryTracker(pricing_table={"bad-model": {"input": -1.0, "output": 1.0}})

    with pytest.raises(ValidationError):
        TelemetryTracker(pricing_table={"bad-keys": {"in": 1.0, "out": 1.0}})


def test_unknown_model_pricing_fallback_and_strict_mode() -> None:
    permissive = TelemetryTracker()
    cost = permissive.record(
        UsageMetadata(
            model="ollama/llama3.2",
            input_tokens=10_000,
            output_tokens=2_000,
            latency_ms=42.0,
        )
    )
    assert cost == 0.0
    assert permissive.total_calls == 1
    assert permissive.total_input_tokens == 10_000

    strict = TelemetryTracker(strict_pricing=True)
    with pytest.raises(KeyError):
        strict.record(
            UsageMetadata(
                model="ollama/llama3.2",
                input_tokens=100,
                output_tokens=50,
                latency_ms=10.0,
            )
        )


def test_summary_empty_and_latency_percentiles() -> None:
    empty_tracker = TelemetryTracker()
    assert empty_tracker.summary() == {
        "total_calls": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
        "latency_p50_ms": 0.0,
        "latency_p95_ms": 0.0,
        "latency_p99_ms": 0.0,
    }

    tracker = TelemetryTracker()
    latencies = [float(ms) for ms in range(10, 1010, 10)]  # 10.0 .. 1000.0 (100 calls)
    for ms in latencies:
        tracker.record(
            UsageMetadata(
                model="gemini-2.5-flash",
                input_tokens=1_000,
                output_tokens=500,
                latency_ms=ms,
            )
        )

    summary = tracker.summary()
    expected_p50, expected_p95, expected_p99 = (
        float(v) for v in np.percentile(latencies, [50, 95, 99])
    )
    assert summary["total_calls"] == 100
    assert summary["total_input_tokens"] == 100_000
    assert summary["total_output_tokens"] == 50_000
    assert summary["latency_p50_ms"] == pytest.approx(expected_p50)
    assert summary["latency_p95_ms"] == pytest.approx(expected_p95)
    assert summary["latency_p99_ms"] == pytest.approx(expected_p99)


def test_budget_exceeded_error_triggers_when_cumulative_spend_crosses_limit() -> None:
    # gpt-4o-mini input is $0.15 / 1M -> 1M input tokens = $0.15
    tracker = TelemetryTracker(max_budget_usd=0.15)

    # 3 calls of $0.05 each hit exact $0.15 boundary without floating-point false positive
    for _ in range(3):
        cost = tracker.record(
            UsageMetadata(
                model="gpt-4o-mini",
                input_tokens=333_333,
                output_tokens=0,
                latency_ms=25.0,
            )
        )
        assert cost < 0.051

    # Even with exact 0.05 increments totaling 0.15 via custom pricing:
    exact_tracker = TelemetryTracker(
        max_budget_usd=0.15,
        pricing_table={"unit-model": {"input": 0.05, "output": 0.0}},
    )
    for _ in range(3):
        exact_tracker.record(
            UsageMetadata(
                model="unit-model",
                input_tokens=1_000_000,
                output_tokens=0,
                latency_ms=10.0,
            )
        )

    # Next small call crosses max_budget_usd and raises immediately
    with pytest.raises(BudgetExceededError) as exc_info:
        exact_tracker.record(
            UsageMetadata(
                model="unit-model",
                input_tokens=100_000,
                output_tokens=0,
                latency_ms=12.0,
            )
        )

    assert isinstance(exc_info.value, RuntimeError)
    assert exc_info.value.max_budget_usd == 0.15
    assert exc_info.value.total_cost_usd > 0.15
    assert exact_tracker.total_calls == 4


def test_telemetry_tracker_input_validation() -> None:
    with pytest.raises(ValueError):
        TelemetryTracker(max_budget_usd=-0.01)

    tracker = TelemetryTracker()
    with pytest.raises(TypeError):
        tracker.record({"model": "gpt-4o-mini"})  # type: ignore[arg-type]
