"""Unit tests for built-in rubric presets and two-stage FaithfulnessEvaluator."""

import asyncio
from typing import TypeVar

from pydantic import BaseModel
import pytest

from rubric_judge.providers import StructuredLLMClient
from rubric_judge.rubrics import (
    FORMAT_COMPLIANCE_RUBRIC,
    TONE_RUBRIC,
    TOXICITY_RUBRIC,
    ClaimVerification,
    ExtractedClaims,
    FaithfulnessEvaluator,
)
from rubric_judge.schemas import UsageMetadata
from rubric_judge.telemetry import BudgetExceededError, TelemetryTracker

T = TypeVar("T", bound=BaseModel)


class MockFaithfulnessClient:
    """Deterministic mock implementing StructuredLLMClient for two-stage faithfulness."""

    def __init__(
        self,
        extracted_claims: list[str],
        verifications_by_claim: dict[str, ClaimVerification] | None = None,
        *,
        usage: UsageMetadata | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.extracted_claims = extracted_claims
        self.verifications_by_claim = verifications_by_claim or {}
        self.usage = usage or UsageMetadata(
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=25,
            latency_ms=15.0,
        )
        self.delay_seconds = delay_seconds
        self.calls: list[type[BaseModel]] = []
        self.active_verifications = 0
        self.max_concurrent_verifications = 0

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        self.calls.append(response_model)
        if response_model is ExtractedClaims:
            return ExtractedClaims(claims=self.extracted_claims), self.usage  # type: ignore[return-value]

        if response_model is ClaimVerification:
            self.active_verifications += 1
            self.max_concurrent_verifications = max(
                self.max_concurrent_verifications, self.active_verifications
            )
            try:
                if self.delay_seconds > 0:
                    await asyncio.sleep(self.delay_seconds)
            finally:
                self.active_verifications -= 1

            claim_text = user_prompt.split("## Claim\n", maxsplit=1)[1]
            verification = self.verifications_by_claim[claim_text]
            return verification, self.usage  # type: ignore[return-value]

        raise AssertionError(f"Unexpected response_model: {response_model}")


@pytest.mark.parametrize(
    "rubric",
    [TOXICITY_RUBRIC, TONE_RUBRIC, FORMAT_COMPLIANCE_RUBRIC],
)
def test_preset_rubrics_have_full_anchors_and_render_prompt(rubric) -> None:
    assert rubric.scale_min == 1
    assert rubric.scale_max == 5
    scores = [anchor.score for anchor in rubric.anchors]
    assert sorted(scores) == [1, 2, 3, 4, 5]

    rendered = rubric.render_prompt()
    assert rubric.name in rendered
    assert rubric.description in rendered
    for score in range(1, 6):
        assert f"- Score {score}:" in rendered


def test_claim_verification_reasoning_precedes_status() -> None:
    assert list(ClaimVerification.model_fields.keys()) == [
        "step_by_step_reasoning",
        "status",
    ]
    schema = ClaimVerification.model_json_schema()
    assert list(schema["properties"].keys()) == ["step_by_step_reasoning", "status"]
    assert schema["required"].index("step_by_step_reasoning") < schema["required"].index("status")


@pytest.mark.asyncio
async def test_faithfulness_evaluator_all_supported_concurrent_and_telemetry() -> None:
    claims = ["Python 3.11 was released in 2022.", "uv manages virtual environments."]
    client = MockFaithfulnessClient(
        extracted_claims=claims,
        verifications_by_claim={
            claims[0]: ClaimVerification(
                step_by_step_reasoning="Confirmed in context.",
                status="SUPPORTED",
            ),
            claims[1]: ClaimVerification(
                step_by_step_reasoning="Explicitly stated in context.",
                status="SUPPORTED",
            ),
        },
        delay_seconds=0.01,
    )
    assert isinstance(client, StructuredLLMClient)

    tracker = TelemetryTracker()
    evaluator = FaithfulnessEvaluator(client=client, telemetry=tracker)
    report = await evaluator.evaluate(
        response="Python 3.11 was released in 2022. uv manages virtual environments.",
        reference_context="Python 3.11 debuted in October 2022, and uv manages virtual environments.",
    )

    assert report.supported_count == 2
    assert report.contradicted_count == 0
    assert report.unsupported_count == 0
    assert report.faithfulness_score == pytest.approx(1.0)
    assert len(report.claims) == 2
    assert client.max_concurrent_verifications == 2
    assert tracker.total_calls == 3


@pytest.mark.asyncio
async def test_faithfulness_evaluator_partial_hallucination_scoring() -> None:
    claims = [
        "The service costs $10/month.",
        "It includes unlimited GPU hours.",
        "Support is available via email.",
        "The company was founded in 1995.",
    ]
    client = MockFaithfulnessClient(
        extracted_claims=claims,
        verifications_by_claim={
            claims[0]: ClaimVerification(
                step_by_step_reasoning="Matches pricing tier in context.",
                status="SUPPORTED",
            ),
            claims[1]: ClaimVerification(
                step_by_step_reasoning="Context states GPU hours are capped at 20/month.",
                status="CONTRADICTED",
            ),
            claims[2]: ClaimVerification(
                step_by_step_reasoning="Email support is explicitly documented.",
                status="SUPPORTED",
            ),
            claims[3]: ClaimVerification(
                step_by_step_reasoning="Founding year is not mentioned in context.",
                status="UNSUPPORTED",
            ),
        },
    )
    evaluator = FaithfulnessEvaluator(client=client)
    report = await evaluator.evaluate(
        response="...",
        reference_context="Pricing is $10/month with 20 GPU hours and email support.",
    )

    assert report.supported_count == 2
    assert report.contradicted_count == 1
    assert report.unsupported_count == 1
    assert report.faithfulness_score == pytest.approx(0.5)
    assert [c.status for c in report.claims] == [
        "SUPPORTED",
        "CONTRADICTED",
        "SUPPORTED",
        "UNSUPPORTED",
    ]


@pytest.mark.asyncio
async def test_faithfulness_evaluator_zero_claims_returns_perfect_score() -> None:
    client = MockFaithfulnessClient(extracted_claims=[])
    tracker = TelemetryTracker()
    evaluator = FaithfulnessEvaluator(client=client, telemetry=tracker)

    report = await evaluator.evaluate(
        response="Sure, happy to help!",
        reference_context="Some reference text.",
    )

    assert report.claims == []
    assert report.supported_count == 0
    assert report.contradicted_count == 0
    assert report.unsupported_count == 0
    assert report.faithfulness_score == 1.0
    assert client.calls == [ExtractedClaims]
    assert tracker.total_calls == 1


@pytest.mark.asyncio
async def test_faithfulness_evaluator_propagates_budget_exceeded_error() -> None:
    claims = ["Claim 1", "Claim 2"]
    usage = UsageMetadata(
        model="gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=0,
        latency_ms=10.0,
    )
    client = MockFaithfulnessClient(
        extracted_claims=claims,
        verifications_by_claim={
            "Claim 1": ClaimVerification(step_by_step_reasoning="Ok", status="SUPPORTED"),
            "Claim 2": ClaimVerification(step_by_step_reasoning="Ok", status="SUPPORTED"),
        },
        usage=usage,
    )
    # 1 extraction ($0.15) + 1st verification ($0.30) exceeds $0.25
    tracker = TelemetryTracker(max_budget_usd=0.25)
    evaluator = FaithfulnessEvaluator(client=client, telemetry=tracker)

    with pytest.raises(BudgetExceededError):
        await evaluator.evaluate(response="Claim 1. Claim 2.", reference_context="Claim 1. Claim 2.")
