"""Unit tests for strict Pydantic v2 schemas, prompt rendering, and mocked structured parsing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import litellm
import pytest
from pydantic import ValidationError

from rubric_judge.providers import LiteLLMClient
from rubric_judge.schemas import (
    CriterionAnchor,
    EvalSample,
    PairwiseOutcome,
    PairwiseRawChoice,
    PairwiseVerdict,
    PointwiseVerdict,
    Rubric,
    UsageMetadata,
)


def _mock_litellm_response(
    content: str,
    *,
    model: str = "gpt-4o-mini",
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, parsed=None))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


def test_pointwise_verdict_reasoning_precedes_score() -> None:
    field_names = list(PointwiseVerdict.model_fields.keys())
    assert field_names == ["step_by_step_reasoning", "score", "confidence"]

    schema = PointwiseVerdict.model_json_schema()
    property_names = list(schema["properties"].keys())
    assert property_names[0] == "step_by_step_reasoning"
    assert property_names.index("step_by_step_reasoning") < property_names.index("score")
    assert schema["required"].index("step_by_step_reasoning") < schema["required"].index("score")


def test_pairwise_raw_choice_reasoning_precedes_winner() -> None:
    field_names = list(PairwiseRawChoice.model_fields.keys())
    assert field_names == ["step_by_step_reasoning", "winner"]

    schema = PairwiseRawChoice.model_json_schema()
    property_names = list(schema["properties"].keys())
    assert property_names == ["step_by_step_reasoning", "winner"]
    assert schema["required"].index("step_by_step_reasoning") < schema["required"].index("winner")


def test_rubric_render_prompt_orders_anchors_and_includes_examples() -> None:
    rubric = Rubric(
        name="Groundedness",
        description="Measures whether claims are supported by the reference context.",
        scale_min=1,
        scale_max=5,
        pass_threshold=4.0,
        anchors=[
            CriterionAnchor(
                score=5,
                description="Fully supported with zero hallucinations.",
                example_output="Every claim cites the provided text accurately.",
            ),
            CriterionAnchor(score=1, description="Contradicts or fabricates core facts."),
            CriterionAnchor(score=3, description="Mostly accurate with minor unsupported details."),
        ],
    )

    rendered = rubric.render_prompt()
    assert "### Rubric: Groundedness" in rendered
    assert "Description: Measures whether claims are supported by the reference context." in rendered
    assert "Scale: 1 to 5 (integers)" in rendered
    assert "Example: Every claim cites the provided text accurately." in rendered

    idx_1 = rendered.index("- Score 1: Contradicts or fabricates core facts.")
    idx_3 = rendered.index("- Score 3: Mostly accurate with minor unsupported details.")
    idx_5 = rendered.index("- Score 5: Fully supported with zero hallucinations.")
    assert idx_1 < idx_3 < idx_5


def test_strict_validation_rejects_coercion_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PointwiseVerdict(
            step_by_step_reasoning="Reasoning first.",
            score="4",  # type: ignore[arg-type]
            confidence="high",
        )

    with pytest.raises(ValidationError):
        EvalSample(
            id="sample-1",
            prompt="What is 2+2?",
            response="4",
            unexpected_field=True,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        UsageMetadata(model="gpt-4o-mini", input_tokens=-1, output_tokens=10, latency_ms=12.5)


def test_rubric_validation_enforces_scale_and_anchor_bounds() -> None:
    with pytest.raises(ValidationError):
        Rubric(
            name="BadScale",
            description="Invalid scale bounds",
            scale_min=5,
            scale_max=5,
            anchors=[CriterionAnchor(score=5, description="Only score")],
        )

    with pytest.raises(ValidationError):
        Rubric(
            name="OutOfRangeAnchor",
            description="Anchor score exceeds scale_max",
            scale_min=1,
            scale_max=5,
            anchors=[CriterionAnchor(score=6, description="Too high")],
        )

    with pytest.raises(ValidationError):
        Rubric(
            name="BadThreshold",
            description="Threshold outside scale",
            scale_min=1,
            scale_max=5,
            pass_threshold=6.0,
            anchors=[CriterionAnchor(score=1, description="Low")],
        )


def test_pairwise_verdict_and_outcome_enum() -> None:
    fwd = PairwiseRawChoice(step_by_step_reasoning="A is clearer.", winner="A")
    rev = PairwiseRawChoice(step_by_step_reasoning="B (which was A) is clearer.", winner="B")

    verdict = PairwiseVerdict(
        outcome=PairwiseOutcome.A_WINS,
        forward_choice=fwd,
        reverse_choice=rev,
        position_consistent=True,
        reasoning_forward=fwd.step_by_step_reasoning,
        reasoning_reverse=rev.step_by_step_reasoning,
    )
    assert verdict.outcome is PairwiseOutcome.A_WINS
    assert verdict.position_consistent is True


@pytest.mark.asyncio
async def test_mocked_litellm_client_structured_parsing_pointwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = (
        '{"step_by_step_reasoning": "Matches all anchor 5 requirements.", '
        '"score": 5, "confidence": "high"}'
    )
    mock_acompletion = AsyncMock(
        return_value=_mock_litellm_response(
            payload, model="gpt-4o-mini", prompt_tokens=210, completion_tokens=38
        )
    )
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    client = LiteLLMClient(model="gpt-4o-mini")
    verdict, usage = await client.generate_structured(
        system_prompt="You are an impartial judge.",
        user_prompt="Evaluate the response.",
        response_model=PointwiseVerdict,
    )

    assert isinstance(verdict, PointwiseVerdict)
    assert verdict.step_by_step_reasoning == "Matches all anchor 5 requirements."
    assert verdict.score == 5
    assert verdict.confidence == "high"

    assert isinstance(usage, UsageMetadata)
    assert usage.model == "gpt-4o-mini"
    assert usage.input_tokens == 210
    assert usage.output_tokens == 38
    assert usage.latency_ms >= 0.0

    call_kwargs = mock_acompletion.await_args.kwargs
    assert call_kwargs["model"] == "gpt-4o-mini"
    assert call_kwargs["response_format"] is PointwiseVerdict
    assert call_kwargs["messages"] == [
        {"role": "system", "content": "You are an impartial judge."},
        {"role": "user", "content": "Evaluate the response."},
    ]


@pytest.mark.asyncio
async def test_mocked_litellm_client_structured_parsing_pairwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = '{"step_by_step_reasoning": "Response B is more concise and accurate.", "winner": "B"}'
    mock_acompletion = AsyncMock(
        return_value=_mock_litellm_response(
            payload, model="anthropic/claude-3-5-sonnet", prompt_tokens=300, completion_tokens=50
        )
    )
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    client = LiteLLMClient(model="anthropic/claude-3-5-sonnet")
    choice, usage = await client.generate_structured(
        system_prompt="Compare A and B.",
        user_prompt="Pick the better response.",
        response_model=PairwiseRawChoice,
    )

    assert isinstance(choice, PairwiseRawChoice)
    assert choice.winner == "B"
    assert usage.model == "anthropic/claude-3-5-sonnet"
    assert usage.input_tokens == 300
    assert usage.output_tokens == 50
