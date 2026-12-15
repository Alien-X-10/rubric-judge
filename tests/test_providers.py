"""Unit tests for StructuredLLMClient protocol and LiteLLMClient retry/telemetry behavior."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import litellm
from litellm import exceptions as litellm_exceptions
import pytest
from pydantic import ValidationError

from rubric_judge.providers import LiteLLMClient, StructuredLLMClient
from rubric_judge.schemas import PointwiseVerdict


def test_litellm_client_satisfies_protocol() -> None:
    client = LiteLLMClient(model="gpt-4o-mini")
    assert isinstance(client, StructuredLLMClient)


def test_litellm_client_validates_init_params() -> None:
    with pytest.raises(ValueError):
        LiteLLMClient(max_retries=-1)
    with pytest.raises(ValueError):
        LiteLLMClient(base_delay=-0.1)
    with pytest.raises(ValueError):
        LiteLLMClient(max_delay=-1.0)


@pytest.mark.asyncio
async def test_litellm_client_exponential_backoff_retries_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rate_limit_err = litellm_exceptions.RateLimitError(
        "rate limit", llm_provider="openai", model="gpt-4o-mini"
    )
    ok_response = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"step_by_step_reasoning": "Recovered on retry.", "score": 4, "confidence": "medium"}',
                    parsed=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )

    mock_acompletion = AsyncMock(side_effect=[rate_limit_err, rate_limit_err, ok_response])
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client = LiteLLMClient(model="gpt-4o-mini", max_retries=3, base_delay=0.5, max_delay=10.0)
    verdict, usage = await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert verdict.score == 4
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5
    assert mock_acompletion.await_count == 3
    assert sleep_delays == [0.5, 1.0]


@pytest.mark.asyncio
async def test_litellm_client_raises_after_exhausting_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    err = litellm_exceptions.APIConnectionError(
        "network down", llm_provider="openai", model="gpt-4o-mini"
    )
    mock_acompletion = AsyncMock(side_effect=err)
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client = LiteLLMClient(model="gpt-4o-mini", max_retries=2, base_delay=0.25, max_delay=10.0)
    with pytest.raises(litellm_exceptions.APIConnectionError):
        await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert mock_acompletion.await_count == 3
    assert sleep_delays == [0.25, 0.5]


@pytest.mark.asyncio
async def test_litellm_client_fails_fast_on_non_retryable_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth_err = litellm_exceptions.AuthenticationError(
        "invalid key", llm_provider="openai", model="gpt-4o-mini"
    )
    mock_acompletion = AsyncMock(side_effect=auth_err)
    sleep_mock = AsyncMock()

    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)
    monkeypatch.setattr(asyncio, "sleep", sleep_mock)

    client = LiteLLMClient(model="gpt-4o-mini", max_retries=3)
    with pytest.raises(litellm_exceptions.AuthenticationError):
        await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert mock_acompletion.await_count == 1
    sleep_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_litellm_client_token_extraction_variants_and_fenced_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fenced_content = (
        "```json\n"
        '{"step_by_step_reasoning": "Clear and accurate.", "score": 5, "confidence": "high"}\n'
        "```"
    )
    response = SimpleNamespace(
        model=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=fenced_content, parsed=None))],
        usage={"input_tokens": 0, "output_tokens": 22},
    )
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(return_value=response))

    client = LiteLLMClient(model="fallback-model")
    verdict, usage = await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert verdict.score == 5
    assert usage.model == "fallback-model"
    assert usage.input_tokens == 0
    assert usage.output_tokens == 22


@pytest.mark.asyncio
async def test_litellm_client_uses_preparsed_message_and_handles_missing_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preparsed = PointwiseVerdict(
        step_by_step_reasoning="Already parsed.",
        score=3,
        confidence="low",
    )
    response = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[SimpleNamespace(message=SimpleNamespace(content=None, parsed=preparsed))],
        usage=None,
    )
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(return_value=response))

    client = LiteLLMClient(model="gpt-4o-mini")
    verdict, usage = await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert verdict == preparsed
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0


@pytest.mark.asyncio
async def test_litellm_client_raises_on_invalid_json_or_empty_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_json_resp = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[SimpleNamespace(message=SimpleNamespace(content="{not valid json", parsed=None))],
        usage=None,
    )
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(return_value=bad_json_resp))

    client = LiteLLMClient(model="gpt-4o-mini", max_retries=2)
    with pytest.raises(ValidationError):
        await client.generate_structured("sys", "usr", PointwiseVerdict)

    empty_resp = SimpleNamespace(model="gpt-4o-mini", choices=[], usage=None)
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(return_value=empty_resp))
    with pytest.raises(ValueError, match="no choices"):
        await client.generate_structured("sys", "usr", PointwiseVerdict)


@pytest.mark.asyncio
async def test_litellm_client_primary_succeeds_without_touching_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ok_resp = SimpleNamespace(
        model=None,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"step_by_step_reasoning": "Primary ok.", "score": 5, "confidence": "high"}',
                    parsed=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )
    called_models: list[str] = []

    async def fake_acompletion(**kwargs):
        called_models.append(kwargs["model"])
        return ok_resp

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    client = LiteLLMClient(
        model="gpt-4o-mini",
        fallback_models=["gemini/gemini-3.1-flash-lite", "gemini/gemini-2.5-flash"],
    )
    verdict, usage = await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert verdict.score == 5
    assert called_models == ["gpt-4o-mini"]
    assert usage.model == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_litellm_client_falls_back_through_chain_and_records_winning_model(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    called_models: list[str] = []

    async def fake_acompletion(**kwargs):
        model_name = kwargs["model"]
        called_models.append(model_name)
        if model_name == "gpt-4o-mini":
            raise litellm_exceptions.AuthenticationError(
                "missing openai key", llm_provider="openai", model=model_name
            )
        if model_name == "gemini/gemini-3.1-flash-lite":
            raise litellm_exceptions.RateLimitError(
                "quota exceeded", llm_provider="gemini", model=model_name
            )
        return SimpleNamespace(
            model=None,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"step_by_step_reasoning": "3rd model succeeded.", "score": 4, "confidence": "medium"}',
                        parsed=None,
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=50),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    client = LiteLLMClient(
        model="gpt-4o-mini",
        fallback_models=[
            "gpt-4o-mini",  # duplicate should be deduplicated
            "gemini/gemini-3.1-flash-lite",
            "gemini/gemini-2.5-flash",
        ],
        max_retries=1,
        base_delay=0.01,
    )

    with caplog.at_level("WARNING"):
        verdict, usage = await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert verdict.score == 4
    # Primary fails fast (1 call), 2nd fails after 1 retry (2 calls), 3rd succeeds (1 call)
    assert called_models == [
        "gpt-4o-mini",
        "gemini/gemini-3.1-flash-lite",
        "gemini/gemini-3.1-flash-lite",
        "gemini/gemini-2.5-flash",
    ]
    assert usage.model == "gemini/gemini-2.5-flash"
    assert "falling back to 'gemini/gemini-3.1-flash-lite'" in caplog.text
    assert "falling back to 'gemini/gemini-2.5-flash'" in caplog.text


@pytest.mark.asyncio
async def test_litellm_client_second_model_fallback_records_exact_model_for_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_acompletion(**kwargs):
        if kwargs["model"] == "gpt-4o-mini":
            raise litellm_exceptions.NotFoundError(
                "not found", llm_provider="openai", model="gpt-4o-mini"
            )
        return SimpleNamespace(
            model=None,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"step_by_step_reasoning": "2nd model ok.", "score": 5, "confidence": "high"}',
                        parsed=None,
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    client = LiteLLMClient(
        model="gpt-4o-mini",
        fallback_models=["gemini/gemini-3.1-flash-lite", "gemini/gemini-2.5-flash"],
    )
    verdict, usage = await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert verdict.score == 5
    assert usage.model == "gemini/gemini-3.1-flash-lite"


@pytest.mark.asyncio
async def test_litellm_client_exhausting_all_fallback_models_lists_attempted_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_acompletion(**kwargs):
        raise litellm_exceptions.APIConnectionError(
            f"failed {kwargs['model']}", llm_provider="litellm", model=kwargs["model"]
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    client = LiteLLMClient(
        model="gpt-4o-mini",
        fallback_models=["gemini/gemini-3.1-flash-lite", "gemini/gemini-2.5-flash"],
        max_retries=0,
    )

    with pytest.raises(litellm_exceptions.APIConnectionError) as exc_info:
        await client.generate_structured("sys", "usr", PointwiseVerdict)

    message = str(exc_info.value)
    assert "gpt-4o-mini" in message
    assert "gemini/gemini-3.1-flash-lite" in message
    assert "gemini/gemini-2.5-flash" in message


@pytest.mark.asyncio
async def test_litellm_client_passes_drop_params_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(
        model="gemini/gemini-3.5-flash-lite",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"step_by_step_reasoning": "Handled unsupported params cleanly.", "score": 4, "confidence": "high"}',
                    parsed=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=15),
    )
    mock_acompletion = AsyncMock(return_value=response)
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    client = LiteLLMClient(model="gemini/gemini-3.5-flash-lite")
    verdict, usage = await client.generate_structured("sys", "usr", PointwiseVerdict)

    assert verdict.score == 4
    assert usage.model == "gemini/gemini-3.5-flash-lite"
    assert mock_acompletion.await_args.kwargs["drop_params"] is True
