"""Async LLM provider protocol and LiteLLM structured-output adapter."""

import asyncio
from collections.abc import Sequence
import logging
import time
from typing import Any, Protocol, TypeVar, runtime_checkable

import litellm
from litellm import exceptions as litellm_exceptions
from pydantic import BaseModel, ValidationError

from rubric_judge.schemas import UsageMetadata

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_NON_RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    asyncio.CancelledError,
    ValidationError,
    litellm_exceptions.AuthenticationError,
    litellm_exceptions.PermissionDeniedError,
    litellm_exceptions.BadRequestError,
    litellm_exceptions.InvalidRequestError,
    litellm_exceptions.NotFoundError,
    litellm_exceptions.ContextWindowExceededError,
    litellm_exceptions.ContentPolicyViolationError,
    litellm_exceptions.UnprocessableEntityError,
    litellm_exceptions.UnsupportedParamsError,
    litellm_exceptions.JSONSchemaValidationError,
)


@runtime_checkable
class StructuredLLMClient(Protocol):
    """Protocol for async LLM clients that return validated Pydantic models and usage telemetry."""

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        """Generate a structured response matching ``response_model`` with usage metadata."""
        ...


def _strip_markdown_fence(raw_text: str) -> str:
    """Remove an outer Markdown code fence if the model wrapped a JSON payload."""
    stripped = raw_text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _read_non_negative_int(source: Any, *keys: str) -> int:
    """Extract the first non-negative integer field from a mapping or attribute object."""
    if source is None:
        return 0
    for key in keys:
        value = source.get(key) if isinstance(source, dict) else getattr(source, key, None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return 0


def _parse_structured_response(response: Any, response_model: type[T]) -> T:
    """Validate the first choice from a LiteLLM completion response into ``response_model``."""
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("LLM response contained no choices.")

    message = getattr(choices[0], "message", None)
    if message is None:
        raise ValueError("LLM response choice contained no message.")

    parsed = getattr(message, "parsed", None)
    if isinstance(parsed, response_model):
        return parsed
    if isinstance(parsed, dict):
        return response_model.model_validate(parsed)

    content = getattr(message, "content", None)
    if content is None:
        raise ValueError("LLM response message contained no content.")
    if isinstance(content, response_model):
        return content
    if isinstance(content, dict):
        return response_model.model_validate(content)
    if isinstance(content, str):
        cleaned = _strip_markdown_fence(content)
        if not cleaned:
            raise ValueError("LLM response content is empty.")
        return response_model.model_validate_json(cleaned)

    raise TypeError(f"Unsupported LLM response content type: {type(content).__name__}")


def _build_usage_metadata(response: Any, active_model: str, latency_ms: float) -> UsageMetadata:
    """Extract token counts and latency into a strict ``UsageMetadata`` payload."""
    raw_model = getattr(response, "model", None)
    model_name = raw_model if isinstance(raw_model, str) and raw_model else active_model
    usage = getattr(response, "usage", None)
    input_tokens = _read_non_negative_int(usage, "prompt_tokens", "input_tokens")
    output_tokens = _read_non_negative_int(usage, "completion_tokens", "output_tokens")
    return UsageMetadata(
        model=model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=max(0.0, latency_ms),
    )


def _attach_chain_context(exc: Exception, candidates: Sequence[str]) -> None:
    """Attach attempted fallback model context to ``exc`` before re-raising."""
    note = f"All candidate models failed in order: {', '.join(candidates)}"
    exc.add_note(note)
    if len(candidates) > 1:
        raw_message = getattr(exc, "message", None)
        if isinstance(raw_message, str):
            try:
                setattr(exc, "message", f"{raw_message} ({note})")
            except (AttributeError, TypeError):
                pass
        if exc.args and isinstance(exc.args[0], str):
            try:
                exc.args = (f"{exc.args[0]} ({note})", *exc.args[1:])
            except (AttributeError, TypeError):
                pass


class LiteLLMClient:
    """Async structured-output LLM adapter backed by ``litellm.acompletion``."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        fallback_models: Sequence[str] | None = None,
        temperature: float = 0.0,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        timeout: float | None = 60.0,
        api_key: str | None = None,
        api_base: str | None = None,
        **litellm_kwargs: Any,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if base_delay < 0.0:
            raise ValueError("base_delay must be >= 0.0.")
        if max_delay < 0.0:
            raise ValueError("max_delay must be >= 0.0.")

        self.model = model
        self.fallback_models = list(fallback_models) if fallback_models else []
        self.temperature = temperature
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.timeout = timeout
        self.api_key = api_key
        self.api_base = api_base
        self._extra_kwargs = dict(litellm_kwargs)

    def _candidate_models(self) -> list[str]:
        """Return deduplicated ordered list of primary and fallback models."""
        return list(dict.fromkeys(m for m in [self.model, *self.fallback_models] if m))

    async def _call_with_retry(self, request_kwargs: dict[str, Any]) -> Any:
        """Invoke ``litellm.acompletion`` with exponential backoff on transient failures."""
        for attempt in range(self.max_retries + 1):
            try:
                return await litellm.acompletion(**request_kwargs)
            except _NON_RETRYABLE_EXCEPTIONS:
                raise
            except Exception:
                if attempt >= self.max_retries:
                    raise
                delay = min(self.base_delay * (2**attempt), self.max_delay)
                await asyncio.sleep(delay)
        raise RuntimeError("Unreachable retry loop termination.")  # pragma: no cover

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        """Generate and validate a structured Pydantic verdict alongside usage telemetry."""
        candidates = self._candidate_models()
        base_kwargs: dict[str, Any] = {
            **self._extra_kwargs,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": response_model,
            "temperature": self.temperature,
            "drop_params": True,
        }
        if self.timeout is not None:
            base_kwargs["timeout"] = self.timeout
        if self.api_key is not None:
            base_kwargs["api_key"] = self.api_key
        if self.api_base is not None:
            base_kwargs["api_base"] = self.api_base

        last_exc: Exception | None = None
        start = time.perf_counter()

        for idx, candidate_model in enumerate(candidates):
            request_kwargs = {**base_kwargs, "model": candidate_model}
            try:
                response = await self._call_with_retry(request_kwargs)
                parsed = _parse_structured_response(response, response_model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(candidates):
                    next_model = candidates[idx + 1]
                    logger.warning(
                        "Model %r failed (%s: %s); falling back to %r.",
                        candidate_model,
                        type(exc).__name__,
                        exc,
                        next_model,
                    )
                continue

            latency_ms = (time.perf_counter() - start) * 1000.0
            usage = _build_usage_metadata(response, candidate_model, latency_ms)
            return parsed, usage

        if last_exc is None:
            raise ValueError("No candidate models configured for LiteLLMClient.")
        _attach_chain_context(last_exc, candidates)
        raise last_exc
