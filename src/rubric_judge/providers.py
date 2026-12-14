"""Async LLM provider protocol and LiteLLM structured-output adapter."""

import asyncio
import time
from typing import Any, Protocol, TypeVar, runtime_checkable

import litellm
from litellm import exceptions as litellm_exceptions
from pydantic import BaseModel, ValidationError

from rubric_judge.schemas import UsageMetadata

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


def _build_usage_metadata(response: Any, default_model: str, latency_ms: float) -> UsageMetadata:
    """Extract token counts and latency into a strict ``UsageMetadata`` payload."""
    raw_model = getattr(response, "model", None)
    model_name = raw_model if isinstance(raw_model, str) and raw_model else default_model
    usage = getattr(response, "usage", None)
    input_tokens = _read_non_negative_int(usage, "prompt_tokens", "input_tokens")
    output_tokens = _read_non_negative_int(usage, "completion_tokens", "output_tokens")
    return UsageMetadata(
        model=model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=max(0.0, latency_ms),
    )


class LiteLLMClient:
    """Async structured-output LLM adapter backed by ``litellm.acompletion``."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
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
        self.temperature = temperature
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.timeout = timeout
        self.api_key = api_key
        self.api_base = api_base
        self._extra_kwargs = dict(litellm_kwargs)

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
        request_kwargs: dict[str, Any] = {
            **self._extra_kwargs,
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": response_model,
            "temperature": self.temperature,
        }
        if self.timeout is not None:
            request_kwargs["timeout"] = self.timeout
        if self.api_key is not None:
            request_kwargs["api_key"] = self.api_key
        if self.api_base is not None:
            request_kwargs["api_base"] = self.api_base

        start = time.perf_counter()
        response = await self._call_with_retry(request_kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        parsed = _parse_structured_response(response, response_model)
        usage = _build_usage_metadata(response, self.model, latency_ms)
        return parsed, usage
