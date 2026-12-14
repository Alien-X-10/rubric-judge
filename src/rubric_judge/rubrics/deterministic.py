"""Deterministic pure-Python evaluators requiring zero LLM calls."""

from collections.abc import Iterable
import json
import re
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from rubric_judge.schemas import StrictBaseModel

_MARKDOWN_FENCE_RE = re.compile(
    r"^```(?:[a-zA-Z0-9_-]+)?[ \t]*\r?\n?(.*?)\r?\n?```$",
    re.DOTALL,
)


class DeterministicResult(StrictBaseModel):
    """Structured result emitted by a deterministic rule-based evaluator."""

    evaluator_name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class DeterministicEvaluator(Protocol):
    """Protocol for pure-Python deterministic response evaluators."""

    def evaluate(self, response: str) -> DeterministicResult:
        """Evaluate ``response`` deterministically without invoking an LLM."""
        ...


class JsonValidityEvaluator:
    """Validates JSON syntax and optional required top-level object keys."""

    def __init__(
        self,
        required_keys: Iterable[str] | None = None,
        *,
        strip_markdown_fences: bool = True,
        require_object: bool = False,
    ) -> None:
        self.required_keys: tuple[str, ...] = (
            tuple(required_keys) if required_keys is not None else ()
        )
        self.strip_markdown_fences = strip_markdown_fences
        self.require_object = require_object

    def _prepare_text(self, response: str) -> tuple[str, bool]:
        candidate = response.strip()
        if self.strip_markdown_fences:
            match = _MARKDOWN_FENCE_RE.match(candidate)
            if match is not None:
                return match.group(1).strip(), True
        return candidate, False

    def evaluate(self, response: str) -> DeterministicResult:
        """Parse ``response`` as JSON and check optional top-level key requirements."""
        candidate, fence_stripped = self._prepare_text(response)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return DeterministicResult(
                evaluator_name="JsonValidityEvaluator",
                passed=False,
                score=0.0,
                reason=f"Invalid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno}).",
                details={
                    "valid_json": False,
                    "fence_stripped": fence_stripped,
                },
            )

        parsed_type = type(parsed).__name__
        if (self.required_keys or self.require_object) and not isinstance(parsed, dict):
            return DeterministicResult(
                evaluator_name="JsonValidityEvaluator",
                passed=False,
                score=0.0,
                reason=f"Expected a JSON object, got {parsed_type}.",
                details={
                    "valid_json": True,
                    "parsed_type": parsed_type,
                    "fence_stripped": fence_stripped,
                    "missing_keys": list(self.required_keys),
                },
            )

        if self.required_keys and isinstance(parsed, dict):
            missing = [key for key in self.required_keys if key not in parsed]
            if missing:
                return DeterministicResult(
                    evaluator_name="JsonValidityEvaluator",
                    passed=False,
                    score=0.0,
                    reason=f"Missing required top-level JSON keys: {', '.join(missing)}.",
                    details={
                        "valid_json": True,
                        "parsed_type": parsed_type,
                        "fence_stripped": fence_stripped,
                        "missing_keys": missing,
                    },
                )

        return DeterministicResult(
            evaluator_name="JsonValidityEvaluator",
            passed=True,
            score=1.0,
            reason="Response is valid JSON satisfying all key constraints.",
            details={
                "valid_json": True,
                "parsed_type": parsed_type,
                "fence_stripped": fence_stripped,
                "missing_keys": [],
            },
        )


class RegexEvaluator:
    """Checks whether ``response`` matches (or avoids matching) a regular expression."""

    def __init__(
        self,
        pattern: str | re.Pattern[str],
        *,
        must_match: bool = True,
        flags: int = 0,
    ) -> None:
        self.pattern: re.Pattern[str] = (
            pattern if isinstance(pattern, re.Pattern) else re.compile(pattern, flags)
        )
        self.must_match = must_match

    def evaluate(self, response: str) -> DeterministicResult:
        """Search ``response`` against the compiled pattern."""
        match = self.pattern.search(response)
        matched = match is not None
        passed = matched if self.must_match else not matched

        if passed:
            reason = (
                f"Matched required pattern '{self.pattern.pattern}'."
                if self.must_match
                else f"Forbidden pattern '{self.pattern.pattern}' was not found."
            )
        else:
            reason = (
                f"Required pattern '{self.pattern.pattern}' did not match."
                if self.must_match
                else f"Forbidden pattern '{self.pattern.pattern}' matched '{match.group(0)}'."  # type: ignore[union-attr]
            )

        return DeterministicResult(
            evaluator_name="RegexEvaluator",
            passed=passed,
            score=1.0 if passed else 0.0,
            reason=reason,
            details={
                "pattern": self.pattern.pattern,
                "must_match": self.must_match,
                "matched": matched,
                "match": match.group(0) if match is not None else None,
            },
        )


class LengthEvaluator:
    """Validates character or word count against optional min/max bounds."""

    def __init__(
        self,
        *,
        min_length: int | None = None,
        max_length: int | None = None,
        unit: Literal["chars", "words"] = "chars",
    ) -> None:
        if unit not in ("chars", "words"):
            raise ValueError(f"Unsupported length unit '{unit}'. Expected 'chars' or 'words'.")
        if min_length is not None and min_length < 0:
            raise ValueError("min_length must be >= 0.")
        if max_length is not None and max_length < 0:
            raise ValueError("max_length must be >= 0.")
        if min_length is not None and max_length is not None and min_length > max_length:
            raise ValueError("min_length must be <= max_length.")

        self.min_length = min_length
        self.max_length = max_length
        self.unit = unit

    def evaluate(self, response: str) -> DeterministicResult:
        """Measure character or word count and compare against configured bounds."""
        length = len(response) if self.unit == "chars" else len(response.split())
        too_short = self.min_length is not None and length < self.min_length
        too_long = self.max_length is not None and length > self.max_length
        passed = not too_short and not too_long

        if too_short:
            reason = f"Length {length} {self.unit} is below min_length={self.min_length}."
        elif too_long:
            reason = f"Length {length} {self.unit} exceeds max_length={self.max_length}."
        else:
            reason = f"Length {length} {self.unit} is within configured bounds."

        return DeterministicResult(
            evaluator_name="LengthEvaluator",
            passed=passed,
            score=1.0 if passed else 0.0,
            reason=reason,
            details={
                "unit": self.unit,
                "length": length,
                "min_length": self.min_length,
                "max_length": self.max_length,
            },
        )


class ForbiddenKeywordsEvaluator:
    """Checks for forbidden substrings or PII-style keywords in a response."""

    def __init__(
        self,
        keywords: Iterable[str],
        *,
        case_sensitive: bool = False,
    ) -> None:
        keyword_list = tuple(keywords)
        if any(not kw for kw in keyword_list):
            raise ValueError("Forbidden keywords cannot contain empty strings.")
        self.keywords = keyword_list
        self.case_sensitive = case_sensitive

    def evaluate(self, response: str) -> DeterministicResult:
        """Detect any forbidden keywords present in ``response``."""
        haystack = response if self.case_sensitive else response.lower()
        found = [
            kw
            for kw in self.keywords
            if (kw if self.case_sensitive else kw.lower()) in haystack
        ]
        passed = len(found) == 0
        reason = (
            "No forbidden keywords detected."
            if passed
            else f"Detected forbidden keywords: {', '.join(found)}."
        )
        return DeterministicResult(
            evaluator_name="ForbiddenKeywordsEvaluator",
            passed=passed,
            score=1.0 if passed else 0.0,
            reason=reason,
            details={
                "found_keywords": found,
                "case_sensitive": self.case_sensitive,
            },
        )
