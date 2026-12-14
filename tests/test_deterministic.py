"""Unit tests for deterministic pure-Python evaluators."""

import re

from pydantic import ValidationError
import pytest

from rubric_judge.rubrics import (
    DeterministicEvaluator,
    DeterministicResult,
    ForbiddenKeywordsEvaluator,
    JsonValidityEvaluator,
    LengthEvaluator,
    RegexEvaluator,
)


def test_deterministic_result_strict_validation() -> None:
    res = DeterministicResult(
        evaluator_name="Test",
        passed=True,
        score=1.0,
        reason="OK",
    )
    assert res.details == {}

    with pytest.raises(ValidationError):
        DeterministicResult(
            evaluator_name="Test",
            passed=False,
            score=1.5,
            reason="Out of range",
        )

    with pytest.raises(ValidationError):
        DeterministicResult(
            evaluator_name="Test",
            passed=True,
            score=1.0,
            reason="OK",
            extra_field=123,  # type: ignore[call-arg]
        )


def test_json_validity_evaluator_plain_fenced_and_required_keys() -> None:
    evaluator = JsonValidityEvaluator(required_keys=["answer", "confidence"])
    assert isinstance(evaluator, DeterministicEvaluator)

    valid = evaluator.evaluate('{"answer": "Paris", "confidence": 0.99}')
    assert valid.passed is True
    assert valid.score == 1.0
    assert valid.details["missing_keys"] == []

    fenced = evaluator.evaluate('```json\n{"answer": "Paris", "confidence": 0.99}\n```')
    assert fenced.passed is True
    assert fenced.score == 1.0
    assert fenced.details["fence_stripped"] is True

    strict_unfenced = JsonValidityEvaluator(strip_markdown_fences=False)
    fenced_rejected = strict_unfenced.evaluate('```json\n{"answer": "Paris"}\n```')
    assert fenced_rejected.passed is False
    assert fenced_rejected.score == 0.0

    missing_key = evaluator.evaluate('{"answer": "Paris"}')
    assert missing_key.passed is False
    assert missing_key.score == 0.0
    assert missing_key.details["missing_keys"] == ["confidence"]

    non_object = evaluator.evaluate('["Paris", "Lyon"]')
    assert non_object.passed is False
    assert non_object.score == 0.0

    invalid = evaluator.evaluate("{broken json")
    assert invalid.passed is False
    assert invalid.score == 0.0

    array_ok = JsonValidityEvaluator().evaluate('[1, 2, 3]')
    assert array_ok.passed is True


def test_regex_evaluator_required_and_forbidden_matches() -> None:
    require_citation = RegexEvaluator(r"\[\d+\]")
    assert isinstance(require_citation, DeterministicEvaluator)

    hit = require_citation.evaluate("Water boils at 100C [1].")
    assert hit.passed is True
    assert hit.score == 1.0
    assert hit.details["match"] == "[1]"

    miss = require_citation.evaluate("Water boils at 100C.")
    assert miss.passed is False
    assert miss.score == 0.0

    forbid_apology = RegexEvaluator(re.compile(r"\bas an ai\b", re.IGNORECASE), must_match=False)
    clean = forbid_apology.evaluate("Here is the concise summary.")
    assert clean.passed is True
    assert clean.score == 1.0

    caught = forbid_apology.evaluate("Sorry, As an AI I cannot do that.")
    assert caught.passed is False
    assert caught.score == 0.0


def test_length_evaluator_chars_and_words_bounds() -> None:
    char_eval = LengthEvaluator(min_length=5, max_length=12, unit="chars")
    assert isinstance(char_eval, DeterministicEvaluator)

    assert char_eval.evaluate("hello!").passed is True
    assert char_eval.evaluate("hi").passed is False
    assert char_eval.evaluate("this is way too long").passed is False

    word_eval = LengthEvaluator(min_length=2, max_length=4, unit="words")
    assert word_eval.evaluate("two words").passed is True
    assert word_eval.evaluate("one").passed is False
    assert word_eval.evaluate("one two three four five").passed is False
    assert word_eval.evaluate("   ").details["length"] == 0

    with pytest.raises(ValueError):
        LengthEvaluator(min_length=-1)
    with pytest.raises(ValueError):
        LengthEvaluator(min_length=10, max_length=5)
    with pytest.raises(ValueError):
        LengthEvaluator(unit="tokens")  # type: ignore[arg-type]


def test_forbidden_keywords_evaluator_case_insensitive_and_sensitive() -> None:
    pii_eval = ForbiddenKeywordsEvaluator(["ssn", "api_key", "password"])
    assert isinstance(pii_eval, DeterministicEvaluator)

    safe = pii_eval.evaluate("Use environment variables for configuration.")
    assert safe.passed is True
    assert safe.score == 1.0
    assert safe.details["found_keywords"] == []

    leaked = pii_eval.evaluate("My SSN is 123-45-6789 and PASSWORD is secret.")
    assert leaked.passed is False
    assert leaked.score == 0.0
    assert leaked.details["found_keywords"] == ["ssn", "password"]

    sensitive_eval = ForbiddenKeywordsEvaluator(["SECRET"], case_sensitive=True)
    assert sensitive_eval.evaluate("this is secret").passed is True
    assert sensitive_eval.evaluate("this is SECRET").passed is False

    with pytest.raises(ValueError):
        ForbiddenKeywordsEvaluator([""])
