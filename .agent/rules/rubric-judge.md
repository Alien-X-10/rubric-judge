---
trigger: always_on
---

# Rubric-Judge Workspace Invariants

Follow these invariants across all code, tests, and refactors in this repository:

1. **Environment & Package Management**: Python 3.11+ managed exclusively with `uv`. Run tests with `uv run pytest` (and `uv run pytest -v` for verification).
2. **Strict Pydantic v2 Models**: Use strict Pydantic v2 models (`ConfigDict(strict=True, extra="forbid")`) for all rubrics, verdicts, evaluation samples, and telemetry payloads.
3. **Reasoning Before Score**: In `PointwiseVerdict` and `PairwiseRawChoice`, `step_by_step_reasoning` MUST be declared as the first field before `score` or `winner` so structured generation emits reasoning before the final decision.
4. **Position-Bias Correction**: `PairwiseJudge` MUST default to `swap_positions=True`, running `(A, B)` and `(B, A)` concurrently and returning `PairwiseOutcome.POSITION_BIAS_INCONSISTENT` when normalized winners disagree.
5. **Deterministic First**: Never invoke an LLM for JSON validity, regex matching, length limits, or keyword checks. Handle deterministic validation and checks in pure Python.
6. **Budget Guardrails**: Every LLM call MUST record token counts and latency in `TelemetryTracker` and abort cleanly with `BudgetExceededError` if `max_budget_usd` is exceeded.
7. **Verification & Mocking**: Every module in `src/rubric_judge/` requires a matching `tests/test_*.py` file using mocked LLM responses (zero live API calls in unit tests), verified with `uv run pytest -v`.
