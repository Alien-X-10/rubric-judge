# rubric-judge

A Python 3.11+ framework for **calibrated, bias-aware, deterministic-first LLM-as-a-judge evaluation**.

Ad-hoc LLM judge prompts suffer from silent failure modes: arbitrary 1–5 scales without concrete anchors, position bias in A/B comparisons, wasted tokens checking rules Python can validate in microseconds, and unmeasured drift relative to human raters. `rubric-judge` replaces ad-hoc prompting with strict Pydantic v2 structured schemas, concurrent position-swap verification, statistical calibration against human labels, and hard USD budget guardrails.

---

## Core Engineering Hooks

1. **Reasoning-Before-Score Schema Ordering**
   `PointwiseVerdict`, `PairwiseRawChoice`, and `ClaimVerification` use strict Pydantic v2 models (`ConfigDict(strict=True, extra="forbid")`) with `step_by_step_reasoning` declared as the first field ahead of `score`, `winner`, or `status`. Autoregressive structured outputs must justify their decision against rubric anchors before emitting the label.

2. **Concurrent `(A, B)` / `(B, A)` Position-Bias Detection**
   `PairwiseJudge` defaults to `swap_positions=True`, dispatching `(A, B)` and `(B, A)` concurrently via `asyncio.gather`, normalizing reversed winners back to original identities, and returning `PairwiseOutcome.POSITION_BIAS_INCONSISTENT` whenever swapped evaluations disagree (`compute_position_consistency()` tracks exact flip rates).

3. **Deterministic-First Short-Circuiting**
   Pure-Python evaluators (`JsonValidityEvaluator`, `RegexEvaluator`, `LengthEvaluator`, `ForbiddenKeywordsEvaluator`) execute before any LLM request. In `EvalRunner`, failing a deterministic check short-circuits immediately (`short_circuit_on_deterministic_fail=True`) so invalid outputs consume zero LLM tokens.

4. **Two-Stage Claim-Level Faithfulness Decomposition**
   `FaithfulnessEvaluator` decomposes candidate answers into atomic factual claims (`ExtractedClaims`) and verifies each claim concurrently against `reference_context` (`SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`), scoring groundedness as `supported_count / len(claims)`.

5. **Human Alignment & Disagreement Mining**
   `evaluate_judge_calibration` and `evaluate_pairwise_calibration` compute raw agreement, unweighted Cohen's κ, Quadratic Weighted Kappa (QWK), Spearman ρ, systematic leniency/strictness bias (`mean(judge - human)`), Landis & Koch bands, confusion matrices, and top-`k` `worst_disagreements` without runtime warnings on constant inputs.

6. **Per-Call Cost/Latency Telemetry & Hard Budget Circuit-Breakers**
   `TelemetryTracker` logs input/output tokens, USD cost per model, and p50/p95/p99 latency on every LLM call. Crossing `max_budget_usd` raises `BudgetExceededError` immediately, and `EvalRunner` cancels remaining pending sibling tasks to prevent runaway batch spend.

---

## Installation & Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

### Batch Evaluation with `EvalRunner`

```python
import asyncio

from rubric_judge import EvalRunner
from rubric_judge.providers import LiteLLMClient
from rubric_judge.rubrics import JsonValidityEvaluator
from rubric_judge.schemas import CriterionAnchor, EvalSample, Rubric
from rubric_judge.telemetry import TelemetryTracker

rubric = Rubric(
    name="Structured Groundedness",
    description="Evaluate accuracy and clarity against reference context.",
    scale_min=1,
    scale_max=5,
    pass_threshold=4.0,
    anchors=[
        CriterionAnchor(score=1, description="Contradicts reference context or fabricates facts."),
        CriterionAnchor(score=3, description="Partially accurate with unsupported details."),
        CriterionAnchor(score=5, description="Completely faithful, clear, and well-structured."),
    ],
)

samples = [
    EvalSample(
        id="s-1",
        prompt="Return JSON with key 'rate_limit'.",
        response='{"rate_limit": "60 req/min"}',
        reference_context="Free tier workspaces allow 60 req/min.",
        human_score=5,
    )
]

async def main() -> None:
    client = LiteLLMClient(model="gpt-4o-mini")
    telemetry = TelemetryTracker(max_budget_usd=0.50)
    runner = EvalRunner(client=client, telemetry=telemetry, max_concurrency=5)

    report = await runner.run(
        samples,
        rubric,
        deterministic_evaluators=[JsonValidityEvaluator(required_keys=["rate_limit"])],
        evaluate_faithfulness=True,
    )
    print(report.to_markdown())

asyncio.run(main())
```

### Swap-Corrected Pairwise Judging & Calibration

```python
import asyncio

from rubric_judge import evaluate_judge_calibration
from rubric_judge.judges import PairwiseJudge, compute_position_consistency
from rubric_judge.providers import LiteLLMClient
from rubric_judge.rubrics import TONE_RUBRIC
from rubric_judge.telemetry import TelemetryTracker

async def compare_pair() -> None:
    judge = PairwiseJudge(
        client=LiteLLMClient(model="gpt-4o-mini"),
        telemetry=TelemetryTracker(max_budget_usd=0.25),
        swap_positions=True,
    )
    verdict = await judge.evaluate(
        prompt="Explain HTTP 429 handling.",
        response_a="Pause for the Retry-After duration and apply exponential backoff.",
        response_b="Retry immediately in a tight loop.",
        rubric=TONE_RUBRIC,
    )
    print(verdict.outcome, compute_position_consistency([verdict]))

cal = evaluate_judge_calibration(
    human_scores=[5, 4, 2, 1],
    judge_scores=[5, 4, 3, 1],
    sample_ids=["s1", "s2", "s3", "s4"],
)
print(f"QWK={cal.quadratic_weighted_kappa:.3f} ({cal.interpretation}), bias={cal.mean_bias:+.2f}")
```

### CLI Usage

```bash
# Run dataset evaluation with deterministic JSON gate, fallback chain, budget cap, and CI threshold
uv run rubric-judge eval \
  --dataset examples/data/pointwise_samples.jsonl \
  --rubric tone \
  --model gpt-4o-mini \
  --fallback-models gemini/gemini-3.1-flash-lite,gemini/gemini-2.5-flash \
  --max-budget-usd 0.50 \
  --min-pass-rate 0.8 \
  --output-md eval_report.md

# Run pointwise or pairwise human-judge calibration from JSONL
uv run rubric-judge calibrate \
  --input calibration_labels.jsonl \
  --mode pointwise \
  --top-k 5 \
  --min-kappa 0.75
```

---

## Benchmark Results

### Live Benchmark Results (Gemini 3.5 Flash-Lite → 3.1 Flash-Lite Fallback)

Evaluated live against `examples/data/pointwise_samples.jsonl` (12 samples) and `examples/data/pairwise_samples.jsonl` (10 pairs) with automatic fallback via `--fallback-models`:

```bash
uv run python examples/benchmark_judges.py \
  --mode live \
  --models gemini/gemini-3.5-flash-lite \
  --fallback-models gemini/gemini-3.1-flash-lite,gemini/gemini-2.5-flash \
  --max-budget-usd 1.0
```

| Judge Config | QWK | Cohen's κ | Mean Bias | Position-Flip Rate | p95 Latency (ms) | Est. Cost / 1k Evals (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemini/gemini-3.5-flash-lite — Pointwise Unanchored | 0.8615 | 0.3739 | -0.2500 | N/A | 6207.20 | $0.3642 |
| gemini/gemini-3.5-flash-lite — Pointwise Anchored | 0.9455 | 0.6842 | +0.0833 | N/A | 16632.26 | $0.3383 |
| gemini/gemini-3.5-flash-lite — Pairwise Swap-Corrected | N/A | 1.0000 | N/A | 10.0% | 11622.28 | $0.6623 |

**Key Empirical Findings**
- **Anchored Rubrics Nearly Double Exact-Score Agreement**: Adding 1–5 `CriterionAnchor` definitions jumped unweighted Cohen's κ from `0.3739` to `0.6842` (QWK `0.8615` → `0.9455`) and reduced absolute bias from `-0.2500` to `+0.0833`.
- **Swap Verification Catches Live Position Bias**: Running `(A, B)` and `(B, A)` concurrently flagged `10.0%` of pairwise comparisons as `POSITION_BIAS_INCONSISTENT`, achieving `1.0000` Cohen's κ across the remaining consistent verdicts.
- **Zero-Interruption Rate-Limit Failover**: Under the 15 RPM free-tier cap, `--fallback-models` automatically routed rate-limited calls from `gemini-3.5-flash-lite` to `gemini-3.1-flash-lite` while attributing exact per-model USD costs in `TelemetryTracker`.

### Simulated Mock Benchmark

Run the included benchmark script in simulated mock mode (zero API keys required):

```bash
uv run python examples/benchmark_judges.py --mode mock
```

Simulated output from `uv run python examples/benchmark_judges.py --mode mock` on `examples/data/pointwise_samples.jsonl` (12 samples) and `examples/data/pairwise_samples.jsonl` (10 pairs) **[SIMULATED / MOCK DATA]**:

| Judge Config | QWK | Cohen's κ | Mean Bias | Position-Flip Rate | p95 Latency (ms) | Est. Cost / 1k Evals (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pointwise Unanchored (Mock) | 0.7419 | 0.3455 | +0.6667 | N/A | 51.00 | $0.0945 |
| Pointwise Anchored (Mock) | 0.9804 | 0.8947 | +0.0833 | N/A | 61.50 | $0.1290 |
| Pairwise Swap-Corrected (Mock) | N/A | 1.0000 | N/A | 20.0% | 61.00 | $0.3060 |

To benchmark live models with a hard spend cap and fallback chain:

```bash
uv run python examples/benchmark_judges.py --mode live --models gpt-4o-mini,gemini/gemini-2.5-flash --fallback-models gemini/gemini-3.1-flash-lite --max-budget-usd 1.0
```

---

## Project Layout

```text
rubric-judge/
├── .github/workflows/
│   ├── ci.yml                     # Locked uv sync, pytest suite, and mock benchmark
│   └── eval-gate.yml              # Manual/reusable live evaluation quality gate
├── examples/
│   ├── benchmark_judges.py        # Unanchored vs. anchored & pairwise benchmark CLI
│   └── data/
│       ├── pointwise_samples.jsonl
│       └── pairwise_samples.jsonl
├── src/rubric_judge/
│   ├── __init__.py                # Package exports (runner + calibration)
│   ├── calibration.py             # Kappa, QWK, Spearman, bias, disagreement mining
│   ├── cli.py                     # Typer + Rich CLI (`eval` and `calibrate`)
│   ├── providers.py               # StructuredLLMClient protocol & LiteLLMClient
│   ├── runner.py                  # Concurrent EvalRunner, reports, budget cancellation
│   ├── schemas.py                 # Strict Pydantic v2 rubrics, samples, verdicts
│   ├── telemetry.py               # Per-call token/USD pricing & BudgetExceededError
│   ├── judges/
│   │   ├── __init__.py
│   │   ├── pairwise.py            # PairwiseJudge (swap_positions=True) & consistency
│   │   └── pointwise.py           # PointwiseJudge with scale bounds validation
│   └── rubrics/
│       ├── __init__.py
│       ├── deterministic.py       # JSON, regex, length, and keyword gates
│       └── presets.py             # Toxicity/tone/format presets & FaithfulnessEvaluator
└── tests/
    ├── test_calibration.py
    ├── test_cli.py
    ├── test_deterministic.py
    ├── test_examples.py
    ├── test_pairwise.py
    ├── test_pointwise.py
    ├── test_presets.py
    ├── test_providers.py
    ├── test_runner.py
    ├── test_schemas.py
    └── test_telemetry.py
```
