"""Pointwise rubric-based LLM judge implementation."""

from rubric_judge.providers import StructuredLLMClient
from rubric_judge.schemas import EvalSample, PointwiseVerdict, Rubric
from rubric_judge.telemetry import TelemetryTracker


def _build_pointwise_system_prompt(rubric: Rubric) -> str:
    """Construct the system prompt instructing strict rubric-anchored evaluation."""
    return (
        "You are an impartial, deterministic evaluation judge.\n"
        "Evaluate the candidate response strictly against the rubric below.\n"
        "First write clear step-by-step reasoning citing how the response satisfies or fails "
        "specific rubric anchors, then assign an integer score within the rubric scale and "
        "state your confidence level.\n"
        "Do not reward verbosity or stylistic fluff unless explicitly required by the rubric.\n\n"
        f"{rubric.render_prompt()}"
    )


def _build_pointwise_user_prompt(sample: EvalSample) -> str:
    """Construct the user prompt containing the task prompt, optional context, and response."""
    sections = [f"## Prompt\n{sample.prompt}"]
    if sample.reference_context is not None:
        sections.append(f"## Reference Context\n{sample.reference_context}")
    sections.append(f"## Response to Evaluate\n{sample.response}")
    return "\n\n".join(sections)


class PointwiseJudge:
    """Evaluates a single ``EvalSample`` against a ``Rubric`` on an integer anchor scale."""

    def __init__(
        self,
        client: StructuredLLMClient,
        telemetry: TelemetryTracker | None = None,
    ) -> None:
        self.client = client
        self.telemetry = telemetry

    async def evaluate(self, sample: EvalSample, rubric: Rubric) -> PointwiseVerdict:
        """Score a sample against a rubric, recording telemetry and enforcing scale bounds."""
        system_prompt = _build_pointwise_system_prompt(rubric)
        user_prompt = _build_pointwise_user_prompt(sample)

        verdict, usage = await self.client.generate_structured(
            system_prompt, user_prompt, PointwiseVerdict
        )

        if self.telemetry is not None:
            self.telemetry.record(usage)

        if not (rubric.scale_min <= verdict.score <= rubric.scale_max):
            raise ValueError(
                f"Pointwise verdict score {verdict.score} for sample '{sample.id}' is outside "
                f"rubric bounds [{rubric.scale_min}, {rubric.scale_max}]."
            )

        return verdict
