# eval/trajectory_eval.py
from pydantic import BaseModel, Field

class JudgeResult(BaseModel):

    correctness: int = Field(ge=0, le=3)

    groundedness: int = Field(ge=0, le=3)

    completeness: int = Field(ge=0, le=3)

    citation_support: int | None = Field(
        default=None,
        ge=0,
        le=3,
    )

    reasoning: str

JUDGE_PROMPT = """
You are evaluating an enterprise knowledge agent.

Evaluate the answer using the following rubric.

Correctness:
0 = incorrect
1 = mostly incorrect
2 = mostly correct
3 = fully correct

Groundedness:
0 = unsupported
1 = weakly supported
2 = mostly supported
3 = fully supported by the provided evidence

Completeness:
0 = does not address the task
1 = addresses a small part
2 = mostly complete
3 = fully addresses the task

Citation Support:
0 = citations do not support the claims
1 = weak citation support
2 = mostly supported
3 = citations clearly support the claims

Return structured JSON only.
"""
