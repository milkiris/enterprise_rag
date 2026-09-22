# eval/agent_metrics.py
from dataclasses import dataclass
from agent.state import AgentStep
import json
import numpy as np


@dataclass
class EvalRunResult:
    case_id: str
    category: str

    tool_selection_correct: bool
    argument_valid: bool
    task_success: bool

    agent_steps: int
    tool_calls: int
    duplicate_tool_calls: int

    max_step_failure: bool
    latency_ms: float

def tool_selection_correct(
    expected_tools: list[str],
    actual_tools: list[str],
) -> bool:
    """
    Check whether the agent selected the expected tool types.

    Order and duplicate calls are intentionally ignored here.
    They are evaluated separately by trajectory metrics.
    """
    return set(expected_tools) == set(actual_tools)


ARGUMENT_ERRORS = {
    "invalid_json",
    "validation_error",
}


def is_argument_invalid(
    step: AgentStep,
) -> bool:
    return step.error in ARGUMENT_ERRORS

    

def count_argument_validity(
    steps: list[AgentStep],
) -> tuple[int, int]:

    valid_calls = 0
    total_calls = 0

    for step in steps:

        if step.error == "unknown_tool":
            continue

        total_calls += 1

        if not is_argument_invalid(step):
            valid_calls += 1

    return valid_calls, total_calls


def argument_validity(
    valid_calls: int,
    total_calls: int,
) -> float:

    if total_calls == 0:
        return 1.0

    return valid_calls / total_calls


def average_agent_steps(results) -> float:

    if not results:
        return 0.0

    return sum(
        result.agent_steps
        for result in results
    ) / len(results)

def average_tool_calls(results) -> float:

    if not results:
        return 0.0

    return sum(
        result.tool_calls
        for result in results
    ) / len(results)




def max_step_failure_rate(results) -> float:

    if not results:
        return 0.0

    failures = sum(
        1
        for result in results
        if result.max_step_failure
    )

    return failures / len(results)

def reference_answer_match(
    expected_answer: str | None,
    actual_answer: str,
) -> bool | None:

    if expected_answer is None:
        return None

    return (
        expected_answer.lower()
        in actual_answer.lower()
    )


def latency_percentiles(
    latencies: list[float],
) -> tuple[float, float]:

    if not latencies:
        return 0.0, 0.0

    p50 = float(
        np.percentile(latencies, 50)
    )

    p95 = float(
        np.percentile(latencies, 95)
    )

    return p50, p95