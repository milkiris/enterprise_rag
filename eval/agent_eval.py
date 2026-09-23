# eval/agent_eval.py

import asyncio
import time

from core.dependencies import agent_runtime

from eval.agent_dataset import (
    AGENT_EVAL_CASES,
    MULTI_TURN_EVAL_CASES,
)

from eval.agent_metrics import tool_selection_correct
from eval.trajectory_eval import evaluate_trajectory

import uuid

run_id = uuid.uuid4().hex[:8]


# =========================================================
# Single-turn evaluation
# =========================================================

async def evaluate_single_turn_case(case):
    """
    Run one independent single-turn evaluation case.
    """

    conversation_id = f"eval-{run_id}-{case.case_id}"

    start = time.perf_counter()

    result = await agent_runtime.run(
        conversation_id=conversation_id,
        user_message=case.query,
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    actual_tools = [
        step.tool_name
        for step in result.steps
    ]

    tool_correct = tool_selection_correct(
        expected_tools=case.expected_tools,
        actual_tools=actual_tools,
    )

    trajectory = evaluate_trajectory(
        expected_tools=case.expected_tools,
        steps=result.steps,
    )

    return {
        "case_id": case.case_id,
        "category": case.category,
        "query": case.query,

        "expected_tools": case.expected_tools,
        "actual_tools": actual_tools,

        "tool_selection_correct": tool_correct,
        "trajectory": trajectory,

        "answer": result.answer,
        "agent_result": result,

        "latency_ms": latency_ms,
        "error": result.error,
    }


async def evaluate_single_turn_cases():
    """
    Run all independent single-turn cases.
    """

    results = []

    for case in AGENT_EVAL_CASES[:1]:
        result = await evaluate_single_turn_case(case)
        results.append(result)

    return results


# =========================================================
# Multi-turn evaluation
# =========================================================

async def evaluate_multi_turn_case(case):
    """
    Run one multi-turn conversation.

    All turns intentionally share the same conversation_id
    so ConversationStore + ContextBuilder are evaluated.
    """

    conversation_id = f"eval-{case.case_id}"

    turn_results = []

    for turn_index, turn in enumerate(case.turns, start=1):

        start = time.perf_counter()

        result = await agent_runtime.run(
            conversation_id=conversation_id,
            user_message=turn.query,
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        actual_tools = [
            step.tool_name
            for step in result.steps
        ]

        tool_correct = tool_selection_correct(
            expected_tools=turn.expected_tools,
            actual_tools=actual_tools,
        )

        trajectory = evaluate_trajectory(
            expected_tools=turn.expected_tools,
            steps=result.steps,
        )

        turn_results.append({
            "turn": turn_index,
            "query": turn.query,

            "expected_tools": turn.expected_tools,
            "actual_tools": actual_tools,

            "tool_selection_correct": tool_correct,
            "trajectory": trajectory,

            "answer": result.answer,
            "agent_result": result,

            "latency_ms": latency_ms,
            "error": result.error,
        })

    return {
        "case_id": case.case_id,
        "category": case.category,
        "conversation_id": conversation_id,
        "turns": turn_results,
    }


async def evaluate_multi_turn_cases():
    """
    Run all multi-turn evaluation cases.
    """

    results = []

    for case in MULTI_TURN_EVAL_CASES:
        result = await evaluate_multi_turn_case(case)
        results.append(result)

    return results


# =========================================================
# Full evaluation
# =========================================================

async def evaluate_all():
    """
    Run the complete Day 13 evaluation dataset.
    """

    single_turn_results = await evaluate_single_turn_cases()

    multi_turn_results = await evaluate_multi_turn_cases()

    return {
        "single_turn": single_turn_results,
        "multi_turn": multi_turn_results,
    }


# =========================================================
# Entry point
# =========================================================

# async def main():

#     results = await evaluate_all()

#     # Day 13 next steps:
#     #
#     # 1. aggregate deterministic metrics
#     # 2. aggregate trajectory metrics
#     # 3. calculate latency p50 / p95
#     # 4. run LLM-as-a-Judge
#     # 5. print / save evaluation report

#     print(
#         f"Single-turn cases: "
#         f"{len(results['single_turn'])}"
#     )

#     print(
#         f"Multi-turn cases: "
#         f"{len(results['multi_turn'])}"
#     )

async def main():

    results = await evaluate_all()

    print("\n")
    print("=" * 70)
    print("Agent Evaluation")
    print("=" * 70)

    print(
        f"Single-turn cases: "
        f"{len(results['single_turn'])}"
    )

    print(
        f"Multi-turn cases: "
        f"{len(results['multi_turn'])}"
    )

    # =====================================================
    # Single-turn
    # =====================================================

    print("\n")
    print("=" * 70)
    print("Single-turn Results")
    print("=" * 70)

    for item in results["single_turn"]:

        print(f"\nCase: {item['case_id']}")
        print(f"Category: {item['category']}")

        print(
            f"Expected tools: "
            f"{item['expected_tools']}"
        )

        print(
            f"Actual tools: "
            f"{item['actual_tools']}"
        )

        print(
            f"Tool selection correct: "
            f"{item['tool_selection_correct']}"
        )

        print(
            f"Trajectory exact match: "
            f"{item['trajectory'].exact_match}"
        )

        print(
            f"Duplicate calls: "
            f"{item['trajectory'].duplicate_calls}"
        )

        print(
            f"Latency: "
            f"{item['latency_ms']:.2f} ms"
        )

        print(
            f"Error: "
            f"{item['error']}"
        )

        print(
            f"Answer: "
            f"{item['answer']}"
        )

    # =====================================================
    # Multi-turn
    # =====================================================

    print("\n")
    print("=" * 70)
    print("Multi-turn Results")
    print("=" * 70)

    for case_result in results["multi_turn"]:

        print(
            f"\nCase: "
            f"{case_result['case_id']}"
        )

        for turn in case_result["turns"]:

            print(
                f"\n  Turn {turn['turn']}: "
                f"{turn['query']}"
            )

            print(
                f"  Expected tools: "
                f"{turn['expected_tools']}"
            )

            print(
                f"  Actual tools: "
                f"{turn['actual_tools']}"
            )

            print(
                f"  Tool selection correct: "
                f"{turn['tool_selection_correct']}"
            )

            print(
                f"  Latency: "
                f"{turn['latency_ms']:.2f} ms"
            )

            print(
                f"  Error: "
                f"{turn['error']}"
            )

            print(
                f"  Answer: "
                f"{turn['answer']}"
            )


if __name__ == "__main__":
    asyncio.run(main())
