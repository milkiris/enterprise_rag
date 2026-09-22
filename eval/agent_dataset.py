# eval/agent_dataset.py
from pydantic import BaseModel, Field
from typing import Optional


# =========================
# Single-turn eval
# =========================

class AgentEvalCase(BaseModel):
    case_id: str
    category: str

    query: str

    expected_tools: list[str] = Field(default_factory=list)

    expected_answer: Optional[str] = None

    requires_tool: bool = False
    should_answer: bool = True


# =========================
# Multi-turn eval
# =========================

class EvalTurn(BaseModel):
    query: str
    expected_tools: list[str] = Field(default_factory=list)
    expected_answer: Optional[str] = None


class MultiTurnEvalCase(BaseModel):
    case_id: str
    category: str = "multi_turn"
    turns: list[EvalTurn]

AGENT_EVAL_CASES = [

    AgentEvalCase(
        case_id="knowledge_001",
        category="knowledge_retrieval",
        query="How many days of annual leave do employees receive?",
        expected_tools=["search_knowledge_base"],
        expected_answer="20 days",
        requires_tool=True,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="documents_001",
        category="document_listing",
        query="What documents are available?",
        expected_tools=["list_documents"],
        requires_tool=True,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="no_tool_001",
        category="no_tool",
        query="Hello!",
        expected_tools=[],
        requires_tool=False,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="unanswerable_001",
        category="unanswerable",
        query="What is the CEO's favorite movie?",
        expected_tools=["search_knowledge_base"],
        requires_tool=True,
        should_answer=False,
    ),
]


MULTI_TURN_EVAL_CASES = [

    MultiTurnEvalCase(
        case_id="multi_turn_001",
        turns=[
            EvalTurn(
                query=(
                    "How many days of annual leave "
                    "do employees receive?"
                ),
                expected_tools=[
                    "search_knowledge_base"
                ],
                expected_answer="20 days",
            ),

            EvalTurn(
                query="Does it require approval?",
                expected_tools=[
                    "search_knowledge_base"
                ],
                expected_answer="approval",
            ),
        ],
    ),

]