from typing import Any
from pydantic import BaseModel, Field


class AgentStep(BaseModel):
    step_id: int
    
    tool_name: str
    
    arguments: dict[str, Any]
    
    observation: Any | None = None
    
    latency_ms: float | None = None
    
    error: str | None = None


class AgentState(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)

    steps: list[AgentStep] = Field(default_factory=list)

    tool_calls: int = 0


class AgentResult(BaseModel):
    answer: str

    steps: list[AgentStep]

    total_tool_calls: int