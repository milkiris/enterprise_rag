import json
import time

from agent.state import AgentState,AgentStep, AgentResult

from tools.registry import ToolRegistry
from generation.llm import LLMService
from tools.base import ToolError

class AgentRuntime:
    def __init__(self, llm_service: LLMService, tool_registry: ToolRegistry, max_iteration: int = 5):
        self.llm_service = llm_service
        self.tool_registry = tool_registry
        self.max_iteration = max_iteration

    async def run(self, user_message: str) -> AgentResult:

        state = AgentState(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an enterprise knowledge assistant. "
                        "Use tools when necessary. "
                        "Do not invent document information. "
                        "When sufficient information is available, "
                        "provide a final answer."
                    ),
                },
                {
                    "role": "user",
                    "content": user_message,
                },
            ]
        )

        tools = [tool.schema() for tool in self.tool_registry.list_tools()]

        # Agent Loop
        for _ in range(1, self.max_iteration + 1):
            response_message = await self.llm_service.chat_with_tools(
                messages=state.messages,
                tools=tools,
            )


            # 1. No tool call → final answer
            tool_calls = getattr(
                response_message,
                "tool_calls",
                None,
            )

            if not tool_calls:
                answer = response_message.content or ""

                return AgentResult(
                    answer=answer,
                    steps=state.steps,
                    total_tool_calls=state.tool_calls,
                )

            # 2. Important:
            # append assistant tool-call message
            # 记录tool_call
            state.messages.append(
                response_message.model_dump(
                    exclude_none=True
                )
            )

      
            # 3. Execute every requested tool call
            for tool_call in tool_calls:

                tool_name = tool_call.function.name

                try:
                    arguments = json.loads(tool_call.function.arguments)

                except json.JSONDecodeError as e:

                    step = AgentStep(
                        step_id=len(state.steps) + 1,
                        tool_name=tool_name,
                        arguments={},
                        error=f"invalid_json: {e}",
                    )

                    state.steps.append(step)

                    state.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps({
                            "error": "invalid_tool_arguments"
                        }),
                    })

                    continue

                tool = self.tool_registry.get(tool_name)

                # 4. Unknown tool
                if tool is None:

                    step = AgentStep(
                        step_id=len(state.steps) + 1,
                        tool_name=tool_name,
                        arguments=arguments,
                        error="unknown_tool",
                    )

                    state.steps.append(step)

                    state.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps({
                            "error": f"Unknown tool: {tool_name}"
                        }),
                    })

                    continue

                #
                # 5. Execute through BaseTool boundary
                #
                start = time.perf_counter()

                try:
                    result = await tool.invoke(arguments)

                except Exception as e:
                    # 这里处理 invoke 本身意外 crash
                    latency_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    step = AgentStep(
                        step_id=len(state.steps) + 1,
                        tool_name=tool_name,
                        arguments=arguments,
                        latency_ms=latency_ms,
                        error="runtime_error",
                    )

                    state.steps.append(step)
                    state.tool_calls += 1

                    state.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps({
                            "error_type": "runtime_error",
                            "message": str(e),
                        }),
                    })

                    continue

                latency_ms = (
                    time.perf_counter() - start
                ) * 1000

                observation = result.model_dump()

                if isinstance(result, ToolError):

                    step = AgentStep(
                        step_id=len(state.steps) + 1,
                        tool_name=tool_name,
                        arguments=arguments,
                        observation=observation,
                        latency_ms=latency_ms,
                        error=result.error_type,
                    )

                else:

                    step = AgentStep(
                        step_id=len(state.steps) + 1,
                        tool_name=tool_name,
                        arguments=arguments,
                        observation=observation,
                        latency_ms=latency_ms,
                    )

                state.steps.append(step)
                state.tool_calls += 1

                state.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        observation,
                        ensure_ascii=False,
                    ),
                })   
                    
                
        # 6. Safety stop
        return AgentResult(
            answer=(
                "I could not complete the request "
                "within the maximum number of agent steps."
            ),
            steps=state.steps,
            total_tool_calls=state.tool_calls,
        )