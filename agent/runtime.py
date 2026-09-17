import json
import time

from agent.state import AgentState,AgentStep, AgentResult
from tools.registry import ToolRegistry
from generation.llm import LLMService
from tools.base import ToolError

from agent.context_builder import ContextBuilder
from memory.conversation_store import ConversationStore

class AgentRuntime:
    def __init__(self, llm_service: LLMService, tool_registry: ToolRegistry,conversation_store:ConversationStore, context_builder:ContextBuilder, max_iteration: int = 5):
        self.llm_service = llm_service
        self.tool_registry = tool_registry
        self.conversation_store = conversation_store
        self.context_builder = context_builder
        self.max_iteration = max_iteration

    async def run(self, conversation_id: str, user_message: str) -> AgentResult:

        system_prompt = (
                    "You are an enterprise knowledge assistant. "
                    "Use tools when necessary. "
                    "Do not invent document information. "
                    "When sufficient information is available, "
                    "provide a final answer."
                )
        
        history = await self.conversation_store.get_messages(
            conversation_id
        )
        
        messages = self.context_builder.build(
            system_prompt=system_prompt,
            history=history,
            current_user_message=user_message,
        )
        
        
        state = AgentState(
            messages=messages,
            steps=[],
            tool_calls=0,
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

                await self.conversation_store.append_message(
                    conversation_id,
                    {
                        "role": "user",
                        "content": user_message,
                    },

                )

                await self.conversation_store.append_message(
                    conversation_id,
                    {
                        "role": "assistant",
                        "content": answer,
                    },

                )
    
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
                    
                    error_observation = {
                        "error_type": "runtime_error",
                        "message": str(e),
                    }

                    state.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": self.context_builder.truncate_tool_result(error_observation),
                    })

                    continue

                latency_ms = (
                    time.perf_counter() - start
                ) * 1000

                # 正常的tool和observation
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
                
                truncated_observation = (
                    self.context_builder.truncate_tool_result(
                        observation
                    )
                )

                state.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": truncated_observation,
                }) 
                    
                
        # 6. Safety stop
        fallback_answer = (
            "I could not complete the request "
            "within the maximum number of agent steps."
        )

        await self.conversation_store.append_message(
            conversation_id,
            {
                "role": "user",
                "content": user_message,
            },
        )

        await self.conversation_store.append_message(
            conversation_id,
            {
                "role": "assistant",
                "content": fallback_answer,
            },
        )

        return AgentResult(
            answer=fallback_answer,
            steps=state.steps,
            total_tool_calls=state.tool_calls,
        )