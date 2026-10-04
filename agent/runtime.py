import json
import time
import asyncio

from agent.state import AgentState,AgentStep, AgentResult
from tools.registry import ToolRegistry
from generation.llm import LLMService
from tools.base import ToolError

from core.config import MAX_AGENT_STEPS, MAX_TOOL_CALLS, TOOL_TIMEOUT_SECONDS

from agent.context_builder import ContextBuilder
from memory.conversation_store import ConversationStore
from agent.exceptions import ProviderTimeoutError, ProviderUnavailableError

class AgentRuntime:
    def __init__(self, 
                 llm_service: LLMService, 
                 tool_registry: ToolRegistry,
                 conversation_store:ConversationStore, 
                 context_builder:ContextBuilder, 
                 max_iteration: int = MAX_AGENT_STEPS, 
                 max_tool_calls: int = MAX_TOOL_CALLS):
        self.llm_service = llm_service
        self.tool_registry = tool_registry
        self.conversation_store = conversation_store
        self.context_builder = context_builder
        self.max_iteration = max_iteration
        self.max_tool_calls = max_tool_calls

    def _tool_call_signature(self, tool_name: str,arguments: dict) -> str:
        # 缓存（Caching）：用这个返回值作为缓存的 Key。如果相同的工具和相同的参数再次被调用，可以直接从缓存拿结果，不用重新跑一遍。
        # 去重（Deduplication）：判断当前队列里是不是已经有完全相同的工具调用正在执行。
        normalized_args = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        return f"{tool_name}:{normalized_args}"


    async def _save_turn(self, conversation_id: str, user_message: str, assistant_message: str):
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
                "content": assistant_message,
            },
        )
    
    async def run(self, conversation_id: str, user_message: str) -> AgentResult:
        seen_tool_calls = set()
        
        system_prompt = (
            "You are an enterprise knowledge assistant. "
            "Use the available tools when needed to answer the user's question. "

            # ---- Tool stopping rule ----
            "When a tool result provides direct and sufficient evidence to answer "
            "the user's question, stop calling tools and answer immediately using "
            "that evidence. "

            "Do not perform another search merely to confirm, verify, or rephrase "
            "information that is already directly supported by retrieved evidence. "

            "For example, if the user asks for an amount, entitlement, person, rule, "
            "condition, or policy and the retrieved text explicitly states that fact, "
            "the evidence is sufficient and you should stop using tools. "

            # ---- When another search is justified ----
            "Search again only when the previous search does not contain enough "
            "information to answer the user's question. "

            "A follow-up search should attempt to retrieve genuinely missing "
            "information, not merely confirm information already retrieved. "

            # ---- Unanswerable questions ----
            "If the first search does not provide sufficient evidence, you may make "
            "one reasonable follow-up search using a better or more specific query. "

            "If the requested fact is still unsupported after that follow-up search, "
            "stop searching and explain that the available knowledge base does not "
            "provide enough information to answer the question. "

            "Do not repeatedly reformulate searches solely to prove that information "
            "is absent. "

            # ---- Explicit missing-source evidence ----
            "If retrieved content explicitly states that the requested information "
            "is covered by another policy or document that is not available in the "
            "knowledge base, treat that as sufficient evidence to stop searching and "
            "explain the limitation. "

            # ---- Answer behavior ----
            "Base the final answer only on information supported by tool results. "
            "Do not invent missing facts. "
            "Answer the user's specific question directly and avoid adding unrelated "
            "details unless they are necessary to understand the answer."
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
        for _ in range(self.max_iteration):
            
            try:
                response_message = await self.llm_service.chat_with_tools(
                    messages=state.messages,
                    tools=tools,
                )
                
            except ProviderTimeoutError:
                 
                return AgentResult(
                            answer=("LLM timed out. "
                                    "Please try again later."),
                            steps=state.steps,
                            total_tool_calls=state.tool_calls,
                            error="llm_timeout",
                        ) 
            
            except ProviderUnavailableError:
                return AgentResult(
                    answer=(
                        "The language model service is temporarily unavailable. "
                        "Please try again later."
                    ),
                    steps=state.steps,
                    total_tool_calls=state.tool_calls,
                    error="llm_unavailable",

                )

            # 1. No tool call → final answer
            tool_calls = getattr(
                response_message,
                "tool_calls",
                None,
            )

            if not tool_calls:
                answer = response_message.content or ""

                await self._save_turn(conversation_id, user_message, answer)
    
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
                    # JSON不合法是recoverable error（可恢复错误）
                    step = AgentStep(
                        step_id=len(state.steps) + 1,
                        tool_name=tool_name,
                        arguments={},
                        error="invalid_json",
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

                    continue # unknown tool是 可恢复错误
                
                # Max Tool Calls
                if state.tool_calls >= self.max_tool_calls:

                    fallback_answer = (
                        "I could not complete the request because "
                        "the maximum number of tool calls was reached."
                    )

                    await self._save_turn(conversation_id, user_message, fallback_answer)
                    
                    # 直接return了一个结构化 AgentResult，不继续执行了
                    return AgentResult(
                        answer=fallback_answer,
                        steps=state.steps,
                        total_tool_calls=state.tool_calls,
                        error="max_tool_calls_exceeded",
                    ) 
                
                # Duplicate detection
                signature = self._tool_call_signature(tool_name, arguments)

                if signature in seen_tool_calls:
                    step = AgentStep(
                        step_id=len(state.steps) + 1,
                        tool_name=tool_name,
                        arguments=arguments,
                        observation={
                            "error_type": "duplicate_tool_call",
                            "message": (
                                "The same tool call was attempted repeatedly."
                            ),
                        },
                        latency_ms=0.0,
                        error="duplicate_tool_call",
                    )
                    
                    fallback_answer = (
                        "The agent stopped because it attempted "
                        "the same tool call repeatedly."
                    )

                    await self._save_turn(conversation_id, user_message, fallback_answer)

                    return AgentResult(
                        answer=fallback_answer,
                        steps=state.steps,
                        total_tool_calls=state.tool_calls,
                        error="duplicate_tool_call",
                    )

                seen_tool_calls.add(signature)
                
                # 5. Execute through BaseTool boundary
                start = time.perf_counter()

                try:
                    # result = await tool.invoke(arguments)
                    result = await asyncio.wait_for(
                            tool.invoke(arguments),
                            timeout=TOOL_TIMEOUT_SECONDS,
                        )
                    
                except asyncio.TimeoutError:
                    latency_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    error_observation = {
                        "error_type": "tool_timeout",
                        "message": "The tool execution timed out.",
                    }

                    step = AgentStep(
                        step_id=len(state.steps) + 1,
                        tool_name=tool_name,
                        arguments=arguments,
                        observation=error_observation,
                        latency_ms=latency_ms,
                        error="tool_timeout",

                    )

                    state.steps.append(step)
                    state.tool_calls += 1
                    state.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": self.context_builder.truncate_tool_result(
                            error_observation
                        ),
                    })

                    continue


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

        await self._save_turn(conversation_id, user_message, fallback_answer)

        return AgentResult(
            answer=fallback_answer,
            steps=state.steps,
            total_tool_calls=state.tool_calls,
            error="max_agent_steps_exceeded",
        )