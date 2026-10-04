from openai import AsyncOpenAI
import asyncio
import json
from openai import APITimeoutError, RateLimitError, APIStatusError, BadRequestError
from agent.exceptions import ProviderTimeoutError, ProviderUnavailableError

from core.config import settings, LLM_MAX_ATTEMPTS, LLM_RETRY_BASE_DELAY

SYSTEM_PROMPT = """
You are a helpful assistant.
Answer the user's question based only on the provided context.
If the answer cannot be found in the context, say that you do not know.
"""


class LLMService:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=settings.DEEPSEEK_API_KEY,
            base_url="https://api.deepseek.com"
        )
        self.model = "deepseek-v4-flash"
    
    async def generate_json(self, messages: list[dict]) -> dict:
        response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                )
        content = response.choices[0].message.content
        
        # print("RAW LLM CONTENT:")
        # print(repr(content))
        
        return json.loads(content)
        


    async def chat_with_tools(self, messages: list[dict], tools: list[dict]):
        for attempt in range(LLM_MAX_ATTEMPTS):
            try:
                formatted_tools = [{"type": "function", "function": tool} for tool in tools]
                
                response = await self.client.chat.completions.create(
                                model=self.model,
                                messages=messages,
                                tools=formatted_tools,
                                tool_choice="auto"
                            )
                return response.choices[0].message
            
            except BadRequestError:
                # 400: request 本身有问题
                # retry 没意义
                raise
            
            except APITimeoutError as exc:
                if attempt == LLM_MAX_ATTEMPTS - 1:
                    # 最后一次attempt
                    raise ProviderTimeoutError(
                        "LLM provider timed out after retries."
                    ) from exc

                await self._backoff(attempt)
            
            except RateLimitError as exc:
                if attempt == LLM_MAX_ATTEMPTS - 1:
                    raise ProviderUnavailableError(
                        "LLM rate limit exceeded after retries."
                    ) from exc

                await self._backoff(attempt)
            
            except APIStatusError as exc:
                
                if 500 <= exc.status_code < 600:
                    
                    if attempt == LLM_MAX_ATTEMPTS - 1:
                        raise ProviderUnavailableError(
                            f"LLM provider returned {exc.status_code} "
                            "after retries."
                        ) from exc

                    await self._backoff(attempt)

                else:
                    raise


    async def _backoff(self, attempt: int):
        delay = LLM_RETRY_BASE_DELAY * (2 ** attempt)  # Exponential Backoff（指数退避）
        await asyncio.sleep(delay)
    
    def build_messages(self, query: str, context: str):

        user_prompt = f"""
                        Context: {context}
                        Question: {query}
                        """

        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]

    async def generate(self, query: str, context: str) -> str:
        
        messages = self.build_messages(query, context)
        response = await self.client.chat.completions.create(model=self.model, 
                                                             messages=messages, 
                                                             extra_body={"thinking": {"type": "disabled"}})

        return response.choices[0].message.content