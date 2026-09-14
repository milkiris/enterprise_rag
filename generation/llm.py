from openai import AsyncOpenAI

from core.config import settings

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


    async def chat_with_tools(self, messages: list[dict], tools: list[dict]):
        formatted_tools = [{"type": "function", "function": tool} for tool in tools]
        
        response = await self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        tools=formatted_tools,
                        tool_choice="auto"
                    )

        return response.choices[0].message
    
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