# core/config.py

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DEEPSEEK_API_KEY: str
    milvus_uri: str = "http://localhost:19530"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )
    
    MAX_HISTORY_MESSAGES: int = 10

    MAX_TOOL_RESULT_LENGTH: int = 4000

    MAX_CONTEXT_TOKENS: int = 8000

    CONVERSATION_TTL_SECONDS: int = 3600

    MAX_STORED_MESSAGES: int= 100


settings = Settings()