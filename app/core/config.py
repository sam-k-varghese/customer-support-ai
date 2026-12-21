
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Customer Support Intelligence Platform"
    app_env: str = "development"
    debug: bool = False

    database_url: str

    google_api_key: str
    llm_model: str = "gemini-3.6-flash"
    llm_temperature: float = 0.0
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "support_knowledge"
    knowledge_base_dir: Path = Path("knowledge_base")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
