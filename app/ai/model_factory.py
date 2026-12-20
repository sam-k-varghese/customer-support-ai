
from langchain.chat_models import init_chat_model

from app.core.config import settings


def get_chat_model():
    return init_chat_model(
        model=f"google_genai:{settings.llm_model}",
        api_key=settings.google_api_key,
        temperature=settings.llm_temperature,
        timeout=30,
        max_retries=2,
    )
