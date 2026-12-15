"""The chat model behind the agent."""

from langchain_core.language_models import BaseChatModel

from investigator.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Gemini through the Google Gen AI SDK.

    Uses the Gemini API with GEMINI_API_KEY (or GOOGLE_API_KEY), or Vertex AI when
    GOOGLE_GENAI_USE_VERTEXAI=true (with GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION set).
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=0,
        max_retries=settings.llm_max_retries,
        thinking_level=settings.llm_thinking_level,
    )


def cost_usd(settings: Settings, input_tokens: int, output_tokens: int) -> float | None:
    if not (settings.llm_input_price_per_m or settings.llm_output_price_per_m):
        return None
    return round(
        (
            input_tokens * settings.llm_input_price_per_m
            + output_tokens * settings.llm_output_price_per_m
        )
        / 1_000_000,
        6,
    )
