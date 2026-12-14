"""Provider-agnostic chat model factory (Gemini / OpenAI / Anthropic)."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from talent_market_scout.config import Settings

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
}


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate the configured LangChain chat model."""
    provider = settings.resolve_provider()
    model_name = settings.llm_model or DEFAULT_MODELS.get(provider, "")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.google_api_key,
            temperature=0.1,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=settings.openai_api_key,
            temperature=0.1,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_name,
            api_key=settings.anthropic_api_key,
            temperature=0.1,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}. Use gemini, openai, or anthropic.")
