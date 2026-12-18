from langchain_ollama import ChatOllama

from dental_agent.config.settings import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    TEMPERATURE,
)


def get_llm() -> ChatOllama:
    """Return a chat model served by a local Ollama instance."""
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL,
        temperature=TEMPERATURE,
        # Ollama's default context window is small. The system prompt, tool
        # schemas and conversation history can exceed it, and Ollama then
        # silently drops the oldest tokens.
        num_ctx=OLLAMA_NUM_CTX,
    )
