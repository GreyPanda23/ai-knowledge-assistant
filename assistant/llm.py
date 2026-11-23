"""Thin wrapper around the local Ollama model.

All LLM calls go through here, so switching models only means editing
config.LLM_MODEL. Errors are turned into OllamaUnavailable with a message
that tells the user exactly how to fix the problem.
"""

from collections.abc import Iterator
from functools import lru_cache

import ollama

import config


class OllamaUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_client() -> ollama.Client:
    return ollama.Client(host=config.OLLAMA_HOST)


def check_ready() -> None:
    """Raise OllamaUnavailable if Ollama isn't running or the model isn't downloaded."""
    try:
        installed = {m.model for m in get_client().list().models}
    except ConnectionError:
        raise OllamaUnavailable(
            "Ollama is not running. Start it with:  brew services start ollama"
        ) from None
    if config.LLM_MODEL not in installed:
        raise OllamaUnavailable(
            f"Model '{config.LLM_MODEL}' is not downloaded. Run:  ollama pull {config.LLM_MODEL}"
        )


def chat(system: str, user: str) -> str:
    """Send one system + user message and return the full reply."""
    response = _call(system, user, stream=False)
    return response.message.content.strip()


def chat_stream(system: str, user: str) -> Iterator[str]:
    """Like chat(), but yields the reply piece by piece as it's generated (for the UI)."""
    for part in _call(system, user, stream=True):
        yield part.message.content


def _call(system: str, user: str, stream: bool):
    try:
        return get_client().chat(
            model=config.LLM_MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            stream=stream,
            options={
                "temperature": config.LLM_TEMPERATURE,
                # Ollama's default context is small; without this, long prompts get silently cut off.
                "num_ctx": config.LLM_CONTEXT_TOKENS,
            },
        )
    except ConnectionError:
        raise OllamaUnavailable("Ollama is not running. Start it with:  brew services start ollama") from None
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise OllamaUnavailable(
                f"Model '{config.LLM_MODEL}' is not downloaded. Run:  ollama pull {config.LLM_MODEL}"
            ) from None
        raise
