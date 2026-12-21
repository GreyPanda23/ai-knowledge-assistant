"""All LLM calls go through here, for every backend:

- "ollama":            a local model on this Mac (free, offline, private, but small and slow on 8 GB)
- "openrouter", "groq": free cloud models. Both speak the same OpenAI-style API, so one piece of code
                        serves them; their addresses and key names are in config.PROVIDERS.

The rest of the app only calls chat() / chat_stream(), so it doesn't care which
backend is active. Errors become LLMUnavailable with a message that says how to fix them.
"""

import os
import time
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

import httpx
import ollama
import openai
from dotenv import load_dotenv

import config

load_dotenv(config.ENV_FILE)   # puts the API keys from .env into os.environ


class LLMUnavailable(RuntimeError):
    pass


class ModelBusy(LLMUnavailable):
    """This one model can't answer now, but another might."""


class LimitReached(LLMUnavailable):
    """The account's own limit at this service is used up, so its other models can't answer either."""


@dataclass(frozen=True)
class Model:
    label: str      # name shown in the app, e.g. "Gemma 4 31B · OpenRouter (free)"
    backend: str    # "ollama" or a key of config.PROVIDERS, e.g. "openrouter"
    name: str       # model id, e.g. "google/gemma-4-31b-it:free"


def get_model(label: str) -> Model:
    backend, name = config.MODEL_CHOICES[label]
    return Model(label, backend, name)


# Each thread has its own choice, and Streamlit runs every visitor in a thread of their own. With one shared
# setting, a visitor picking a cloud model could redirect someone else's private session to the cloud.
_active: ContextVar[Model] = ContextVar("active model", default=get_model(config.DEFAULT_MODEL))


def active() -> Model:
    return _active.get()


def use(label: str) -> None:
    """Switch the model for later chat() calls in this thread (the app calls this at the start of every run)."""
    _active.set(get_model(label))
    _answered_by.set("")


def check_ready() -> None:
    """Raise LLMUnavailable if the active model can't be used right now."""
    if active().backend == "ollama":
        _check_ollama(active().name)
    else:
        _check_key(active().backend, _key(active().backend))


def has_key(backend: str) -> bool:
    """True for a local model, or a cloud service whose key is set. The app hides cloud models without one."""
    return backend == "ollama" or bool(os.environ.get(config.PROVIDERS[backend]["key"], "").strip())


def chat(system: str, user: str) -> str:
    """Send one system + user message and return the full reply."""
    if active().backend == "ollama":
        return _ollama_call(system, user, stream=False).message.content.strip()
    return _first_available(system, user, stream=False)


def chat_stream(system: str, user: str) -> Iterator[str]:
    """Like chat(), but yields the reply piece by piece as it's generated (for the UI)."""
    if active().backend == "ollama":
        for part in _ollama_call(system, user, stream=True):
            yield part.message.content
        return
    first, rest = _first_available(system, user, stream=True)
    yield first
    yield from rest


# Which model wrote the last reply in this thread, and until when a busy model is tried last
_answered_by: ContextVar[str] = ContextVar("answered by", default="")
_busy_until: dict[str, float] = {}


def answered_by() -> str:
    """The model that wrote the last reply. It can differ from active() when that one was busy."""
    return _answered_by.get() or active().name


def _first_available(system: str, user: str, stream: bool):
    """Ask the chosen cloud model, then the other cloud models if it's busy. Local models are never mixed in:
    someone who chose one did so to keep their documents on this computer.

    Returns the reply, or for a stream (first piece, the rest). A stream only switches before its first words
    arrive: once you see an answer appearing, it won't be swapped for another model's halfway through."""
    chosen = active()
    models = [(chosen.backend, chosen.name)]
    if config.SWITCH_WHEN_BUSY:
        models += [(backend, name) for backend, name in config.MODEL_CHOICES.values()
                   if backend != "ollama" and name != chosen.name and has_key(backend)]
    now = time.monotonic()
    models.sort(key=lambda m: _busy_until.get(m[1], 0) > now)      # stable, so otherwise the order is kept
    used_up, problems = set(), []
    for backend, name in models:
        if backend in used_up:
            continue
        try:
            response = _cloud_call(backend, name, system, user, stream)
            if stream:
                pieces = _pieces(response, backend, name)
                text = next(pieces, "")
            else:
                text = (response.choices[0].message.content or "").strip() if response.choices else ""
            if not text:
                raise ModelBusy(f"'{name}' sent an empty reply. Try again, or pick another model in the sidebar.")
        except LimitReached as e:
            used_up.add(backend)             # its other models share the same limit, so skip them
            problems.append(e)
            continue
        except ModelBusy as e:
            _busy_until[name] = time.monotonic() + config.BUSY_PAUSE
            problems.append(e)
            continue
        _answered_by.set(name)
        return (text, pieces) if stream else text
    if len(problems) == 1:
        raise problems[0]
    raise LLMUnavailable("All the free AI models are busy or not answering right now. Try again in a few minutes.")


def _pieces(response, backend: str, model: str) -> Iterator[str]:
    """The non-empty text pieces of a streamed reply, with errors turned into friendly messages."""
    try:
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except openai.OpenAIError as e:
        raise _friendly(e, backend, model) from None


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# --- Ollama (local) -----------------------------------------------------------

OLLAMA_NOT_RUNNING = "Ollama is not running. Start it with:  brew services start ollama"


@lru_cache(maxsize=1)
def get_ollama_client() -> ollama.Client:
    return ollama.Client(host=config.OLLAMA_HOST)


def ollama_available() -> bool:
    """True if an Ollama server answers (never the case on hosted servers like Streamlit Cloud)."""
    try:
        get_ollama_client().list()
        return True
    except Exception:
        return False


def _check_ollama(model: str) -> None:
    try:
        installed = {m.model for m in get_ollama_client().list().models}
    except ConnectionError:
        raise LLMUnavailable(OLLAMA_NOT_RUNNING) from None
    if model not in installed:
        raise LLMUnavailable(f"Model '{model}' is not downloaded. Run:  ollama pull {model}")


def _ollama_call(system: str, user: str, stream: bool):
    try:
        return get_ollama_client().chat(
            model=active().name,
            messages=_messages(system, user),
            stream=stream,
            options={
                "temperature": config.LLM_TEMPERATURE,
                # Ollama's default context is small; without this, long prompts get silently cut off.
                "num_ctx": config.LLM_CONTEXT_TOKENS,
            },
        )
    except ConnectionError:
        raise LLMUnavailable(OLLAMA_NOT_RUNNING) from None
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise LLMUnavailable(
                f"Model '{active().name}' is not downloaded. Run:  ollama pull {active().name}"
            ) from None
        raise


# --- Cloud services (OpenRouter, Groq) ----------------------------------------------


def _key(backend: str) -> str:
    provider = config.PROVIDERS[backend]
    key = os.environ.get(provider["key"], "").strip()
    if not key:
        raise LLMUnavailable(
            f"No {provider['name']} API key found. Create a free key at {provider['signup']}, then add this line to "
            "the .env file in the project folder (or, when hosted on Streamlit Cloud, to the app's Settings → "
            f"Secrets):  {provider['key']}={provider['example']}")
    return key


@lru_cache(maxsize=8)
def _check_key(backend: str, key: str) -> None:
    """Ask the service whether the key is valid. Cached, so the app doesn't re-check on every click."""
    provider = config.PROVIDERS[backend]
    try:
        response = httpx.get(provider["url"] + provider["check"], headers={"Authorization": f"Bearer {key}"}, timeout=10)
    except httpx.HTTPError:
        raise LLMUnavailable(f"Can't reach {provider['name']}. Check your internet connection.") from None
    if response.status_code == 401:
        raise LLMUnavailable(f"{provider['name']} rejected the API key. Check {provider['key']} in .env.")


@lru_cache(maxsize=8)
def get_client(backend: str, key: str) -> openai.OpenAI:
    return openai.OpenAI(
        api_key=key,
        base_url=config.PROVIDERS[backend]["url"],
        timeout=60,      # free models are sometimes slow; after this, trying another one is quicker
        max_retries=0,
        default_headers={"X-Title": "Personal Knowledge Assistant"},   # OpenRouter shows the app name; others ignore it
    )


def _cloud_call(backend: str, model: str, system: str, user: str, stream: bool):
    try:
        return get_client(backend, _key(backend)).chat.completions.create(
            model=model,
            messages=_messages(system, user),
            temperature=config.LLM_TEMPERATURE,
            stream=stream,
        )
    except openai.OpenAIError as e:
        raise _friendly(e, backend, model) from None


def _friendly(e: Exception, backend: str, model: str) -> LLMUnavailable:
    """Turn an error from the service into a message that says what to do. ModelBusy and LimitReached let
    another model try; the rest stop, because no other model would do better (e.g. no internet)."""
    provider = config.PROVIDERS[backend]
    service = provider["name"]
    if isinstance(e, openai.AuthenticationError):
        return LLMUnavailable(f"{service} rejected the API key. Check {provider['key']} in .env.")
    if isinstance(e, openai.RateLimitError):
        if backend == "openrouter" and "upstream" in str(e.body):
            # Popular free models share one pool across all OpenRouter users; that's not your own limit.
            return ModelBusy(f"'{model}' is busy right now (its free pool is shared by everyone on OpenRouter). "
                             "Try again in a minute, or pick another model in the sidebar.")
        if backend == "openrouter":
            # OpenRouter's limit covers all of its free models together.
            return LimitReached("Free-model limit reached (OpenRouter allows about 20 requests a minute and 50 a day "
                                "on free models). Wait a minute, or pick another model in the sidebar.")
        # Groq counts each model separately, so another model may still have room.
        return ModelBusy(f"'{model}' has reached its free limit at {service} for now. Wait a minute, "
                         "or pick another model in the sidebar.")
    if isinstance(e, openai.NotFoundError):
        return ModelBusy(f"'{model}' is no longer available on {service} (free models change often). "
                         "Pick another model, or update MODEL_CHOICES in config.py.")
    if isinstance(e, openai.APITimeoutError):
        return ModelBusy(f"'{model}' didn't answer within a minute. Try again, or pick another model.")
    if isinstance(e, openai.APIConnectionError):
        return LLMUnavailable(f"Can't reach {service}. Check your internet connection.")
    if isinstance(e, openai.APIStatusError):
        if e.status_code == 413:
            # A free plan can cap the size of one request; another model may take it.
            return ModelBusy(f"The request is too long for '{model}' on {service}'s free plan.")
        # e.g. 402/403: some free OpenRouter models need "Allow free model training" in its privacy settings.
        return LLMUnavailable(f"{service} error {e.status_code} for {model}: {e.message}")
    return LLMUnavailable(f"{service} stopped answering part-way ({type(e).__name__}). Try again.")
