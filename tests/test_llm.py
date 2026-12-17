"""LLM backend tests with fake clients: no Ollama, no internet, no real API key."""

from types import SimpleNamespace

import httpx
import openai
import pytest

import config
from assistant import llm

OPENROUTER = next(label for label, (backend, _) in config.MODEL_CHOICES.items() if backend == "openrouter")
OLLAMA = next(label for label, (backend, _) in config.MODEL_CHOICES.items() if backend == "ollama")


@pytest.fixture(autouse=True)
def reset_model():
    yield
    llm.use(config.DEFAULT_MODEL)


class FakeCompletions:
    def __init__(self, reply="Hello", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        if kwargs["stream"]:
            pieces = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))])
                      for p in ("Hel", None, "lo")]
            return iter(pieces + [SimpleNamespace(choices=[])])   # final usage chunk has no choices
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"  {self.reply} "))])


def fake_openrouter(monkeypatch, **kwargs) -> FakeCompletions:
    completions = FakeCompletions(**kwargs)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(llm, "get_openrouter_client", lambda key: client)
    llm.use(OPENROUTER)
    return completions


def status_error(cls, code):
    response = httpx.Response(code, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"))
    return cls("error", response=response, body=None)


def test_use_switches_active_model():
    llm.use(OLLAMA)
    assert llm.active().backend == "ollama"
    llm.use(OPENROUTER)
    assert llm.active().backend == "openrouter"
    assert llm.active().name == config.MODEL_CHOICES[OPENROUTER][1]


def test_openrouter_chat_sends_model_and_messages(monkeypatch):
    completions = fake_openrouter(monkeypatch)
    assert llm.chat("be careful", "question?") == "Hello"
    call = completions.calls[0]
    assert call["model"] == llm.active().name
    assert call["messages"] == [{"role": "system", "content": "be careful"}, {"role": "user", "content": "question?"}]
    assert call["temperature"] == config.LLM_TEMPERATURE


def test_openrouter_stream_skips_empty_pieces(monkeypatch):
    fake_openrouter(monkeypatch)
    assert list(llm.chat_stream("s", "u")) == ["Hel", "lo"]


def test_missing_key_explains_how_to_add_it(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    llm.use(OPENROUTER)
    with pytest.raises(llm.LLMUnavailable, match="openrouter.ai/keys"):
        llm.check_ready()
    with pytest.raises(llm.LLMUnavailable, match="OPENROUTER_API_KEY"):
        llm.chat("s", "u")


@pytest.mark.parametrize("error, message", [
    (status_error(openai.RateLimitError, 429), "Free-model limit reached"),
    (status_error(openai.AuthenticationError, 401), "rejected the API key"),
    (status_error(openai.NotFoundError, 404), "no longer available"),
    (status_error(openai.PermissionDeniedError, 403), "OpenRouter error 403"),
    (openai.APIConnectionError(request=httpx.Request("POST", "https://openrouter.ai")), "internet connection"),
])
def test_openrouter_errors_become_friendly_messages(monkeypatch, error, message):
    fake_openrouter(monkeypatch, error=error)
    with pytest.raises(llm.LLMUnavailable, match=message):
        llm.chat("s", "u")


def test_check_ready_validates_key_once(monkeypatch):
    calls = []

    def fake_get(url, headers, timeout):
        calls.append(headers["Authorization"])
        return httpx.Response(401 if "bad" in headers["Authorization"] else 200)

    monkeypatch.setattr(llm.httpx, "get", fake_get)
    llm._check_openrouter_key.cache_clear()
    llm.use(OPENROUTER)

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-good")
    llm.check_ready()
    llm.check_ready()
    assert calls == ["Bearer sk-or-good"]            # cached: one network call

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-bad")
    with pytest.raises(llm.LLMUnavailable, match="rejected"):
        llm.check_ready()
    llm._check_openrouter_key.cache_clear()


def test_shared_pool_rate_limit_is_not_blamed_on_the_user(monkeypatch):
    response = httpx.Response(429, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"))
    error = openai.RateLimitError("error", response=response,
                                  body={"metadata": {"raw": "temporarily rate-limited upstream"}})
    fake_openrouter(monkeypatch, error=error)
    with pytest.raises(llm.LLMUnavailable, match="shared by everyone"):
        llm.chat("s", "u")
