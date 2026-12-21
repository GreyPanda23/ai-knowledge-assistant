"""LLM backend tests with fake clients: no Ollama, no internet, no real API key."""

from types import SimpleNamespace

import httpx
import openai
import pytest

import config
from assistant import llm

OPENROUTER = next(label for label, (backend, _) in config.MODEL_CHOICES.items() if backend == "openrouter")
GROQ = next(label for label, (backend, _) in config.MODEL_CHOICES.items() if backend == "groq")
OLLAMA = next(label for label, (backend, _) in config.MODEL_CHOICES.items() if backend == "ollama")


@pytest.fixture(autouse=True)
def reset_model(monkeypatch):
    monkeypatch.setattr(config, "SWITCH_WHEN_BUSY", False)   # switching has its own tests below
    for provider in config.PROVIDERS.values():               # real keys from .env must not be used in tests
        monkeypatch.delenv(provider["key"], raising=False)
    llm._busy_until.clear()
    yield
    llm._busy_until.clear()
    llm.use(config.DEFAULT_MODEL)


class FakeCompletions:
    def __init__(self, reply="Hello", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def create(self, backend="openrouter", **kwargs):
        self.calls.append(kwargs | {"backend": backend})
        if self.error:
            raise self.error
        if kwargs["stream"]:
            pieces = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))])
                      for p in ("Hel", None, "lo")]
            return iter(pieces + [SimpleNamespace(choices=[])])   # final usage chunk has no choices
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"  {self.reply} "))])


def fake_cloud(monkeypatch, *backends, **kwargs) -> FakeCompletions:
    """Give these services a test key and one shared fake client; each call records which service it went to."""
    completions = FakeCompletions(**kwargs)
    for backend in backends:
        monkeypatch.setenv(config.PROVIDERS[backend]["key"], f"test-key-{backend}")

    def get_client(backend, key):
        assert key == f"test-key-{backend}"
        create = completions.create
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: create(**kw, backend=backend))))
    monkeypatch.setattr(llm, "get_client", get_client)
    return completions


def fake_openrouter(monkeypatch, **kwargs) -> FakeCompletions:
    completions = fake_cloud(monkeypatch, "openrouter", **kwargs)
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
    assert call["model"] == llm.active().name and call["backend"] == "openrouter"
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
    (openai.APITimeoutError(request=httpx.Request("POST", "https://openrouter.ai")), "within a minute"),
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
    llm._check_key.cache_clear()
    llm.use(OPENROUTER)

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-good")
    llm.check_ready()
    llm.check_ready()
    assert calls == ["Bearer sk-or-good"]            # cached: one network call

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-bad")
    with pytest.raises(llm.LLMUnavailable, match="rejected"):
        llm.check_ready()
    llm._check_key.cache_clear()


def test_shared_pool_rate_limit_is_not_blamed_on_the_user(monkeypatch):
    response = httpx.Response(429, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"))
    error = openai.RateLimitError("error", response=response,
                                  body={"metadata": {"raw": "temporarily rate-limited upstream"}})
    fake_openrouter(monkeypatch, error=error)
    with pytest.raises(llm.LLMUnavailable, match="shared by everyone"):
        llm.chat("s", "u")


# --- Switching when a model is busy ---

CLOUD = [name for backend, name in config.MODEL_CHOICES.values() if backend == "openrouter"]


def busy_models(monkeypatch, *busy):
    """Make these models busy; the others answer. Returns the order in which models were tried."""
    monkeypatch.setattr(config, "SWITCH_WHEN_BUSY", True)
    completions, tried = fake_openrouter(monkeypatch), []
    answer = completions.create

    def create(**kwargs):
        tried.append(kwargs["model"])
        if kwargs["model"] in busy:
            response = httpx.Response(429, request=httpx.Request("POST", "https://openrouter.ai"))
            raise openai.RateLimitError("error", response=response, body={"raw": "rate-limited upstream"})
        return answer(**kwargs)
    completions.create = create
    return tried


def test_another_cloud_model_steps_in_and_is_named(monkeypatch):
    tried = busy_models(monkeypatch, CLOUD[0])
    assert llm.chat("s", "u") == "Hello" and llm.answered_by() == CLOUD[1]
    llm.chat("s", "u")
    llm.use(OLLAMA)
    assert llm.answered_by() == llm.active().name      # an old stand-in isn't credited after switching
    assert tried == [CLOUD[0], CLOUD[1], CLOUD[1]]     # the busy one isn't tried first again straight away


def test_all_models_busy(monkeypatch):
    tried = busy_models(monkeypatch, *CLOUD)
    with pytest.raises(llm.LLMUnavailable, match="All the free AI models"):
        llm.chat("s", "u")
    assert tried == CLOUD                              # every cloud model once, and never the local one


def test_own_limit_or_wrong_key_does_not_switch(monkeypatch):
    monkeypatch.setattr(config, "SWITCH_WHEN_BUSY", True)
    for error in (status_error(openai.RateLimitError, 429), status_error(openai.AuthenticationError, 401)):
        completions = fake_openrouter(monkeypatch, error=error)
        with pytest.raises(llm.LLMUnavailable):
            llm.chat("s", "u")
        assert len(completions.calls) == 1


def test_a_local_model_never_switches_to_the_cloud(monkeypatch):
    tried = busy_models(monkeypatch)
    llm.use(OLLAMA)
    monkeypatch.setattr(llm, "_ollama_call", lambda *a, **k: (_ for _ in ()).throw(llm.LLMUnavailable("not running")))
    with pytest.raises(llm.LLMUnavailable, match="not running"):
        llm.chat("s", "private")
    assert tried == []


# --- A second free service (Groq) ---

def rate_limit(body):
    return openai.RateLimitError("error", response=httpx.Response(429, request=httpx.Request("POST", "https://x")), body=body)


def test_groq_model_goes_to_groq_with_its_own_key(monkeypatch):
    completions = fake_cloud(monkeypatch, "groq")
    llm.use(GROQ)
    assert llm.chat("s", "u") == "Hello"
    assert completions.calls[0]["backend"] == "groq" and completions.calls[0]["model"] == config.MODEL_CHOICES[GROQ][1]


def test_missing_groq_key_explains_how_to_add_it(monkeypatch):
    llm.use(GROQ)
    with pytest.raises(llm.LLMUnavailable, match="console.groq.com.*GROQ_API_KEY"):
        llm.chat("s", "u")
    assert not llm.has_key("groq") and llm.has_key("ollama")


def test_models_without_a_key_are_not_tried(monkeypatch):
    tried = busy_models(monkeypatch, CLOUD[0])           # only OpenRouter has a key here
    llm.chat("s", "u")
    assert all(name in CLOUD for name in tried)


def test_groq_steps_in_when_openrouter_is_busy(monkeypatch):
    monkeypatch.setattr(config, "SWITCH_WHEN_BUSY", True)
    completions = fake_cloud(monkeypatch, "openrouter", "groq")
    llm.use(OPENROUTER)
    answer = completions.create

    def create(backend="openrouter", **kwargs):
        if backend == "openrouter":
            completions.calls.append(kwargs | {"backend": backend})
            raise rate_limit({"raw": "rate-limited upstream"})
        return answer(backend=backend, **kwargs)
    completions.create = create
    assert llm.chat("s", "u") == "Hello"
    assert llm.answered_by() == config.MODEL_CHOICES[GROQ][1]


def test_openrouter_daily_limit_skips_its_other_models_but_not_groq(monkeypatch):
    monkeypatch.setattr(config, "SWITCH_WHEN_BUSY", True)
    completions = fake_cloud(monkeypatch, "openrouter", "groq")
    llm.use(OPENROUTER)
    answer, tried = completions.create, []

    def create(backend="openrouter", **kwargs):
        tried.append(backend)
        if backend == "openrouter":
            raise rate_limit(None)                       # the account's own limit, shared by all its models
        if backend == "groq":
            raise rate_limit(None)                       # Groq's limit for this model
        return answer(backend=backend, **kwargs)
    completions.create = create
    with pytest.raises(llm.LLMUnavailable, match="All the free AI models"):
        llm.chat("s", "u")
    assert tried == ["openrouter", "groq"]               # one OpenRouter try, then Groq, then nothing left


def test_groq_limit_or_too_long_request_lets_another_model_answer(monkeypatch):
    monkeypatch.setattr(config, "SWITCH_WHEN_BUSY", True)
    too_long = openai.APIStatusError("too large", response=httpx.Response(413, request=httpx.Request("POST", "https://x")),
                                     body=None)
    for error in (rate_limit(None), too_long):
        llm._busy_until.clear()
        completions = fake_cloud(monkeypatch, "openrouter", "groq")
        llm.use(GROQ)
        answer = completions.create

        def create(backend="openrouter", error=error, **kwargs):
            if backend == "groq":
                raise error
            return answer(backend=backend, **kwargs)
        completions.create = create
        assert llm.chat("s", "u") == "Hello"
        assert llm.answered_by() == config.MODEL_CHOICES[OPENROUTER][1]


def test_check_ready_uses_each_service_s_own_check_page(monkeypatch):
    urls = []
    monkeypatch.setattr(llm.httpx, "get", lambda url, headers, timeout: urls.append(url) or httpx.Response(200))
    llm._check_key.cache_clear()
    fake_cloud(monkeypatch, "openrouter", "groq")
    for label in (OPENROUTER, GROQ):
        llm.use(label)
        llm.check_ready()
    assert urls == ["https://openrouter.ai/api/v1/key", "https://api.groq.com/openai/v1/models"]
    llm._check_key.cache_clear()


# --- Answers shown word by word (streams) ---

def stream_of(*pieces, error=None):
    """A fake streamed reply; with error, it breaks after the pieces."""
    for p in pieces:
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))])
    if error:
        raise error


def test_a_stream_switches_before_its_first_words(monkeypatch):
    monkeypatch.setattr(config, "SWITCH_WHEN_BUSY", True)
    completions = fake_cloud(monkeypatch, "openrouter")
    llm.use(OPENROUTER)
    tried = []

    def create(backend="openrouter", **kwargs):
        tried.append(kwargs["model"])
        if kwargs["model"] == CLOUD[0]:
            raise rate_limit({"raw": "rate-limited upstream"})       # busy before anything arrives
        if kwargs["model"] == CLOUD[1]:
            return stream_of(None, "")                                 # an empty reply counts as busy too
        return stream_of("Hel", "lo")
    completions.create = create
    assert list(llm.chat_stream("s", "u")) == ["Hel", "lo"]
    assert tried == CLOUD[:3] and llm.answered_by() == CLOUD[2]


def test_a_stream_that_breaks_part_way_is_not_swapped(monkeypatch):
    monkeypatch.setattr(config, "SWITCH_WHEN_BUSY", True)
    completions = fake_cloud(monkeypatch, "openrouter")
    llm.use(OPENROUTER)
    broken = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
    completions.create = lambda backend="openrouter", **kw: stream_of("Hel", error=broken)
    pieces = llm.chat_stream("s", "u")
    assert next(pieces) == "Hel"
    with pytest.raises(llm.LLMUnavailable, match="internet connection"):
        next(pieces)
