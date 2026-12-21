"""UI tests with Streamlit's AppTest. Uses a fake LLM and a temporary database,
so they don't need Ollama and never touch ./chroma_db."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
from assistant import llm

FIXTURES = Path(__file__).parent / "fixtures"
APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "db")
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "SAMPLES_DIR", FIXTURES)
    monkeypatch.setattr(llm, "check_ready", lambda: None)
    monkeypatch.setattr(llm, "ollama_available", lambda: True)
    monkeypatch.setattr(llm, "chat", lambda system, user: "- Leave is 25 days [sample.docx, section: Leave Policy]")
    monkeypatch.setattr(llm, "chat_stream",
                        lambda system, user: iter(["Employees get 25 days ", "[sample.docx, section: Leave Policy]."]))
    st.cache_resource.clear()   # the cached VectorStore must pick up the temp CHROMA_DIR
    st.cache_data.clear()       # the cached model list must pick up the faked Ollama status
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


def start() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def index_samples(at: AppTest) -> AppTest:
    next(b for b in at.sidebar.button if b.label == "Index samples/ and uploads/").click().run()
    return at


def test_empty_state_prompts_for_documents():
    at = start()
    assert not at.exception
    assert "No documents yet" in at.sidebar.caption[0].value
    assert at.chat_input[0].disabled


def test_index_samples_lists_documents():
    at = index_samples(start())
    assert not at.exception
    assert "Indexed (6)" in [h.value for h in at.sidebar.subheader]


def test_chat_answer_with_cited_sources():
    at = index_samples(start())
    at.chat_input[0].set_value("How many leave days?").run()
    assert not at.exception
    assert "25 days" in at.chat_message[1].markdown[0].value
    assert any("[sample.docx, section: Leave Policy]** · ✅ cited" in m.value for m in at.markdown)


def test_summarise_tab():
    at = index_samples(start())
    at.selectbox[0].select("sample.docx").run()
    next(b for b in at.button if b.label == "Summarise").click().run()
    assert not at.exception
    assert any("Leave is 25 days" in m.value for m in at.markdown)


def test_compare_tab():
    at = index_samples(start())
    at.multiselect[0].select("sample.docx").select("sample.md").run()
    next(b for b in at.button if b.label == "Compare").click().run()
    assert not at.exception
    assert any("### Sources" in m.value for m in at.markdown)


def test_delete_document():
    at = index_samples(start())
    next(b for b in at.sidebar.button if b.key == "del_sample.pdf").click().run()
    assert "Indexed (5)" in [h.value for h in at.sidebar.subheader]


def test_model_unavailable_is_shown(monkeypatch):
    def down():
        raise llm.LLMUnavailable("Ollama is not running. Start it with:  brew services start ollama")

    monkeypatch.setattr(llm, "check_ready", down)
    at = start()
    assert "brew services start ollama" in at.sidebar.error[0].value


def test_follow_up_shows_rewritten_search(monkeypatch):
    at = index_samples(start())
    at.chat_input[0].set_value("How many leave days?").run()
    monkeypatch.setattr(llm, "chat", lambda system, user: "How many leave days do managers get?")
    at.chat_input[0].set_value("And for managers?").run()
    assert not at.exception
    assert any("Searched for: How many leave days do managers get?" in c.value for c in at.caption)


def test_index_samples_reports_bad_files(tmp_path, monkeypatch):
    import shutil
    folder = tmp_path / "samples"
    shutil.copytree(FIXTURES, folder)
    (folder / "broken.docx").write_bytes(b"nope")
    monkeypatch.setattr(config, "SAMPLES_DIR", folder)
    at = index_samples(start())
    assert not at.exception
    assert any("broken.docx" in w.value for w in at.sidebar.warning)
    assert "Indexed (6)" in [h.value for h in at.sidebar.subheader]


def test_local_models_hidden_when_ollama_unreachable(monkeypatch):
    monkeypatch.setattr(llm, "ollama_available", lambda: False)
    at = start()
    assert not at.exception
    assert all("local" not in o for o in at.sidebar.selectbox[0].options)
    assert any("Ollama isn't running" in c.value for c in at.sidebar.caption)


@pytest.mark.parametrize("keys, shown", [
    ({"OPENROUTER_API_KEY"}, {"openrouter", "ollama"}),
    ({"OPENROUTER_API_KEY", "GROQ_API_KEY"}, {"openrouter", "groq", "ollama"}),
    (set(), {"openrouter", "groq", "ollama"}),   # no key at all: all stay, so choosing one explains how to add one
])
def test_cloud_models_appear_only_with_their_key(monkeypatch, keys, shown):
    for provider in config.PROVIDERS.values():
        if provider["key"] in keys:
            monkeypatch.setenv(provider["key"], "test-key")
        else:
            monkeypatch.delenv(provider["key"], raising=False)
    at = start()
    backends = {config.MODEL_CHOICES[label][0] for label in at.selectbox(key="model").options}
    assert backends == shown


def test_the_answer_names_a_stand_in_model(monkeypatch):
    monkeypatch.setattr(llm, "answered_by", lambda: "openai/gpt-oss-120b")
    at = index_samples(start())
    at.chat_input[0].set_value("What is the notice period?").run()
    assert any("Answered by openai/gpt-oss-120b" in c.value for c in at.caption)
