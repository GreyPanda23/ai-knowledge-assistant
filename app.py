"""Streamlit web app. Run with:  .venv/bin/streamlit run app.py

UI only: all the logic lives in the assistant/ package.
"""

import os
import re
import tempfile
from pathlib import Path

import streamlit as st

import config
from assistant import llm
from assistant.compare import compare_documents
from assistant.libraries import LIBRARIES
from assistant.loaders import UnsupportedFileError
from assistant.qa import (NOT_FOUND, SPREADSHEETS, condense_question, find_citations, is_spreadsheet_redirect,
                          stream_answer, tidy)
from assistant.summarize import summarize_document
from assistant.vector_store import VectorStore

st.set_page_config(page_title="Knowledge Assistant", page_icon="📚", layout="wide")

# On Streamlit Cloud the keys come from the app's Secrets settings instead of .env.
try:
    for provider in config.PROVIDERS.values():
        if provider["key"] in st.secrets:
            os.environ.setdefault(provider["key"], st.secrets[provider["key"]])
except Exception:   # no secrets file when running locally: .env is used instead
    pass


@st.cache_resource(show_spinner="Loading search index…")
def get_store() -> VectorStore:
    """The saved library on disk (SAVED_LIBRARY on). Cached so it loads once, not on every click.
    cache_resource is shared by every session, which is fine on your own computer and wrong on a hosted app."""
    return VectorStore(persist_dir=config.CHROMA_DIR)


def private_store() -> VectorStore:
    """This visitor's own library (see assistant/libraries.py)."""
    state.library, library, expired = LIBRARIES.get(state.get("library"))
    if expired:
        state.library_expired = True
    return library


def add_upload(name: str, data: bytes) -> int:
    """Index an uploaded file. The saved library keeps a copy in uploads/; a private one keeps nothing on disk."""
    name = Path(name).name                      # a file name only, never a path to somewhere else
    if config.SAVED_LIBRARY:
        config.UPLOAD_DIR.mkdir(exist_ok=True)
        path = config.UPLOAD_DIR / name
        path.write_bytes(data)
        return store.add_file(path)
    with tempfile.TemporaryDirectory() as folder:   # the loaders read files, so it exists for a moment only
        path = Path(folder) / name
        path.write_bytes(data)
        return store.add_file(path)


def md_escape(text: str) -> str:
    """Show a file name literally. Otherwise a name like '[x](http://…).pdf' would become a link."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|~<>$:])", r"\\\1", text)


def no_links(text: str) -> str:
    """Keep the formatting of AI answers and document excerpts but drop pictures and links. A picture would make the
    browser fetch it from someone else's server, and text in a document could ask the AI to add one."""
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)


def model_status() -> str | None:
    """Return an error message if the selected model can't be used, else None."""
    try:
        llm.check_ready()
        return None
    except llm.LLMUnavailable as e:
        return str(e)


def show_sources(sources: list[dict]) -> None:
    """Expandable list of the chunks the model was shown, with cited ones marked."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            mark = "✅ cited" if s["cited"] else "· shown to model"
            st.markdown(f"**{md_escape(s['citation'])}** · {mark} · similarity {s['score']:.2f}")
            st.caption(no_links(s["text"][:600]) + ("…" if len(s["text"]) > 600 else ""))


state = st.session_state
store = get_store() if config.SAVED_LIBRARY else private_store()
state.setdefault("messages", [])        # chat history: {"role", "content", "sources"}
state.setdefault("uploader_key", 0)     # changing the key empties the uploader after indexing
state.setdefault("summary", None)
state.setdefault("comparison", None)
@st.cache_data(ttl=60, show_spinner=False)
def model_options() -> list[str]:
    """Local models only when Ollama is reachable (never on Streamlit Cloud), and cloud models only when their
    service's key is set. With no key at all, they all stay, so choosing one explains how to add a key."""
    local_ok = llm.ollama_available()
    usable = [label for label, (backend, _) in config.MODEL_CHOICES.items()
              if (backend == "ollama" and local_ok) or (backend != "ollama" and llm.has_key(backend))]
    if any(config.MODEL_CHOICES[label][0] != "ollama" for label in usable):
        return usable
    return [label for label, (backend, _) in config.MODEL_CHOICES.items() if backend != "ollama" or local_ok]


def stand_in_note() -> str:
    """Says which model answered when the chosen one was busy and another stepped in, else ''."""
    if llm.active().backend != "ollama" and llm.answered_by() != llm.active().name:
        return f"Answered by {llm.answered_by()}, because {llm.active().name} was busy."
    return ""


options = model_options() or [config.DEFAULT_MODEL]
state.setdefault("model", config.DEFAULT_MODEL)
if state.model not in options:   # e.g. a model removed from config, or Ollama stopped
    state.model = options[0]
llm.use(state.model)   # every run sets its own model before any LLM call

# --- Sidebar: documents and model status ------------------------------------

with st.sidebar:
    st.header("📁 Documents")

    uploads = st.file_uploader(
        "Add files",
        type=[ext.lstrip(".") for ext in sorted(config.SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key=f"uploader_{state.uploader_key}",
    )
    if uploads:
        with st.spinner(f"Indexing {len(uploads)} file(s)…"):
            for f in uploads:
                shown = md_escape(f.name)
                try:
                    added = add_upload(f.name, f.getvalue())
                    st.toast(f"{shown}: {added} chunks added" if added else f"{shown}: already up to date")
                except (UnsupportedFileError, ValueError) as e:
                    st.error(md_escape(str(e)))
                except Exception as e:   # a corrupt file shouldn't crash the app
                    st.error(f"Couldn't read {shown}: {md_escape(str(e))}")
        state.uploader_key += 1
        st.rerun()

    if state.pop("library_expired", False):
        st.info(f"Your documents were cleared after {config.PRIVATE_IDLE_MINUTES} minutes without use. "
                "Upload them again to continue.")

    # Indexing folders on the server is for the saved library only. Online, samples/ isn't there, and the clean-up
    # of old indexes would delete other visitors' libraries.
    if config.SAVED_LIBRARY and st.button("Index samples/ and uploads/", use_container_width=True,
                 help="Adds new or changed files. Also rebuilds the index after the embedding model changes."):
        with st.spinner("Indexing… (the first time after a model change can take a minute)"):
            added, errors = {}, {}
            for folder in (config.SAMPLES_DIR, config.UPLOAD_DIR):
                if folder.exists():
                    a, e = store.index_folder(folder)
                    added |= a
                    errors |= e
            store.drop_other_collections()   # old indexes from previous embedding models
        new = sum(1 for n in added.values() if n)
        st.toast(f"{new} file(s) indexed" if new else "All files already up to date")
        for error in errors.values():
            st.warning(error)

    docs = store.list_documents()
    st.subheader(f"Indexed ({len(docs)})")
    if not config.SAVED_LIBRARY:
        st.caption(f"🔒 Private to you: other visitors can't see these documents. They're kept in memory only, "
                   f"never saved, and deleted after {config.PRIVATE_IDLE_MINUTES} minutes without use.")
    if not docs:
        if config.SAVED_LIBRARY:
            st.caption("No documents yet. Upload files, or click the button above to index the samples/ "
                       "and uploads/ folders (needed again after changing the embedding model).")
        else:
            st.caption("No documents yet. Upload files above.")
    if any(Path(name).suffix.lower() in SPREADSHEETS for name in docs):
        st.caption(f"📊 Spreadsheets: good for looking up rows here. For totals, averages and trends, use the "
                   f"[AI Data Analyst]({config.DATA_ANALYST_URL}), which calculates from every row.")
    for name, chunks in docs.items():
        col_name, col_delete = st.columns([5, 1])
        col_name.markdown(md_escape(name))
        col_name.caption(f"{chunks} chunk(s)")
        if col_delete.button("🗑", key=f"del_{name}", help="Remove this file from the index"):
            store.delete_document(name)
            if config.SAVED_LIBRARY:   # uploaded copies only; samples/ is left alone
                (config.UPLOAD_DIR / Path(name).name).unlink(missing_ok=True)
            st.rerun()

    st.divider()
    st.header("🤖 Model")
    st.selectbox("Answer with", options, key="model", label_visibility="collapsed")
    if not any(config.MODEL_CHOICES[label][0] == "ollama" for label in options):
        st.caption("Local models are hidden because Ollama isn't running on this computer.")
    llm.use(state.model)
    problem = model_status()
    if problem:
        st.error(f"Model unavailable\n\n{problem}")
    else:
        st.success(f"Ready: {llm.active().name}")
    if llm.active().backend == "ollama":
        st.caption("Runs on this computer. Your documents never leave it.")
    else:
        # Permission covers the documents there were when it was given: a new file needs asking again.
        # (Reset before the toggle is drawn: Streamlit doesn't allow changing a widget's value after that.)
        if state.get("allow_ai") and not set(docs) <= state.get("allowed_docs", set()):
            state.allow_ai = False
            state.permission_reset = True
        st.toggle("Let the AI read these documents", key="allow_ai",
                  on_change=lambda: state.update(allowed_docs=set(store.list_documents())),
                  help="Needed for Chat, Summarise and Compare with a cloud model. It turns off when you add a file.")
        if state.pop("permission_reset", False):
            st.caption("⚠️ Turned off because you added a file. Turn it on again to include it.")
        service = config.PROVIDERS[llm.active().backend]["name"]
        st.caption(f"When on, text from your documents goes to {service} and the company that made the model (if "
                   "it's busy, another free cloud model, on OpenRouter or Groq, steps in): the passages that match "
                   "each question and your recent questions in Chat, the whole document in Summarise, and matching "
                   "passages of each document in Compare. Free models may keep what they're sent. For private "
                   "documents, use the local model.")

    st.divider()
    st.caption(f"Companion app: the [AI Data Analyst]({config.DATA_ANALYST_URL}) checks and analyses CSV and Excel "
               "files, calculating every number from the data.")

# --- Main area ---------------------------------------------------------------

# The AI may read the documents with a local model, or with a cloud model after the visitor said yes.
may_send = llm.active().backend == "ollama" or bool(state.get("allow_ai"))
ASK_FIRST = ("To use a cloud model, turn on **Let the AI read these documents** in the sidebar first, "
             "or choose the local model.")

st.title("📚 Personal Knowledge Assistant")
chat_tab, summary_tab, compare_tab = st.tabs(["💬 Chat", "📝 Summarise", "⚖️ Compare"])

with chat_tab:
    if not docs:
        st.info("Add some documents in the sidebar to get started.")
    for i, msg in enumerate(state.messages):
        with st.chat_message(msg["role"]):
            if msg.get("query"):
                st.caption(f"🔎 Searched for: {msg['query']}")
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and is_spreadsheet_redirect(msg["content"]):
                st.link_button("Open the AI Data Analyst ↗", config.DATA_ANALYST_URL, key=f"analyst_{i}")
            if msg.get("note"):
                st.caption(msg["note"])
            show_sources(msg.get("sources", []))
    if state.messages and st.button("Clear chat"):
        state.messages = []
        st.rerun()

    if docs and not may_send:
        st.info(ASK_FIRST)
    question = st.chat_input("Ask about your documents…", disabled=not docs or bool(problem) or not may_send)
    if question:
        # Earlier (question, answer) pairs, so follow-ups like "and in 2024?" can be understood.
        msgs = state.messages
        history = [(msgs[i]["content"], msgs[i + 1]["content"])
                   for i in range(0, len(msgs) - 1, 2)
                   if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant"]
        state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            query = None
            try:
                with st.spinner("Thinking…"):
                    query = condense_question(question, history)
                if query != question:
                    st.caption(f"🔎 Searched for: {query}")
                results, pieces = stream_answer(query, store)
                box, text = st.empty(), ""
                for piece in pieces:                   # shows the answer word by word, links and pictures removed
                    text += piece
                    box.markdown(no_links(text) + " ▌")
                text = no_links(tidy(text))
                box.markdown(text)
            except llm.LLMUnavailable as e:
                results, text = [], f"⚠️ {e}"
                st.error(text)
            note = stand_in_note() if results else ""
            if note:
                st.caption(note)
            cited = find_citations(text, results)
            sources = [
                {"citation": r.chunk.citation, "text": r.chunk.text, "score": r.score,
                 "cited": r.chunk.citation in cited}
                for r in results
            ]
            if text.strip() == NOT_FOUND:
                st.caption("Tip: try rephrasing, or check that the right document is indexed.")
            if is_spreadsheet_redirect(text):
                st.link_button("Open the AI Data Analyst ↗", config.DATA_ANALYST_URL, key="analyst_new")
            show_sources(sources)
        state.messages.append({"role": "assistant", "content": text, "sources": sources, "note": note,
                               "query": query if query and query != question else None})

with summary_tab:
    if not docs:
        st.info("Add some documents in the sidebar to get started.")
    else:
        doc = st.selectbox("Document", list(docs))
        style = st.segmented_control("Length", ["short", "detailed"], default="short",
                                     format_func=str.capitalize)
        if not may_send:
            st.info(ASK_FIRST)
        if st.button("Summarise", type="primary", disabled=bool(problem) or not may_send):
            with st.status("Summarising…", expanded=True) as status:
                try:
                    result = summarize_document(doc, store, style or "short", on_progress=status.write)
                    state.summary = {"doc": doc, "text": result.text, "calls": result.llm_calls,
                                     "chunks": len(result.chunks), "note": stand_in_note()}
                    status.update(label="Done", state="complete", expanded=False)
                except (llm.LLMUnavailable, ValueError) as e:
                    status.update(label="Failed", state="error")
                    st.error(str(e))
        if state.summary:
            s = state.summary
            st.subheader(md_escape(s["doc"]))
            if Path(s["doc"]).suffix.lower() in SPREADSHEETS:
                st.caption(f"This describes the spreadsheet. Totals or averages in it come from the rows the AI read; "
                           f"for exact figures use the [AI Data Analyst]({config.DATA_ANALYST_URL}).")
            st.markdown(no_links(s["text"]))
            st.caption(f"{s['chunks']} chunk(s) read · {s['calls']} model call(s)")
            if s.get("note"):
                st.caption(s["note"])

with compare_tab:
    if len(docs) < 2:
        st.info("Index at least two documents to compare them.")
    else:
        chosen = st.multiselect("Documents (2 or more)", list(docs))
        topic = st.text_input("Compare on", placeholder="e.g. payment terms, penalties, termination "
                                                       "(leave blank for key facts and figures)")
        if not may_send:
            st.info(ASK_FIRST)
        if st.button("Compare", type="primary", disabled=len(chosen) < 2 or bool(problem) or not may_send):
            with st.spinner("Comparing…"):
                try:
                    result = compare_documents(chosen, store, topic)
                    state.comparison = {"docs": chosen, "topic": result.topic, "text": result.text,
                                        "note": stand_in_note()}
                except (llm.LLMUnavailable, ValueError) as e:
                    st.error(str(e))
        if state.comparison:
            c = state.comparison
            st.caption(f"Comparing {md_escape(', '.join(c['docs']))} on: {md_escape(c['topic'])}")
            st.markdown(no_links(c["text"]))
            if c.get("note"):
                st.caption(c["note"])
