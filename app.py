import sys
import shutil
import tempfile
import uuid
from pathlib import Path

import streamlit as st

# let the app import your modules from src/
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ingest import load_papers                  # noqa: E402
from chunking import chunk_documents            # noqa: E402
from vector_store import build_vectorstore       # noqa: E402
from rag_chain import build_chain               # noqa: E402

MAX_FILES = 5
MAX_PAGES = 150          # total pages across all uploads (protects your embedding quota)
ALL_PAPERS = "All papers"

st.set_page_config(page_title="Research Paper Assistant", page_icon="📄")
st.title("📄 Research Paper Assistant")
st.caption("Upload papers, ask questions, get answers with sources.")


# ---------- helpers ----------

def clean_question(text):
    """Collapse whitespace/newlines and strip stray surrounding quotes."""
    text = " ".join(text.split())
    return text.strip("\"'“”‘’ ").strip()


def init_state():
    st.session_state.setdefault("session_id", uuid.uuid4().hex)
    st.session_state.setdefault("vectorstore", None)
    st.session_state.setdefault("papers", [])
    st.session_state.setdefault("signature", None)
    st.session_state.setdefault("session_dir", None)
    st.session_state.setdefault("chains", {})
    st.session_state.setdefault("messages", [])


def file_signature(files):
    return tuple(sorted((f.name, f.size) for f in files))


def index_uploaded_files(files):
    """Save uploads to a private folder, then ingest -> chunk -> embed."""
    session_dir = Path(tempfile.mkdtemp(prefix=f"paperqa_{st.session_state.session_id[:8]}_"))
    papers_dir = session_dir / "papers"
    papers_dir.mkdir()

    for f in files:
        safe_name = Path(f.name).name            # drop any folder parts
        (papers_dir / safe_name).write_bytes(f.getvalue())

    docs = load_papers(str(papers_dir))
    if not docs:
        raise ValueError("No readable text found. Scanned PDFs are not supported yet.")
    if len(docs) > MAX_PAGES:
        raise ValueError(f"{len(docs)} pages is over the limit of {MAX_PAGES}. Upload fewer or shorter papers.")

    chunks = chunk_documents(docs)
    vectorstore = build_vectorstore(chunks, persist_dir=str(session_dir / "chroma"))

    # replace the old session (ignore errors: Windows may still hold file locks)
    old_dir = st.session_state.session_dir
    if old_dir:
        shutil.rmtree(old_dir, ignore_errors=True)

    st.session_state.session_dir = str(session_dir)
    st.session_state.vectorstore = vectorstore
    st.session_state.papers = sorted({d.metadata["paper"] for d in docs})
    st.session_state.chains = {}
    st.session_state.messages = []
    st.session_state.signature = file_signature(files)
    return len(docs), len(chunks)


def get_chain(paper):
    """Build (and cache) one chain per paper filter."""
    key = paper or ALL_PAPERS
    chains = st.session_state.chains
    if key not in chains:
        chains[key] = build_chain(paper=paper, vectorstore=st.session_state.vectorstore)
    return chains[key]


def docs_to_sources(docs):
    """Turn retrieved Documents into plain dicts (safe to keep in session_state)."""
    sources, seen = [], set()
    for d in docs:
        paper = d.metadata.get("paper", "unknown")
        page = d.metadata.get("page_number", "?")
        snippet = " ".join(d.page_content.split())[:300]
        key = (paper, page, snippet[:80])
        if key in seen:
            continue
        seen.add(key)
        sources.append({"paper": paper, "page": page, "snippet": snippet})
    return sources


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['paper']}**, page {s['page']}")
            st.caption(s["snippet"] + "...")


# ---------- sidebar ----------

init_state()

with st.sidebar:
    st.header("Your papers")
    uploaded = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Up to {MAX_FILES} files, {MAX_PAGES} pages in total.",
    )

    if st.button("Process papers", type="primary", disabled=not uploaded):
        if len(uploaded) > MAX_FILES:
            st.error(f"Please upload at most {MAX_FILES} files.")
        elif file_signature(uploaded) == st.session_state.signature:
            st.info("These papers are already processed.")
        else:
            try:
                with st.spinner("Reading and embedding papers. This can take a few minutes on the free tier..."):
                    n_pages, n_chunks = index_uploaded_files(uploaded)
                st.success(f"Done: {n_pages} pages, {n_chunks} chunks.")
            except Exception as e:
                st.error(f"Could not process the papers: {e}")

    if st.session_state.papers:
        st.subheader("Ready")
        for name in st.session_state.papers:
            st.write(f"• {name}")
        choice = st.selectbox("Ask about", [ALL_PAPERS] + st.session_state.papers)
    else:
        choice = ALL_PAPERS

    if st.session_state.messages and st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---------- chat ----------

if st.session_state.vectorstore is None:
    st.info("Upload one or more PDFs in the sidebar and press **Process papers** to begin.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources"))

question = st.chat_input("Ask a question about your papers")

if question:
    if st.session_state.vectorstore is None:
        st.warning("Please process some papers first.")
        st.stop()

    q = clean_question(question)
    if not q:
        st.stop()

    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    paper_filter = None if choice == ALL_PAPERS else choice

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = get_chain(paper_filter).invoke(q)
            answer = result["answer"]
            sources = docs_to_sources(result.get("docs", []))
            st.markdown(answer)
            render_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")