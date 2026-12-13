import tempfile
import uuid
from pathlib import Path
import streamlit as st

from src.ingest import load_papers
from src.chunking import chunk_documents
from src.vector_store import build_vectorstore
from src.rag_chain import build_chain


st.set_page_config(page_title="Research Paper Assistant")
st.title("Research Paper Assistant")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "chain" not in st.session_state:
    st.session_state.chain = None
if "papers" not in st.session_state:
    st.session_state.papers = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "active_filter" not in st.session_state:
    st.session_state.active_filter = None
    
def clean_question(text: str) -> str:
    """Strip outer whitespace, surrounding quotes, and collapse line breaks/spaces."""
    text = text.strip()
    text = text.strip("\"'“”‘’")  # handles straight and curly quotes from PDFs
    text = " ".join(text.split())
    return text

def normalize_input(x):
    print("CHAIN RECEIVED:", repr(x))
    if isinstance(x, dict):
        return {**x, "input": clean_question(str(x.get("input", "")))}
    return clean_question(str(x))

def debug_retriever_input(q):
    print("RETRIEVER RECEIVED:", repr(q))  # should be a plain str, not a dict or PromptValue
    return q


def index_uploaded_files(files):
    """Save uploads to a temp folder, then ingest -> chunk -> embed -> chain."""
    if not files:
        return

    progress = st.progress(0, text="Saving uploaded files...")
    
    session_dir = Path(tempfile.mkdtemp(prefix=f"{st.session_state.session_id}_"))
    docs_dir = session_dir / "docs"
    db_dir = session_dir / "vectorstore"
    docs_dir.mkdir(parents=True, exist_ok=True)
    
    for file in files:
        dest = docs_dir / Path(file.name).name
        dest.write_bytes(file.getbuffer())
    progress.progress(25, text="Loading papers...")
    docs = load_papers(docs_dir)

    progress.progress(50, text="Chunking documents...")
    chunks = chunk_documents(docs)

    progress.progress(75, text="Building vector store...")
    vectorstore = build_vectorstore(chunks, persist_dir=str(db_dir))

    progress.progress(90, text="Initializing chat chain...")
    
    st.session_state.vectorstore = vectorstore
    st.session_state.active_filter = None
    st.session_state.chain = build_chain(vectorstore=vectorstore, paper_filter=None)
    st.session_state.papers = [Path(file.name).name for file in files]

    progress.progress(100, text="Ready!")
    progress.empty()
    
    paper_filter = None

with st.sidebar:
    st.header("Your papers")

    # TODO 8: file uploader for multiple PDFs
    uploaded_files = st.file_uploader(
        "Upload PDF papers",
        type=["pdf"],
        accept_multiple_files=True,
    )

    # TODO 9: process button with spinner
    if st.button("Process papers", disabled=not uploaded_files):
        with st.spinner("Indexing papers..."):
            index_uploaded_files(uploaded_files)
        st.success(f"Indexed {len(st.session_state.papers)} paper(s).")

    # TODO 10: list processed paper names
    if st.session_state.papers:
        st.subheader("Loaded papers")
        for name in st.session_state.papers:
            st.markdown(f"- {name}")

        # TODO 11: filter dropdown (All papers vs. a single paper)
        choice = st.selectbox(
            "Ask about:",
            options=["All papers"] + st.session_state.papers,
        )
        paper_filter = None if choice == "All papers" else choice
        
        if (
            st.session_state.vectorstore is not None
            and paper_filter != st.session_state.active_filter
        ):
            st.session_state.active_filter = paper_filter
            st.session_state.chain = build_chain(
                vectorstore=st.session_state.vectorstore,
                paper_filter=paper_filter,
            )


# ---------- chat ----------
# TODO 12: replay chat history (with saved sources for assistant messages)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.markdown(f"- {src}")
                    
                    
question = st.chat_input("Ask a question about your papers")
if question:
    # TODO 13: guard if no papers have been indexed yet
    if st.session_state.chain is None:
        st.warning("Please upload and process at least one PDF in the sidebar first.")
        st.stop()

    # TODO 14: append and display the user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # TODO 15: call the chain inside a spinner
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            cleaned_q = clean_question(question)
            result = st.session_state.chain.invoke({"input": cleaned_q})
            answer = result["answer"]
            docs = result.get("context", [])

        # TODO 16: display the answer and an expander with paper, page, and snippet
        st.markdown(answer)

        sources = []
        for doc in docs:
            paper = Path(doc.metadata.get("source", "Unknown")).name
            page = doc.metadata.get("page", "?")
            if isinstance(page, int):
                page += 1  # PyPDFLoader pages are usually 0-indexed
            clean_text = " ".join(doc.page_content.split())
            snippet = clean_text[:200] + ("..." if len(clean_text) > 200 else "")
            sources.append(f"**{paper}** (p. {page}) — {snippet}")

        if sources:
            with st.expander("Sources"):
                for src in sources:
                    st.markdown(f"- {src}")

    # TODO 17: save the assistant message (answer + sources) to session_state
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )