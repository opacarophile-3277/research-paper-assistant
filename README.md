Research Paper Assistant

Upload research papers (PDFs), ask questions in plain English, and get answers based only on those papers, with the paper name and page number for every claim.

Live demo: https://research-paper-assistant-vxi4kikd9vqehonemzqyjs.streamlit.app/


How it work:
PDFs -> Parse -> Chunk -> Embed -> Vector DB (Chroma)
                                        |
User question -> Embed -> Retrieve top candidates -> Rerank -> LLM + context -> Answer + citations

Project structure:
app.py              Streamlit interface
src/
  llm.py            Chat model setup (single place to swap models)
  ingest.py         PDF loading with paper/page metadata
  chunking.py       Text splitting
  vectorstore.py    Embeddings and Chroma store (batched, per session)
  retriever.py      Vector retriever and cross-encoder reranker
  rag_chain.py      Prompt and LangChain chain returning answer + sources
eval/
  testset.json      Hand-written questions with reference answers and pages
  run_eval.py       Retrieval and answer evaluation