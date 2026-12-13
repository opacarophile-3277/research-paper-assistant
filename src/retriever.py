from src.vector_store import load_vectorstore
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from src.ingest import load_papers
from src.vector_store import PERSIST_DIR, build_vectorstore, load_vectorstore

RERANK_MODEL="BAAI/bge-reranker-base" 

def get_base_retriever(k=15, search_type="similarity",paper=None,vectorstore=None):
    if vectorstore is None:
        vectorstore=load_vectorstore()
    search_kwargs = {"k": k}
    if paper:
        search_kwargs["filter"] = {"paper": paper}

    return vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )
    
def get_reranking_retriever(k_candidates=15, top_n=4, paper=None,vectorstore=None):
    base = get_base_retriever(k=k_candidates, paper=paper,vectorstore=vectorstore)
    
    cross_encoder=HuggingFaceCrossEncoder(model_name=RERANK_MODEL)
    compressor=CrossEncoderReranker(model=cross_encoder,top_n=top_n)
    return ContextualCompressionRetriever(base_compressor=compressor,    base_retriever=base)


def show(docs,label):
    print(f"\n--- {label} ---")
    for rank, doc in enumerate(docs, start=1):
        paper = doc.metadata.get("paper", "unknown")
        page_num = doc.metadata.get("page_number", doc.metadata.get("page", 0) + 1)
        snippet = doc.page_content[:150].replace("\n", " ")
        print(f"[{rank}] {paper} | p.{page_num} | {snippet}...")
    
    
if __name__=="__main__":
    questions=[
        "what is the main problem  of the paper?",
        "what answer does author propose?",
        "what datase were used in experiment?",
    ]
    base=get_base_retriever(k=4)
    reranked=get_reranking_retriever()
    
    for q in questions:
        print(f"==={q}===")
        base_docs = base.invoke(q)
        show(base_docs, "Base vector retriever")

        reranked_docs = reranked.invoke(q)
        show(reranked_docs, "Reranking retriever")