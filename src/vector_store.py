from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from src.ingest import load_papers
from src.chunking import chunk_documents
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os
import time 
from pathlib import Path


load_dotenv()

PERSIST_DIR = "chroma_db"

def get_embeddings():
    model=os.getenv("GEMINI_EMBED_MODEL")
    if not model:
        raise ValueError("model is not added in env")
    
    return GoogleGenerativeAIEmbeddings(model=model)

def build_vectorstore(chunks, batch_size=20, pause=15,persist_dir=PERSIST_DIR):
    vectorstore=Chroma(persist_directory=persist_dir, embedding_function=get_embeddings())
    total=len(chunks)
    for i in range (0,total,batch_size):
        batch=chunks[i:i+batch_size]
        vectorstore.add_documents(batch)
        
        embedded_count=min(i+batch_size,total)
        print(f"embedded {embedded_count}/{total}")
        
        if embedded_count<total:
            time.sleep(pause)
            
    return vectorstore


def load_vectorstore():
    return Chroma(persist_directory=PERSIST_DIR, embedding_function=get_embeddings())


if __name__=="__main__":
    if Path(PERSIST_DIR).exists():
        vectorstore = load_vectorstore()
    else:
        docs=load_papers()
        chunks=chunk_documents(docs)
        vectorstore=build_vectorstore(chunks=chunks)
    """
    test_ques=[
        "what is the main problem  of the paper?",
        "what answer does author propose?",
        "what datase were used in experiment?",
    ]
    
    for query in test_ques:
        print(f"QUERY:{query}")
        result=vectorstore.similarity_search_with_score(query,k=4)
        for rank, (doc, score) in enumerate(result, start=1):
            paper = doc.metadata.get("paper", "unknown")
            page_num = doc.metadata.get("page_number", doc.metadata.get("page", 0) + 1)
            snippet = doc.page_content.replace("\n", " ")
            
            print(f"\n[{rank}] score={score:.4f} | {paper} | page {page_num}")
            print(f"    {snippet}...")
            
       """     
            
            
#Before rebuilding, delete the chroma_db/ folder (Remove-Item -Recurse -Force chroma_db in PowerShell).