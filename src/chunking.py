from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.ingest import load_papers

def chunk_documents(docs,chunk_size=1500,chunk_overlap=200):
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        
    )
    chunks= splitter.split_documents(docs)
    
    return chunks 

if __name__=="__main__":
    docs=load_papers()
    chunks=chunk_documents(docs)
    
    print(f"total chunks: {len(chunks)}")
    print(f"total pages: {len(docs)}")
    
    avg_length=sum(len(chunk.page_content) for chunk in chunks)/len(chunks)
    print(f"avg length of chunk : {avg_length:.1f}")
    
    
    print("\nSample chunk metadata:")
    print(chunks[0].metadata)