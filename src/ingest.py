from pathlib import Path
from langchain_community.document_loaders import PyPDFDirectoryLoader,PyPDFLoader


def load_papers(folder='data/papers'):
    docs=[]
    pdf_paths = sorted(Path(folder).glob("*.pdf"))
    
    for pdf_path in pdf_paths:
        loader=PyPDFLoader(str(pdf_path))
        pages=loader.load()
        
        for page in pages:
            page.metadata["paper"]=pdf_path.name
            page.metadata["page_number"]=page.metadata.get("page",0)+1
        docs.extend(pages)
        
    return docs
    
if __name__ == "__main__":
    docs=load_papers()
    
    if not docs:
        print("no pdf found in data/papaer")
        raise SystemExit(1)
    
    papers={doc.metadata["paper"] for doc in docs}
    print(f"Number of PDFs: {len(papers)}")
    print(f"Total pages: {len(docs)}")
    
    print("\nfirst doc metadata:")
    print(docs[0].metadata)
    
    