from src.vector_store import get_embeddings

embedding=get_embeddings()

result=embedding.embed_query("what is the \n problem discussed in the paper?")
print(result)