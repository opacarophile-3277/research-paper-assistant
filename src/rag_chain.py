from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableSequence
from src.llm import get_llm
from src.retriever import get_reranking_retriever



SYSTEM_PROMPT="""
You are a research assistant answering questions about academic papers.

Follow these rules strictly:
1. Answer ONLY from the provided context. Do not use outside knowledge or fill in gaps.
2. Cite every factual claim inline as [paper, p. N] using the exact paper and page labels given in the context.
3. If the provided context does not contain the answer, state that plainly (e.g., "The provided context does not contain enough information to answer this.") and do not guess.
4. If papers disagree or report conflicting results, explicitly state what each paper says and cite each one.
5. Keep your answer concise and directly focused on the question.
"""

def format_context(docs):
    blocks=[]
    for doc in docs:
        paper=doc.metadata.get("paper","unknown")
        page=doc.metadata.get("page_number",doc.metadata.get("page",0)+1)
        text=doc.page_content.strip()
        blocks.append(f"[{paper},p.{page}] \n{text}")
        
    return "\n\n".join(blocks)

def build_chain(paper=None,vectorstore=None):
    retriever=get_reranking_retriever(paper=paper,vectorstore=vectorstore)
    
    prompt=ChatPromptTemplate.from_messages([
        ("system",SYSTEM_PROMPT),
        ("human","context: \n {context} \n\n question: \n {question}")
    ])
    
    parallel_chain=RunnableParallel({
        'docs':retriever ,  #|format_context,
        'question':RunnablePassthrough(),
    })
    generation_chain=(
        RunnablePassthrough.assign(context=lambda x: format_context(x['docs']))
        |prompt
        |get_llm(temperature=0.2)
        |StrOutputParser()
    )
    
    #chain=parallel_chain|prompt|get_llm(temperature=0.2)|StrOutputParser()
    chain=parallel_chain.assign(answer=generation_chain)
    return chain

def answer_with_sources(question, paper=None):
    retriever=get_reranking_retriever(paper=paper)
    docs=retriever.invoke(question)
    
    prompt=ChatPromptTemplate.from_messages([
        ("system",SYSTEM_PROMPT),
        ("human","context: \n {context} \n\n question: \n {question}")
    ])
    
    generation_chain=prompt|get_llm(temperature=0.2)|StrOutputParser()
    
    answer=generation_chain.invoke({
        'context':format_context(docs),
        'question':question,
    })
    
    return {'answer':answer,'sources':docs}

if __name__=="__main__":
    test_ques=[
            "what is the main problem  of the paper?",
            "what answer does author propose?",
            "what datase were used in experiment?",
            "who invented the aircraft",
        ]
    
    for q in test_ques:
        print(f"==={q}===")
        result=answer_with_sources(q)
        print("\n answer:")
        print(result["answer"])
        
        sources=[
            (
                doc.metadata.get("paper", "unknown"),
                doc.metadata.get("page_number", doc.metadata.get("page", 0) + 1),
            )for doc in result["sources"]
            
        ]
        print("\nsources:",sources)
        
    
    