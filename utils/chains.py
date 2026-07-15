from langchain_core.output_parsers import StrOutputParser

def _run(llm,prompt,text):
    return (prompt|llm|StrOutputParser()).invoke({"text":text})

summarize=_run
sentiment=_run
keywords=_run
entities=_run

def answer_question(vector_store,llm,question):
    docs=vector_store.similarity_search(question,k=4)
    context="\n\n".join(d.page_content for d in docs)
    return llm.invoke(f"Context:\n{context}\n\nQuestion:{question}").content