from langchain_community.vectorstores import FAISS

def create_vector_store(chunks, embedding):
    return FAISS.from_documents(chunks, embedding)