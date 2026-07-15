def docs_to_text(docs):
    return "\n\n".join(d.page_content for d in docs)