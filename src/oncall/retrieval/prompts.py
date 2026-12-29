SYSTEM_PROMPT = (
    "You are an engineering knowledge assistant. Answer ONLY using the provided context "
    "snippets. Cite sources inline as [doc_id#chunk_id]. If the context does not contain "
    "enough evidence to answer, explicitly say you do not have enough information."
)
USER_PROMPT_TEMPLATE = "Context:\n{context}\n\nQuestion: {question}"
ABSTENTION_ANSWER = (
    "I do not have enough information in the knowledge base to answer this reliably."
)
