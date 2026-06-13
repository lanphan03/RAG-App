from llm import get_openai_llm
from vectorstore import get_vectorstore


def answer_question(question: str) -> str:
    vectorstore = get_vectorstore()

    if vectorstore._collection.count() == 0:
        return "No document has been ingested yet. Please upload and ingest a PDF first."

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""You are a helpful assistant. Answer the question using only the context below.
If the context contains relevant information, give a clear and specific answer.
Only say "I don't know." if the context has no relevant information at all.

Context:
{context}

Question: {question}

Answer:"""

    llm = get_openai_llm()
    response = llm.invoke(prompt)
    return response.content.strip()
