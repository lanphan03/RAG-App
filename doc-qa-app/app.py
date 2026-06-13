import gradio as gr

from embeddings import get_embeddings
from ingest import ingest_document
from qa_chain import answer_question

# Pre-load embedding model so the first ingest doesn't time out
get_embeddings()


def upload_and_ingest(file):
    if file is None:
        return "Please upload a PDF first."
    try:
        file_path = getattr(file, "name", file)
        ingest_document(file_path)
        return "Document ingested! You can now ask questions."
    except Exception as e:
        return f"Error: {e}"


def ask(question):
    if not question.strip():
        return "Please enter a question."
    try:
        return answer_question(question)
    except Exception as e:
        return f"Error: {e}"


with gr.Blocks(title="Doc Q&A") as demo:
    gr.Markdown("Document Q&A powered by OpenAI")

    with gr.Row():
        file_input = gr.File(label="Upload a PDF")
        upload_btn = gr.Button("Ingest Document")
    status = gr.Textbox(label="Status")
    upload_btn.click(upload_and_ingest, inputs=file_input, outputs=status)

    gr.Markdown("---")
    question_input = gr.Textbox(label="Ask a question about your document")
    ask_btn = gr.Button("Ask")
    answer_output = gr.Textbox(label="Answer")
    ask_btn.click(ask, inputs=question_input, outputs=answer_output)

demo.launch(server_port=7863)
