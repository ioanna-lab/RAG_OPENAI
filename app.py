"""
Gradio UI for the Cloud Architecture RAG System
Wraps the core pipeline from rag_openai_native.py
"""

import gradio as gr
from rag_openai_native import initialize_rag, rag_query

# ---------------------------------------------------------------------------
# WHY initialize outside the function: the vector store loads once when the
# app starts. If we initialized inside the query function, we'd reload it on
# every single question — slow and wasteful.
# ---------------------------------------------------------------------------
PDF_PATH = "Software_Architecture_-_Lesson_11_Deck_-_Cloud.pdf"
STORE_PATH = "vector_store.json"

print("Initializing RAG system...")
store = initialize_rag(PDF_PATH, STORE_PATH)
print("RAG system ready.")


def answer_question(query: str, num_sources: int) -> tuple[str, str]:
    """
    Called by Gradio on every user query.

    Returns two strings:
    - answer text (shown in the main output box)
    - sources text (shown in the collapsible sources panel)

    WHY return two outputs: keeping the answer and the sources separate
    lets the UI present them cleanly without the user having to parse
    a mixed block of text.
    """
    if not query.strip():
        return "Please enter a question.", ""

    result = rag_query(query, store, k=int(num_sources))

    # Format the sources panel
    sources_lines = []
    for i, src in enumerate(result["sources"], 1):
        slide = src.get("slide", "?")
        score = src.get("similarity_score", 0)
        preview = src["text"].replace("\n", " ").strip()
        sources_lines.append(
            f"**Source {i} | Slide {slide} | Relevance: {score:.2%}**\n\n{preview}\n"
        )

    sources_text = "\n---\n\n".join(sources_lines)
    sources_text += f"\n\n*Tokens used: {result['tokens_used']}*"

    return result["answer"], sources_text


# ---------------------------------------------------------------------------
# WHY Gradio Blocks over Interface: Blocks gives us layout control.
# We can arrange components in rows/columns, add accordions, and
# group related UI elements — not possible with the simpler Interface API.
# ---------------------------------------------------------------------------
with gr.Blocks(
    title="Cloud Architecture RAG",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown("""
    # ☁️ Cloud Architecture Q&A
    ### Ask questions about Lesson 11: Cloud, SaaS, and Web Architecture
    Powered by OpenAI embeddings + GPT-4o-mini via RAG
    """)

    with gr.Row():
        with gr.Column(scale=3):
            query_input = gr.Textbox(
                label="Your Question",
                placeholder="e.g. What are the 6 Rs of cloud migration?",
                lines=2,
            )
        with gr.Column(scale=1):
            num_sources = gr.Slider(
                label="Number of sources to retrieve",
                minimum=1,
                maximum=8,
                value=4,
                step=1,
                # WHY expose this: k is a real hyperparameter. Too low and
                # you miss context. Too high and you dilute the signal with
                # weakly-relevant chunks. Letting the user tune it teaches
                # them how RAG retrieval actually works.
            )

    submit_btn = gr.Button("Ask", variant="primary")

    answer_output = gr.Textbox(
        label="Answer",
        lines=6,
        interactive=False,
    )

    with gr.Accordion("Retrieved Sources", open=False):
        # WHY accordion: sources are useful for debugging and transparency,
        # but most users just want the answer. Hiding sources by default
        # keeps the UI clean while keeping the information accessible.
        sources_output = gr.Markdown()

    gr.Markdown("---")
    gr.Markdown("**Example questions to try:**")

    example_questions = [
        ["What are the five characteristics of cloud computing?", 4],
        ["What is the difference between IaaS, PaaS, and SaaS?", 4],
        ["What are the 6 Rs of cloud migration?", 4],
        ["What is the API Gateway pattern and what problem does it solve?", 4],
        ["What are the pros and cons of serverless computing?", 4],
        ["When would you use a hybrid cloud?", 3],
        ["What are common cloud migration pitfalls?", 5],
    ]

    gr.Examples(
        examples=example_questions,
        inputs=[query_input, num_sources],
        label="Click to load an example",
    )

    # Wire up the button and Enter key
    submit_btn.click(
        fn=answer_question,
        inputs=[query_input, num_sources],
        outputs=[answer_output, sources_output],
    )
    query_input.submit(
        fn=answer_question,
        inputs=[query_input, num_sources],
        outputs=[answer_output, sources_output],
    )


if __name__ == "__main__":
    # WHY share=False: in production you'd set share=True to get a public
    # Gradio link, but locally False keeps it on localhost only.
    demo.launch(share=False)
