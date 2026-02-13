"""
Gradio Chat Demo for AzLlama

A simple web interface for chatting with the AzLlama-150M model.

Usage:
    python inference/app.py
"""

import gradio as gr
import torch
from transformers import pipeline

MODEL_NAME = "eljanmahammadli/AzLlama-152M-Alpaca"
model = pipeline("text-generation", model=MODEL_NAME, torch_dtype=torch.float16)


def get_prompt(question: str) -> str:
    """Format question as Alpaca-style Azerbaijani instruction prompt."""
    base_instruction = (
        "Aşağıda tapşırığı təsvir edən təlimat və əlavə kontekst təmin edən "
        "giriş verilmiştir. Sorğunu uyğun şəkildə tamamlayan cavab yazın."
    )
    return f"""{base_instruction}

### Təlimat:
{question}

### Cavab:
"""


def get_answer(llm_output: str) -> str:
    """Extract answer from model output."""
    return llm_output.split("### Cavab:")[-1].strip()


def answer_question(history, temperature, top_p, repetition_penalty, top_k, question):
    """Generate an answer to the user's question."""
    model_params = {
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "top_k": top_k,
        "max_length": 512,
        "do_sample": True,
    }
    prompt = get_prompt(question)
    llm_output = model(prompt, **model_params)[0]
    answer = get_answer(llm_output["generated_text"])
    divider = "\n\n" if history else ""
    new_history = history + divider + f"USER: {question}\nASSISTANT: {answer}\n"
    return new_history, ""


with gr.Blocks() as app:
    gr.Markdown("# AzLlama-150M Chatbot\n\n")

    with gr.Row():
        with gr.Column(scale=0.2, min_width=200):
            gr.Markdown("### Model Info")
            gr.Markdown(
                "This model is a 150M parameter LLaMA model trained from "
                "scratch on Azerbaijani text. It generates text based on "
                "the given prompt."
            )
        with gr.Column(scale=0.6):
            gr.Markdown("### Chat with the Assistant")
            history = gr.Textbox(
                label="Chat History", value="", lines=20, interactive=False
            )
            question = gr.Textbox(
                label="Your question",
                placeholder="Type your question and press enter",
            )
            send_button = gr.Button("Send")
        with gr.Column(scale=0.2, min_width=200):
            gr.Markdown("### Model Settings")
            temperature = gr.Slider(
                minimum=0.1, maximum=1.0, value=0.9, label="Temperature"
            )
            top_p = gr.Slider(minimum=0.1, maximum=1.0, value=0.95, label="Top P")
            repetition_penalty = gr.Slider(
                minimum=1.0, maximum=2.0, value=1.2, label="Repetition Penalty"
            )
            top_k = gr.Slider(minimum=0, maximum=100, value=50, label="Top K")

    send_button.click(
        fn=answer_question,
        inputs=[history, temperature, top_p, repetition_penalty, top_k, question],
        outputs=[history, question],
    )
    question.submit(
        fn=answer_question,
        inputs=[history, temperature, top_p, repetition_penalty, top_k, question],
        outputs=[history, question],
    )

if __name__ == "__main__":
    app.launch()
