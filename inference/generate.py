"""
Text Generation with AzLlama

Generate Azerbaijani text using the pre-trained or instruction-tuned AzLlama model.

Usage:
    # Basic generation
    python inference/generate.py --prompt "Azərbaycanın paytaxtı"

    # Instruction-following (with Alpaca-tuned model)
    python inference/generate.py \
        --prompt "Sağlam qalmağın yolları nələrdir?" \
        --model eljanmahammadli/AzLlama-152M-Alpaca \
        --mode instruct

    # Interactive mode
    python inference/generate.py --interactive
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_name: str, device: str = "auto"):
    """Load model and tokenizer from HuggingFace."""
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=device,
    )
    return model, tokenizer


def format_instruct_prompt(question: str) -> str:
    """Format a question as an Alpaca-style Azerbaijani instruction prompt."""
    base_instruction = (
        "Aşağıda tapşırığı təsvir edən təlimat və əlavə kontekst təmin edən "
        "giriş verilmiştir. Sorğunu uyğun şəkildə tamamlayan cavab yazın."
    )
    return f"""{base_instruction}

### Təlimat:
{question}

### Cavab:
"""


def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 50,
    repetition_penalty: float = 1.2,
    do_sample: bool = True,
) -> str:
    """Generate text from a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    tokens = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
    )
    output = tokenizer.decode(tokens[0], skip_special_tokens=True)

    # Remove the input prompt from output
    if output.startswith(prompt):
        output = output[len(prompt):]

    return output.strip()


def interactive_mode(model, tokenizer, mode: str, **gen_kwargs):
    """Run interactive text generation loop."""
    print("\n--- AzLlama Interactive Mode ---")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input(">>> ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        if mode == "instruct":
            prompt = format_instruct_prompt(user_input)
        else:
            prompt = user_input

        response = generate(model, tokenizer, prompt, **gen_kwargs)

        if mode == "instruct" and "### Cavab:" in response:
            response = response.split("### Cavab:")[-1].strip()

        print(f"\n{response}\n")


def main(args):
    model, tokenizer = load_model(args.model)

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "do_sample": args.temperature > 0,
    }

    if args.interactive:
        interactive_mode(model, tokenizer, args.mode, **gen_kwargs)
    else:
        if args.mode == "instruct":
            prompt = format_instruct_prompt(args.prompt)
        else:
            prompt = args.prompt

        response = generate(model, tokenizer, prompt, **gen_kwargs)
        print(response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text with AzLlama")
    parser.add_argument(
        "--model",
        type=str,
        default="eljanmahammadli/AzLlama-152M-Alpaca",
        help="HuggingFace model name or path",
    )
    parser.add_argument("--prompt", type=str, default="Azərbaycanın paytaxtı")
    parser.add_argument(
        "--mode",
        type=str,
        default="instruct",
        choices=["base", "instruct"],
        help="Generation mode: base (completion) or instruct (Q&A)",
    )
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    args = parser.parse_args()
    main(args)
