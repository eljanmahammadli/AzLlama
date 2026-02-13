"""
Tokenizer Comparison for AzLlama

Compares tokenization efficiency between:
- AzLlama's custom Azerbaijani tokenizer
- LLaMA-2 (base)
- Mistral
- Gemma
- mBERT

Demonstrates that multilingual tokenizers treat Azerbaijani text as
character-level tokens, while the AzLlama tokenizer produces meaningful
subwords, resulting in significantly better compression ratios.

Usage:
    python evaluation/compare_tokenizers.py
"""

from transformers import AutoTokenizer

# Test sentences in Azerbaijani
TEST_SENTENCES = [
    "Bakı Azərbaycanın paytaxtı və ən böyük şəhəridir.",
    "Salam mənim adım Elcandır və mən Azərbaycandanam. Mən maşın öyrənməsi mühəndisiyəm",
    "Nizami Gəncəvi Azərbaycanın ən böyük şairlərindən biridir.",
    "Azərbaycanın rəsmi dili Azərbaycan dilidir.",
    "İlham Əliyev 24 dekabr 1961-ci ildə anadan olub.",
    "Mən Azərbaycanı çox sevirəm.",
]

TOKENIZERS = {
    "AzLlama": "eljanmahammadli/AzLlama-152M-Alpaca",
    "LLaMA-2-7B": "meta-llama/Llama-2-7b-hf",
    "Gemma-2B": "google/gemma-2b",
    "Mistral-7B": "mistralai/Mistral-7B-v0.1",
}


def compare_tokenizers():
    """Compare tokenization efficiency across models."""
    tokenizers = {}
    for name, model_id in TOKENIZERS.items():
        try:
            tokenizers[name] = AutoTokenizer.from_pretrained(model_id)
            print(f"Loaded {name} tokenizer")
        except Exception as e:
            print(f"Warning: Could not load {name} tokenizer: {e}")

    if not tokenizers:
        print("No tokenizers loaded. Make sure you are logged in to HuggingFace.")
        return

    print("\n" + "=" * 80)
    print("TOKENIZER COMPARISON FOR AZERBAIJANI TEXT")
    print("=" * 80)

    # Per-sentence comparison
    for sent in TEST_SENTENCES:
        word_count = len(sent.split())
        print(f"\n--- Text ({word_count} words): {sent[:80]}...")

        for name, tokenizer in tokenizers.items():
            tokens = tokenizer.tokenize(sent)
            print(f"  {name:15s}: {len(tokens):3d} tokens | {tokens[:8]}...")

    # Aggregate statistics
    print("\n" + "=" * 80)
    print("AGGREGATE STATISTICS")
    print("=" * 80)
    print(f"{'Tokenizer':15s} | {'Avg Tokens':>10s} | {'Compression':>11s}")
    print("-" * 42)

    all_text = " ".join(TEST_SENTENCES)
    word_count = len(all_text.split())

    baseline_tokens = None
    for name, tokenizer in tokenizers.items():
        tokens = tokenizer.tokenize(all_text)
        avg = len(tokens) / len(TEST_SENTENCES)
        ratio = len(tokens) / word_count

        if baseline_tokens is None:
            baseline_tokens = len(tokens)

        print(f"{name:15s} | {avg:10.1f} | {ratio:10.2f}x")

    print(f"\n(Total words in test set: {word_count})")


if __name__ == "__main__":
    compare_tokenizers()
