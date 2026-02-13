"""
Tokenizer Training for AzLlama

Trains a SentencePiece BPE tokenizer optimized for Azerbaijani text.

The tokenizer is trained from a LLaMA-2 base tokenizer using Azerbaijani
Wikipedia and corpus data, producing a vocabulary of 32,000 tokens that
efficiently represents Azerbaijani subwords.

This addresses a key limitation of existing multilingual models, which
tokenize Azerbaijani text character-by-character due to limited exposure
during training.
"""

import argparse

from datasets import load_dataset
from transformers import AutoTokenizer


def get_training_corpus(dataset, batch_size: int = 1000):
    """Yield batches of text from the dataset for tokenizer training."""
    for start_idx in range(0, len(dataset), batch_size):
        samples = dataset[start_idx : start_idx + batch_size]
        yield samples["text"]


def train_tokenizer(
    base_model: str = "meta-llama/Llama-2-7b-hf",
    dataset_name: str = "wikimedia/wikipedia",
    dataset_config: str = "20231101.az",
    vocab_size: int = 32000,
    output_dir: str = "az-llama-tokenizer",
) -> AutoTokenizer:
    """Train a new tokenizer from a base LLaMA tokenizer.

    Args:
        base_model: Base model to derive tokenizer architecture from
        dataset_name: HuggingFace dataset name for training data
        dataset_config: Dataset configuration/subset
        vocab_size: Target vocabulary size
        output_dir: Directory to save the trained tokenizer

    Returns:
        The trained tokenizer
    """
    print(f"Loading base tokenizer from {base_model}...")
    old_tokenizer = AutoTokenizer.from_pretrained(base_model)

    print(f"Loading training data from {dataset_name}/{dataset_config}...")
    raw_datasets = load_dataset(dataset_name, dataset_config)

    print(f"Training tokenizer with vocab_size={vocab_size}...")
    training_corpus = get_training_corpus(raw_datasets["train"])
    tokenizer = old_tokenizer.train_new_from_iterator(training_corpus, vocab_size)

    print(f"Saving tokenizer to {output_dir}...")
    tokenizer.save_pretrained(output_dir)

    return tokenizer


def compare_tokenizers(text: str, tokenizer_az, tokenizer_base):
    """Compare tokenization between Azerbaijani and base tokenizers."""
    az_tokens = tokenizer_az.tokenize(text)
    base_tokens = tokenizer_base.tokenize(text)

    print(f"Text: {text}")
    print(f"  AzLlama tokenizer: {len(az_tokens)} tokens -> {az_tokens}")
    print(f"  Base tokenizer:    {len(base_tokens)} tokens -> {base_tokens}")
    print(f"  Compression ratio: {len(base_tokens)/len(az_tokens):.2f}x")
    print()


def main(args):
    tokenizer = train_tokenizer(
        base_model=args.base_model,
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        vocab_size=args.vocab_size,
        output_dir=args.output_dir,
    )

    # Demonstrate tokenization quality
    test_sentences = [
        "Bakı Azərbaycanın paytaxtı və ən böyük şəhəridir.",
        "Nizami Gəncəvi Azərbaycanın ən böyük şairlərindən biridir.",
        "Azərbaycanın rəsmi dili Azərbaycan dilidir.",
        "Mən Azərbaycanı çox sevirəm.",
    ]

    print("\n--- Tokenization Examples ---\n")
    base_tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    for sent in test_sentences:
        compare_tokenizers(sent, tokenizer, base_tokenizer)

    # Push to hub
    if args.push_to_hub:
        tokenizer.push_to_hub(args.hub_repo)
        print(f"Pushed tokenizer to HuggingFace Hub: {args.hub_repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Azerbaijani tokenizer")
    parser.add_argument(
        "--base-model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help="Base model for tokenizer architecture",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="wikimedia/wikipedia",
        help="Training dataset",
    )
    parser.add_argument(
        "--dataset-config", type=str, default="20231101.az", help="Dataset config"
    )
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--output-dir", type=str, default="az-llama-tokenizer")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument(
        "--hub-repo", type=str, default="eljanmahammadli/azGPT"
    )
    args = parser.parse_args()
    main(args)
