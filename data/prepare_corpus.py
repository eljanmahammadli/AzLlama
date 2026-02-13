"""
Corpus Preparation Pipeline for AzLlama

Prepares the filtered corpus for model training:
1. Reads text files from a directory
2. Cleans and normalizes text
3. Chunks text into manageable segments
4. Performs SimHash-based deduplication
5. Saves as parquet and optionally uploads to HuggingFace Hub
"""

import argparse
import os
import re

import nltk
import pandas as pd
from tqdm import tqdm

nltk.download("punkt", quiet=True)


def read_file(file_path: str) -> str:
    """Read a text file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def clean_text(text: str) -> str:
    """Normalize whitespace in text."""
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, max_words: int = 512, overlap: int = 1) -> list:
    """Split text into chunks of approximately max_words words.

    Args:
        text: Input text
        max_words: Maximum words per chunk
        overlap: Number of sentences to overlap between chunks

    Returns:
        List of text chunks
    """
    sentences = nltk.sent_tokenize(text)
    current_count = 0
    current_text = []
    chunks = []

    for sentence in sentences:
        words = nltk.word_tokenize(sentence)
        if current_count + len(words) > max_words and current_text:
            chunks.append(" ".join(current_text))
            current_text = current_text[-overlap:]
            current_count = sum(len(nltk.word_tokenize(s)) for s in current_text)
        current_text.append(sentence)
        current_count += len(words)

    if current_text:
        chunks.append(" ".join(current_text))

    return chunks


def process_directory(directory_path: str, chunk_size: int = 512, overlap: int = 1):
    """Process all text files in a directory into chunks.

    Args:
        directory_path: Path to directory containing .txt files
        chunk_size: Maximum words per chunk
        overlap: Sentence overlap between chunks

    Returns:
        Dictionary mapping filenames to their chunks
    """
    file_chunks = {}
    txt_files = [f for f in os.listdir(directory_path) if f.endswith(".txt")]

    for filename in tqdm(txt_files, desc="Processing files"):
        file_path = os.path.join(directory_path, filename)
        text = read_file(file_path)
        cleaned_text = clean_text(text)
        chunks = chunk_text(cleaned_text, chunk_size, overlap)
        file_chunks[filename] = chunks

    return file_chunks


def chunks_to_dataframe(file_chunks: dict) -> pd.DataFrame:
    """Convert file chunks dictionary to a DataFrame."""
    data = [
        (key.replace(".txt", ""), value)
        for key, values in file_chunks.items()
        for value in values
    ]
    df = pd.DataFrame(data, columns=["source", "text"])
    return df[["text", "source"]]


def deduplicate_simhash(df: pd.DataFrame, threshold: int = 10) -> pd.DataFrame:
    """Remove near-duplicate documents using SimHash.

    Args:
        df: DataFrame with 'text' column
        threshold: Maximum Hamming distance to consider as duplicate

    Returns:
        Deduplicated DataFrame
    """
    try:
        from simhash import Simhash
    except ImportError:
        print("Warning: simhash not installed, skipping deduplication")
        return df

    print("Computing SimHash for deduplication...")
    hashes = []
    for text in tqdm(df["text"], desc="Computing hashes"):
        features = text.lower().split()
        hashes.append(Simhash(features))

    # Find duplicates
    duplicates = set()
    for i in tqdm(range(len(hashes)), desc="Finding duplicates"):
        if i in duplicates:
            continue
        for j in range(i + 1, len(hashes)):
            if j in duplicates:
                continue
            if hashes[i].distance(hashes[j]) < threshold:
                duplicates.add(j)

    print(f"Found {len(duplicates)} duplicates out of {len(df)} documents")
    mask = [i not in duplicates for i in range(len(df))]
    return df[mask].reset_index(drop=True)


def create_train_val_split(
    df: pd.DataFrame, val_ratio: float = 0.1, seed: int = 42
) -> tuple:
    """Split dataframe into train and validation sets."""
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    split_idx = int((1 - val_ratio) * len(df))
    return df[:split_idx], df[split_idx:]


def main(args):
    if args.input_dir:
        # Process text files from directory
        file_chunks = process_directory(
            args.input_dir, chunk_size=args.chunk_size, overlap=args.overlap
        )
        df = chunks_to_dataframe(file_chunks)
    elif args.input_parquet:
        df = pd.read_parquet(args.input_parquet)
    else:
        raise ValueError("Must specify either --input-dir or --input-parquet")

    print(f"Total documents: {len(df)}")

    # Deduplicate
    if args.deduplicate:
        df = deduplicate_simhash(df, threshold=args.dedup_threshold)
        print(f"After deduplication: {len(df)}")

    # Split
    train_df, val_df = create_train_val_split(df, val_ratio=args.val_ratio)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # Save
    train_df.to_parquet(args.output_train, index=False)
    val_df.to_parquet(args.output_val, index=False)
    print(f"Saved to {args.output_train} and {args.output_val}")

    # Upload to HuggingFace Hub
    if args.push_to_hub:
        from datasets import Dataset, DatasetDict

        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df)
        dataset = DatasetDict({"train": train_dataset, "val": val_dataset})
        dataset.push_to_hub(args.hub_repo)
        print(f"Pushed to HuggingFace Hub: {args.hub_repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare corpus for training")
    parser.add_argument("--input-dir", type=str, help="Directory with .txt files")
    parser.add_argument("--input-parquet", type=str, help="Input parquet file")
    parser.add_argument("--output-train", type=str, default="train.parquet")
    parser.add_argument("--output-val", type=str, default="val.parquet")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=1)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--dedup-threshold", type=int, default=10)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-repo", type=str, default="eljanmahammadli/azllama-corpus")
    args = parser.parse_args()
    main(args)
