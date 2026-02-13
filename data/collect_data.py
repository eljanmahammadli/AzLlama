"""
Data Collection Pipeline for AzLlama

Collects and merges Azerbaijani text from multiple sources:
- CulturaX (includes OSCAR and mC4)
- Wikipedia (Azerbaijani)
- AzCorpus

The pipeline:
1. Loads datasets from HuggingFace
2. Merges and deduplicates sources
3. Performs language detection to filter non-Azerbaijani text
4. Extracts domain information for analysis
5. Saves the cleaned corpus
"""

import argparse
import re

import pandas as pd
import pycld2 as cld2
import tldextract
from datasets import load_dataset
from tqdm import tqdm

tqdm.pandas()


def detect_language(text: str) -> tuple:
    """Detect language using pycld2."""
    try:
        det = cld2.detect(text)
        is_reliable = det[0]
        lang = det[2][0][1]
        perc = det[2][0][2]
        return is_reliable, lang, perc
    except Exception:
        return "pycld2_error", "pycld2_error", "pycld2_error"


def remove_invalid_utf8(text: str) -> str:
    """Remove invalid UTF-8 characters while preserving Azerbaijani-specific ones."""
    pattern = re.compile(r"(?![ƏəİIıÖöÜüĞğÇçŞş])([^\x00-\x7F]+)")
    return pattern.sub("", text)


def load_culturax(language: str = "az") -> pd.DataFrame:
    """Load CulturaX dataset for specified language."""
    print("Loading CulturaX dataset...")
    df = load_dataset("uonlp/CulturaX", language)["train"].to_pandas()
    # Remove Wikipedia entries (we load those separately)
    df = df[~df["url"].str.contains("wikipedia", na=False)]
    df.drop(columns=["timestamp"], axis=1, inplace=True, errors="ignore")
    return df


def load_wikipedia(language: str = "az", date: str = "20231101") -> pd.DataFrame:
    """Load Wikipedia dataset for specified language."""
    print("Loading Wikipedia dataset...")
    wiki = load_dataset("wikimedia/wikipedia", f"{date}.{language}")["train"].to_pandas()
    wiki.drop(columns=["id", "title"], axis=1, inplace=True, errors="ignore")
    wiki["source"] = "wiki"
    return wiki


def load_azcorpus() -> pd.DataFrame:
    """Load AzCorpus dataset from HuggingFace."""
    print("Loading AzCorpus dataset...")
    dataset = load_dataset("azcorpus/azcorpus_v0")
    df = dataset["train"].to_pandas()
    df = df[["text", "source"]]
    return df


def extract_domains(df: pd.DataFrame) -> pd.DataFrame:
    """Extract domain names from URLs."""
    if "url" in df.columns:
        print("Extracting domains...")
        df["domain"] = df["url"].progress_apply(
            lambda x: tldextract.extract(x).domain if pd.notna(x) else ""
        )
    return df


def filter_by_language(df: pd.DataFrame, target_lang: str = "az") -> pd.DataFrame:
    """Filter documents by detected language."""
    print("Detecting languages...")
    df[["is_reliable", "lang", "perc"]] = df["text"].progress_apply(
        detect_language
    ).apply(pd.Series)

    # Handle UTF-8 errors
    utf_errors = df[df["lang"] == "pycld2_error"].copy()
    df = df[df["lang"] != "pycld2_error"]

    if len(utf_errors) > 0:
        print(f"Fixing {len(utf_errors)} documents with UTF-8 errors...")
        utf_errors["text"] = utf_errors["text"].apply(remove_invalid_utf8)
        utf_errors.drop(columns=["is_reliable", "lang", "perc"], axis=1, inplace=True)
        utf_errors[["is_reliable", "lang", "perc"]] = utf_errors["text"].apply(
            detect_language
        ).apply(pd.Series)
        df = pd.concat(objs=[df, utf_errors], axis=0)

    # Filter for target language
    df = df[df["lang"] == target_lang]
    print(f"Kept {len(df)} documents in '{target_lang}'")
    return df


def main(args):
    # Load datasets
    culturax = load_culturax()
    wikipedia = load_wikipedia()

    # Merge CulturaX and Wikipedia
    print("Merging datasets...")
    corpus = pd.concat(objs=[culturax, wikipedia], axis=0)
    print(f"Combined corpus: {len(corpus)} documents")
    print(f"Source distribution:\n{corpus['source'].value_counts()}")

    # Extract domains
    corpus = extract_domains(corpus)

    # Filter by language
    corpus = filter_by_language(corpus, target_lang="az")

    # Optionally load and merge AzCorpus
    if args.include_azcorpus:
        azcorpus = load_azcorpus()
        corpus = pd.concat(
            [corpus[["text", "source"]], azcorpus], axis=0, ignore_index=True
        )
        print(f"After adding AzCorpus: {len(corpus)} documents")

    # Save
    output_path = args.output
    print(f"Saving corpus to {output_path}...")
    corpus.to_parquet(output_path, index=False)
    print(f"Done! Final corpus: {len(corpus)} documents")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect Azerbaijani text corpus")
    parser.add_argument(
        "--output",
        type=str,
        default="corpus.parquet",
        help="Output path for the collected corpus",
    )
    parser.add_argument(
        "--include-azcorpus",
        action="store_true",
        help="Include AzCorpus dataset",
    )
    args = parser.parse_args()
    main(args)
