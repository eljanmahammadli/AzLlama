"""
Evaluation Script for AzLlama

Computes evaluation metrics comparing model responses against reference
outputs (GPT-4). Metrics include:

1. BERTScore (Contextual Alignment) - Precision, Recall, F1
2. Semantic Similarity - Sentence-level cosine similarity
3. CHRF (Character n-gram F-score)
4. BLEU, ROUGE-L, METEOR (traditional NLG metrics)

Usage:
    python evaluation/evaluate.py --responses responses.csv --reference gpt4
"""

import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm


def compute_bertscore(predictions: list, references: list, model_type: str = "bert-base-multilingual-cased"):
    """Compute BERTScore (Precision, Recall, F1).

    Uses multilingual BERT for cross-lingual semantic similarity.
    """
    from bert_score import score

    P, R, F1 = score(
        predictions, references, model_type=model_type, lang="az", verbose=True
    )
    return {
        "precision": P.mean().item(),
        "recall": R.mean().item(),
        "f1": F1.mean().item(),
    }


def compute_chrf(predictions: list, references: list):
    """Compute Character n-gram F-score (CHRF)."""
    try:
        import sacrebleu
    except ImportError:
        from datasets import load_metric
        chrf_metric = load_metric("chrf", trust_remote_code=True)
        result = chrf_metric.compute(predictions=predictions, references=[[r] for r in references])
        return result["score"]

    chrf = sacrebleu.corpus_chrf(predictions, [references])
    return chrf.score


def compute_bleu_rouge_meteor(
    predictions: list, references: list, tokenizer=None
):
    """Compute BLEU, ROUGE-L, and METEOR scores."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from rouge import Rouge

    rouge = Rouge()
    bleu_scores = []
    rouge_scores = []

    for pred, ref in zip(predictions, references):
        if tokenizer:
            pred_tokens = tokenizer.tokenize(pred)
            ref_tokens = tokenizer.tokenize(ref)
        else:
            pred_tokens = pred.split()
            ref_tokens = ref.split()

        # BLEU (1-gram with smoothing)
        bleu = sentence_bleu(
            [ref_tokens],
            pred_tokens,
            weights=(1.0, 0, 0, 0),
            smoothing_function=SmoothingFunction().method1,
        )
        bleu_scores.append(bleu)

        # ROUGE-L
        try:
            rouge_score = rouge.get_scores(
                " ".join(pred_tokens), " ".join(ref_tokens)
            )
            rouge_scores.append(rouge_score[0]["rouge-l"]["f"])
        except ValueError:
            rouge_scores.append(0.0)

    return {
        "bleu": np.mean(bleu_scores),
        "rouge_l": np.mean(rouge_scores),
    }


def compute_semantic_similarity(predictions: list, references: list):
    """Compute sentence-level semantic similarity using sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError:
        print("Warning: sentence-transformers not installed, skipping semantic similarity")
        return 0.0

    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    pred_embeddings = model.encode(predictions, show_progress_bar=True)
    ref_embeddings = model.encode(references, show_progress_bar=True)

    similarities = []
    for pred_emb, ref_emb in zip(pred_embeddings, ref_embeddings):
        sim = util.cos_sim(pred_emb, ref_emb).item()
        similarities.append(sim)

    return np.mean(similarities)


def evaluate_model(
    model_predictions: list,
    references: list,
    model_name: str,
    tokenizer=None,
):
    """Run all evaluation metrics for a single model."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")

    results = {"model": model_name}

    # BERTScore
    print("Computing BERTScore...")
    bert_scores = compute_bertscore(model_predictions, references)
    results["bertscore_precision"] = bert_scores["precision"]
    results["bertscore_recall"] = bert_scores["recall"]
    results["bertscore_f1"] = bert_scores["f1"]

    # CHRF
    print("Computing CHRF...")
    results["chrf"] = compute_chrf(model_predictions, references)

    # BLEU & ROUGE
    print("Computing BLEU and ROUGE-L...")
    bleu_rouge = compute_bleu_rouge_meteor(
        model_predictions, references, tokenizer=tokenizer
    )
    results.update(bleu_rouge)

    # Semantic Similarity
    print("Computing Semantic Similarity...")
    results["semantic_similarity"] = compute_semantic_similarity(
        model_predictions, references
    )

    return results


def main(args):
    print(f"Loading responses from {args.responses}...")
    df = pd.read_csv(args.responses)

    reference_col = args.reference
    if reference_col not in df.columns:
        raise ValueError(
            f"Reference column '{reference_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    references = df[reference_col].tolist()

    # Load tokenizer if specified
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # Evaluate each model column
    model_columns = [c for c in df.columns if c not in ["prompt", reference_col]]
    all_results = []

    for col in model_columns:
        predictions = df[col].fillna("").tolist()
        results = evaluate_model(predictions, references, col, tokenizer=tokenizer)
        all_results.append(results)

    # Create results table
    results_df = pd.DataFrame(all_results)

    # Scale to percentages
    for col in ["bertscore_precision", "bertscore_recall", "bertscore_f1", "semantic_similarity"]:
        if col in results_df.columns:
            results_df[col] = results_df[col] * 100

    results_df = results_df.sort_values("bertscore_f1", ascending=False)
    results_df = results_df.round(2)

    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))

    # Save results
    output_path = args.output or "evaluation_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLM responses")
    parser.add_argument(
        "--responses", type=str, required=True, help="CSV with model responses"
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="gpt4",
        help="Column name for reference responses",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="eljanmahammadli/AzLlama-152M-Alpaca",
        help="Tokenizer for BLEU/ROUGE computation",
    )
    parser.add_argument("--output", type=str, help="Output CSV path")
    args = parser.parse_args()
    main(args)
