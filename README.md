# AzLlama: Pre-training a Generative Small Language Model for Low-Resource Azerbaijani

<p align="center">
  <img src="assets/AzLlama-logo.webp" alt="AzLlama Logo" width="200"/>
</p>

<p align="center">
  <a href="https://huggingface.co/eljanmahammadli/AzLlama-152M-Alpaca">Instruct Model</a> &bull;
  <a href="https://huggingface.co/spaces/eljanmahammadli/AzLlama-150M">Base Model</a> &bull;
  <a href="https://huggingface.co/datasets/eljanmahammadli/AzLlama-Corpus-Filtered-Deduped-Train-Val">Dataset</a> &bull;
  <a href="https://huggingface.co/spaces/eljanmahammadli/AzLlama-150M">Demo</a>
</p>

## Overview

AzLlama is the first generative language model specifically pre-trained for Azerbaijani. Despite having only **150 million parameters**, it outperforms all small and medium-sized open-weight models (under 70B parameters) on most evaluation metrics for Azerbaijani language generation.

**Key results:**
| Metric | AzLlama-150M | Best Open-Weight (<70B) |
|--------|:---:|:---:|
| Contextual Alignment F1 | **68.35%** | 67.26% (Mixtral-8x22B) |
| Semantic Similarity | **82.87%** | 82.49% (Mixtral-8x22B) |
| CHRF Score | **34.82%** | 33.29% (LLaMA-3-8B) |

## Why AzLlama?

Existing multilingual models tokenize Azerbaijani text almost character-by-character due to limited training exposure. AzLlama's dedicated tokenizer achieves up to 3x better compression:

<p align="center">
  <img src="assets/tikz_tokenizer_comparison.png" alt="Tokenizer Comparison" width="800"/>
</p>

This compression improvement directly translates to better language understanding and generation quality.

## Model Details

| | |
|---|---|
| **Architecture** | LLaMA (decoder-only transformer) |
| **Parameters** | ~150M (152,980,224) |
| **Layers** | 12 |
| **Hidden size** | 768 |
| **Attention heads** | 12 |
| **Intermediate size** | 3072 |
| **Context length** | 2048 |
| **Vocabulary** | 32,000 (SentencePiece BPE) |
| **Training tokens** | ~3B (3 epochs) |
| **Training data** | Wikipedia, OSCAR, mC4, AzCorpus (books, news) |

## Installation

```bash
git clone https://github.com/eljanmahammadli/AzLlama.git
cd AzLlama
uv sync
```

For pre-training, also install the training extras and [lit-gpt](https://github.com/Lightning-AI/litgpt):
```bash
uv sync --extra training
uv pip install litgpt
```

For the Gradio demo:
```bash
uv sync --extra demo
```

## Quick Start

### Inference with HuggingFace

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("eljanmahammadli/AzLlama-152M-Alpaca")
model = AutoModelForCausalLM.from_pretrained("eljanmahammadli/AzLlama-152M-Alpaca")

prompt = """Aşağıda tapşırığı təsvir edən təlimat və əlavə kontekst təmin edən giriş verilmiştir. Sorğunu uyğun şəkildə tamamlayan cavab yazın.

### Təlimat:
Azərbaycanın paytaxtı haradır?

### Cavab:
"""

inputs = tokenizer(prompt, return_tensors="pt")
tokens = model.generate(**inputs, max_new_tokens=128, temperature=0.7, do_sample=True)
print(tokenizer.decode(tokens[0], skip_special_tokens=True))
```

### Command-line Generation

```bash
# Instruction-following mode
uv run inference/generate.py --prompt "Sağlam qalmağın yolları nələrdir?" --mode instruct

# Interactive chat
uv run inference/generate.py --interactive

# Base model completion
uv run inference/generate.py --prompt "Azərbaycanın paytaxtı" --mode base --model eljanmahammadli/AzLlama-152M
```

### Gradio Demo

```bash
uv run inference/app.py
```

## Pipeline

<p align="center">
  <img src="assets/AzLlama.png" alt="AzLlama Pipeline Architecture" width="800"/>
</p>

The full pipeline consists of the following stages:

### 1. Data Collection
Collects Azerbaijani text from CulturaX (OSCAR + mC4), Wikipedia, and AzCorpus.
```bash
uv run data/collect_data.py --output corpus.parquet --include-azcorpus
```

### 2. Data Filtering
Two-phase quality filtering pipeline with Azerbaijani-tuned thresholds:
- **Normalization:** non-printing character removal, whitespace normalization, URL word stripping, long word removal
- **Filtering:** word count (20–100K), character n-gram repetition (≤10.6%), word n-gram repetition (≤19%), special character ratio (≤40%), stopword ratio (≥30%), flagged word ratio (≤1%), FastText language ID (≥80% confidence), KenLM perplexity (≤100)
```bash
uv run data/filter_data.py --input corpus.parquet --output corpus_filtered.parquet \
    --kenlm-model az.arpa.bin
```

### 2.5. PII Redaction
Regex-based detection and masking of emails, IP addresses, API keys, and usernames.
```bash
uv run data/pii_redact.py --input corpus_filtered.parquet --output corpus_clean.parquet
```

### 3. Corpus Preparation
Chunks, deduplicates (SimHash), and splits into train/val sets.
```bash
uv run data/prepare_corpus.py \
    --input-parquet corpus_filtered.parquet \
    --deduplicate \
    --push-to-hub --hub-repo eljanmahammadli/azllama-corpus
```

### 4. Tokenizer Training
Trains a SentencePiece BPE tokenizer from LLaMA-2 base.
```bash
uv run tokenizer/train_tokenizer.py --vocab-size 32000 --output-dir az-llama-tokenizer
```

### 5. Pre-training
Pre-trains the 150M parameter model using Lightning Fabric with FSDP.
```bash
uv run training/pretrain.py --resume False --context_size 2048
```

### 6. Checkpoint Conversion
Converts training checkpoint to HuggingFace format.
```bash
uv run training/convert_checkpoint.py \
    --checkpoint_file out/azllama-150m/step-XXXX.pth \
    --tokenizer_dir az-llama-tokenizer \
    --output_dir checkpoints/azllama-150m
```

### 7. Instruction Fine-tuning
Fine-tunes on the Azerbaijani Alpaca dataset using [litgpt](https://github.com/Lightning-AI/litgpt):
```bash
litgpt finetune --checkpoint_dir checkpoints/azllama-150m --data alpaca
```

### 8. Evaluation
Generates responses and computes metrics (BERTScore, CHRF, Semantic Similarity).
```bash
uv run evaluation/generate_responses.py --model-name eljanmahammadli/AzLlama-152M-Alpaca
uv run evaluation/evaluate.py --responses responses.csv --reference gpt4
```

## Repository Structure

```
AzLlama/
├── data/                          # Data collection and preprocessing
│   ├── collect_data.py            # Collect Azerbaijani text from multiple sources
│   ├── filter_data.py             # Two-phase quality filtering pipeline
│   ├── pii_redact.py              # PII detection and redaction
│   └── prepare_corpus.py          # Chunking, deduplication, train/val split
├── tokenizer/
│   └── train_tokenizer.py         # Train SentencePiece BPE tokenizer
├── training/
│   ├── pretrain.py                # Pre-train model with Lightning Fabric + FSDP
│   └── convert_checkpoint.py      # Convert checkpoint to HuggingFace format
├── evaluation/
│   ├── generate_responses.py      # Generate responses for evaluation
│   ├── evaluate.py                # Compute evaluation metrics
│   └── compare_tokenizers.py      # Compare tokenization efficiency
├── inference/
│   ├── generate.py                # Text generation script
│   └── app.py                     # Gradio web demo
├── prompts/
│   └── az-few-shot-prompts.txt    # Few-shot prompt examples
├── assets/
│   └── AzLlama-logo.webp         # Project logo
├── pyproject.toml
├── LICENSE
└── README.md
```

## Evaluation Results

Full evaluation comparing AzLlama against proprietary and open-weight models:

| Model | Organization | Params | F1 (%) | Semantic (%) | CHRF |
|-------|-------------|--------|:------:|:------------:|:----:|
| Claude Haiku | Anthropic | >1T | 73.50 | 85.14 | 42.73 |
| GPT-3.5 Turbo | OpenAI | >100B | 71.92 | 84.96 | 41.06 |
| LLaMA-3-70B | Meta | 70B | 70.69 | 81.55 | 40.49 |
| **AzLlama-150M** | **Khazar & ADA** | **150M** | **68.35** | **82.87** | **34.82** |
| Mixtral-8x22B | Mistral AI | 8x22B | 67.26 | 82.49 | 33.05 |
| LLaMA-3-8B | Meta | 8B | 66.72 | 82.30 | 33.29 |
| Gemma-7B | Google | 7B | 66.66 | 60.03 | 31.47 |
| Mixtral-8x7B | Mistral AI | 8x7B | 66.18 | 75.60 | 31.51 |
| Mistral-7B | Mistral AI | 7B | 63.87 | 59.57 | 26.10 |
| LLaMA-2-70B | Meta | 70B | 61.13 | 65.78 | 23.36 |

## Citation

```bibtex
TODO: add later
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

- Training infrastructure based on [lit-gpt](https://github.com/Lightning-AI/litgpt) and [TinyLlama](https://github.com/jzhang38/TinyLlama)
- Evaluation methodology using BERTScore, CHRF, and semantic similarity metrics
