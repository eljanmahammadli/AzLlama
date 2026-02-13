"""
Data Quality Filtering Pipeline for AzLlama

Two-phase pipeline for cleaning Azerbaijani web-crawled text:

Phase 1 - Text Normalization (modifies documents in-place):
    1. Remove non-printing / control characters
    2. Normalize whitespace (unicode variants → ASCII space)
    3. Strip words containing URL fragments (http, www, .com, etc.)
    4. Remove overly long words (> max_word_length characters)

Phase 2 - Document Filtering (accept / reject):
    1. Word count bounds
    2. Character-level n-gram repetition ratio
    3. Word-level n-gram repetition ratio
    4. Special character ratio
    5. Stopword ratio (minimum threshold — ensures real prose)
    6. Flagged word ratio (maximum threshold — toxic content)
    7. FastText language identification confidence
    8. KenLM perplexity scoring

All thresholds are tuned specifically for Azerbaijani text.
"""

import argparse
import math
import re
import string
import unicodedata
from collections import Counter

import numpy as np
from nltk import word_tokenize, sent_tokenize


# ---------------------------------------------------------------------------
# Azerbaijani stopwords
# ---------------------------------------------------------------------------

STOPWORDS_AZ = {
    "da", "olmuşdur", "edir", "indi", "xanım", "altmış", "biraz", "kimə",
    "səksən", "etmə", "əlli", "onsuzda", "əslində", "bəy", "bir", "bilər",
    "həmişə", "haqqında", "bu", "bundan", "yetmiş", "buna", "sizin",
    "obirisi", "yoxsa", "saat", "yoxdur", "cü", "sonra", "zaman", "olmaz",
    "belə", "öz", "in", "xeyr", "tərəfindən", "dedi", "dörd", "saniyə",
    "ola", "onlar", "olaraq", "dəqiqə", "altı", "doqsan", "of", "bəli",
    "onu", "isə", "qarşı", "iki", "idi", "il", "hər", "birşey", "onların",
    "xan", "olmadı", "yalnız", "etmək", "də", "et", "ondan", "yenə", "ilə",
    "gilə", "qədər", "etmişdir", "heç", "oldu", "mirşey", "olsun", "düz",
    "harada", "bunların", "ki", "həmin", "mənə", "var", "olan", "bunu",
    "ən", "ci", "bəzən", "həm", "sənin", "doqquz", "qırx", "mən", "bizlər",
    "və", "bütün", "dən", "bax", "özü", "təəssüf", "zamab", "onlardan",
    "olur", "bizim", "çünki", "dir", "yəni", "iyirmi", "biz", "amma",
    "bəzi", "üçün", "yeddi", "əlbəttə", "nəhayət", "ona", "bəlkə",
    "səkkiz", "cu", "olar", "səhv", "lap", "deyil", "görə", "siz", "artıq",
    "oradan", "ad", "sadəcə", "nə", "az", "buradan", "daha", "sizlər",
    "yüz", "hə", "dək", "sən", "elə", "otuz", "on", "onun", "cı", "yox",
    "beş", "o", "arasında", "əgər", "yaxşı", "ildə", "faiz", "ay", "ha",
    "biri", "üç", "ya", "bunun", "sənə", "məhz", "kim", "edən", "niyə",
    "kimi", "istifadə", "çox", "etdi", "ilk", "lakin", "olduğu",
}

# ---------------------------------------------------------------------------
# Special characters set (punctuation + digits + whitespace + common symbols)
# ---------------------------------------------------------------------------

_EXTRA_SYMBOLS = (
    "    　    ￼'""–ー一▬…✦�­£​•€«»°·═"
    "×士＾˘⇓↓↑←→（）§″′´¿−±∈﻿¢ø‚„½¼¾¹²³―⁃，ˌ¸‹›ʺˈʻ¦‐⠀‰‑≤≥‖"
    "◆●■►▼▲▴∆▻¡★☆✱ːº。¯˜¥ɪ≈†上ン：∼⁄・♡✓⊕․．⋅÷１‟；،、¨ाাী्े◦˚"
    "゜ʼ≖ʼ¤ッツシ℃√！【】‿∞➤～πه۩☛₨➩☻๑٪♥ıॽ《'©﴿٬？▷Г♫∟™ª₪®「—❖"
    "」﴾》"
)
SPECIAL_CHARACTERS = set(string.punctuation + string.digits + string.whitespace + _EXTRA_SYMBOLS)

# ---------------------------------------------------------------------------
# Unicode punctuation mapping
# ---------------------------------------------------------------------------

UNICODE_PUNCTUATION = {
    "，": ",", "。": ".", "、": ",", "„": '"', "\u201c": '"', "\u201d": '"',
    "«": '"', "»": '"', "１": '"', "」": '"', "「": '"', "《": '"', "》": '"',
    "´": "'", "∶": ":", "：": ":", "？": "?", "！": "!", "（": "(", "）": ")",
    "；": ";", "–": "-", "—": " - ", "．": ". ", "～": "~", "\u2018": "'",
    "…": "...", "━": "-", "〈": "<", "〉": ">", "【": "[", "】": "]",
    "％": "%", "►": "-",
}

# ---------------------------------------------------------------------------
# Non-printing characters regex
# ---------------------------------------------------------------------------

_NON_PRINTING_CHARS = "".join(
    map(chr, list(range(0, 32)) + list(range(127, 160)))
)
NON_PRINTING_RE = re.compile(f"[{re.escape(_NON_PRINTING_CHARS)}]")

# ---------------------------------------------------------------------------
# Default filtering parameters (tuned for Azerbaijani)
# ---------------------------------------------------------------------------

DEFAULT_PARAMS = {
    # --- normalisation flags ---
    "uniform_whitespace": True,
    "replace_unicode_punctuation": False,
    "remove_url_words": True,
    "url_substrings": ["http", "www", ".com", "href", "//"],
    "remove_long_words": True,
    "max_word_length": 25,
    # --- filtering thresholds ---
    "min_word_count": 20,
    "max_word_count": 100_000,
    "char_rep_ngram_size": 10,
    "char_rep_max_ratio": 0.106,
    "word_rep_ngram_size": 5,
    "word_rep_max_ratio": 0.19,
    "special_char_max_ratio": 0.4,
    "stopword_min_ratio": 0.3,
    "flagged_word_max_ratio": 0.01,
    "lang_id_min_score": 0.80,
    "perplexity_max": 100,
}


# ===================================================================
#  Phase 1 — Text Normalization (document modification)
# ===================================================================

def remove_non_printing_chars(text: str) -> str:
    """Strip control / non-printing characters."""
    return NON_PRINTING_RE.sub("", text)


_WHITESPACE_SET = set(
    "\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u200b\u202f\u205f\u3000\ufffc"
)

def uniform_whitespace(text: str) -> str:
    """Replace non-standard unicode whitespace with a regular space."""
    return "".join(" " if ch in _WHITESPACE_SET else ch for ch in text)


def replace_unicode_punctuation(text: str) -> str:
    """Map common unicode punctuation to ASCII equivalents."""
    return "".join(UNICODE_PUNCTUATION.get(ch, ch) for ch in text)


def _split_on_newline_tab_space(text: str) -> list:
    """Split text preserving newline/tab structure."""
    lines = text.split("\n")
    result = []
    for line in lines:
        tabs = line.split("\t")
        result.append([re.split(r" +", seg) for seg in tabs])
    return result


def _merge_on_newline_tab_space(structure: list) -> str:
    """Invert _split_on_newline_tab_space."""
    lines = []
    for tab_groups in structure:
        merged = "\t".join(" ".join(w for w in seg if w) for seg in tab_groups)
        lines.append(merged)
    return "\n".join(lines)


def _strip_word(word: str, strip_chars: set) -> str:
    """Strip leading/trailing special characters from a word."""
    if not word:
        return word
    start, end = 0, len(word)
    while start < end and word[start] in strip_chars:
        start += 1
    while end > start and word[end - 1] in strip_chars:
        end -= 1
    return word[start:end]


def remove_url_words(text: str, url_substrings: list, strip_chars: set) -> str:
    """Remove words containing URL-like substrings (http, www, .com, etc.)."""
    structure = _split_on_newline_tab_space(text)
    filtered = []
    for tab_groups in structure:
        new_tabs = []
        for seg in tab_groups:
            new_seg = []
            for word in seg:
                stripped = _strip_word(word, strip_chars)
                if all(sub not in stripped for sub in url_substrings):
                    new_seg.append(word)
            new_tabs.append(new_seg)
        filtered.append(new_tabs)
    return _merge_on_newline_tab_space(filtered)


def remove_long_words(text: str, max_length: int, strip_chars: set) -> str:
    """Remove words exceeding *max_length* characters."""
    structure = _split_on_newline_tab_space(text)
    filtered = []
    for tab_groups in structure:
        new_tabs = []
        for seg in tab_groups:
            new_seg = []
            for word in seg:
                stripped = _strip_word(word, strip_chars)
                if not stripped or len(stripped) <= max_length:
                    new_seg.append(word)
            new_tabs.append(new_seg)
        filtered.append(new_tabs)
    return _merge_on_newline_tab_space(filtered)


def normalize_document(text: str, params: dict = None) -> str:
    """Run the full normalization phase on a single document."""
    if params is None:
        params = DEFAULT_PARAMS

    text = remove_non_printing_chars(text)
    text = text.strip()
    if not text:
        return text

    if params.get("uniform_whitespace", True):
        text = uniform_whitespace(text)
    if params.get("replace_unicode_punctuation", False):
        text = replace_unicode_punctuation(text)
    if params.get("remove_url_words", True):
        text = remove_url_words(
            text,
            params.get("url_substrings", ["http", "www", ".com", "href", "//"]),
            SPECIAL_CHARACTERS,
        )
    if params.get("remove_long_words", True):
        text = remove_long_words(
            text,
            params.get("max_word_length", 25),
            SPECIAL_CHARACTERS,
        )
    return text


# ===================================================================
#  Helper: extract normalized words for ratio computations
# ===================================================================

def _get_words(text: str, strip_chars: set) -> list:
    """Tokenize, lowercase, strip special characters, drop empties."""
    normalized = remove_non_printing_chars(text).strip()
    normalized = uniform_whitespace(normalized)
    normalized = replace_unicode_punctuation(normalized)
    # Replace digits with zeros for a canonical form
    normalized = re.sub(r"\d", "0", normalized)
    words = word_tokenize(normalized)
    words = [_strip_word(w.lower(), strip_chars) for w in words]
    return [w for w in words if w]


# ===================================================================
#  Phase 2 — Document Filtering (accept / reject)
# ===================================================================

def check_word_count(text: str, min_words: int, max_words: int) -> bool:
    """Reject documents with too few or too many words."""
    words = _get_words(text, SPECIAL_CHARACTERS)
    return min_words <= len(words) <= max_words


def compute_char_repetition_ratio(text: str, n: int = 10) -> float:
    """Ratio of the most repeated character n-grams to the total.

    High values indicate boilerplate or repetitive content.
    """
    if len(text) <= n:
        return 0.0

    ngrams = [text[i : i + n] for i in range(len(text) - n + 1)]
    freq = Counter(ngrams)
    if not freq:
        return 0.0

    counts = sorted(freq.values(), reverse=True)
    single_occurrences = sum(1 for c in counts if c == 1)
    num_top = min(int(np.sqrt(len(counts))), len(counts) - single_occurrences)
    if num_top == 0:
        return 0.0
    return sum(counts[:num_top]) / sum(counts)


def check_char_repetition(text: str, n: int, max_ratio: float) -> bool:
    return compute_char_repetition_ratio(text, n) <= max_ratio


def compute_word_repetition_ratio(text: str, n: int = 5) -> float:
    """Ratio of repeated word n-grams to total word n-grams.

    Captures boilerplate or template-generated text that repeats at the
    phrase level (e.g. navigation menus, footers, SEO spam).
    """
    words = _get_words(text, SPECIAL_CHARACTERS)
    if len(words) < n:
        return 0.0

    ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    freq = Counter(ngrams)
    repeated = sum(c for c in freq.values() if c > 1)
    return repeated / sum(freq.values())


def check_word_repetition(text: str, n: int, max_ratio: float) -> bool:
    return compute_word_repetition_ratio(text, n) <= max_ratio


def compute_special_char_ratio(text: str) -> float:
    """Fraction of characters that are punctuation, digits, or symbols."""
    if not text:
        return 0.0
    return sum(1 for ch in text if ch in SPECIAL_CHARACTERS) / len(text)


def check_special_characters(text: str, max_ratio: float) -> bool:
    return compute_special_char_ratio(text) <= max_ratio


def compute_stopword_ratio(text: str, stopwords: set) -> float:
    """Fraction of words that are stopwords.

    A very low stopword ratio suggests the text is not natural prose
    (e.g. keyword lists, code, random strings).
    """
    words = _get_words(text, SPECIAL_CHARACTERS)
    if not words:
        return 0.0
    ratio = sum(1 for w in words if w in stopwords) / len(words)
    return min(ratio, 1.0)


def check_stopwords(text: str, stopwords: set, min_ratio: float) -> bool:
    return compute_stopword_ratio(text, stopwords) >= min_ratio


def compute_flagged_word_ratio(text: str, flagged_words: set) -> float:
    """Fraction of words on the flagged-word list."""
    words = _get_words(text, SPECIAL_CHARACTERS)
    if not words:
        return 0.0
    ratio = sum(1 for w in words if w in flagged_words) / len(words)
    return min(ratio, 1.0)


def check_flagged_words(text: str, flagged_words: set, max_ratio: float) -> bool:
    if not flagged_words:
        return True
    return compute_flagged_word_ratio(text, flagged_words) <= max_ratio


def check_language_id(text: str, model, min_score: float) -> bool:
    """Verify the document is Azerbaijani using a FastText model."""
    if model is None:
        return True
    clean = text.lower().replace("\n", " ")
    pred = model.predict(clean)
    lang = pred[0][0].replace("__label__", "")
    score = pred[1][0] if lang == "az" else 0.0
    return lang == "az" and score >= min_score


# ---- KenLM perplexity helpers ----

def _preprocess_for_perplexity(text: str) -> str:
    """Lowercase, strip accents, normalize digits and punctuation."""
    text = text.lower()
    # Strip combining marks (accents)
    text = "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
    # Digits → 0
    text = re.sub(r"\d", "0", text)
    # Normalize unicode quotes & ensure spacing after punctuation
    text = re.sub(r'[\u201c\u201d]', '"', text)
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"([.,;:!?])([^\s])", r"\1 \2", text)
    return text


def compute_perplexity(text: str, kenlm_model) -> float:
    """Compute KenLM perplexity over sentence-tokenized text."""
    text = _preprocess_for_perplexity(text)
    sentences = sent_tokenize(text)
    total_log_prob, total_words = 0.0, 0
    for sentence in sentences:
        words = word_tokenize(sentence)
        total_words += len(words) + 1  # +1 for implicit EOS
        total_log_prob += kenlm_model.score(" ".join(words))
    if total_words == 0:
        return float("inf")
    return math.exp(-total_log_prob / total_words)


def check_perplexity(text: str, kenlm_model, max_pp: float) -> bool:
    if kenlm_model is None:
        return True
    return compute_perplexity(text, kenlm_model) <= max_pp


# ===================================================================
#  Combined single-document filter
# ===================================================================

def filter_document(
    text: str,
    params: dict = None,
    lang_model=None,
    kenlm_model=None,
    flagged_words: set = None,
) -> bool:
    """Run all Phase-2 checks on a single (already-normalized) document.

    Returns True if the document passes every filter.
    """
    if params is None:
        params = DEFAULT_PARAMS

    if not check_word_count(text, params["min_word_count"], params["max_word_count"]):
        return False

    if not check_char_repetition(text, params["char_rep_ngram_size"], params["char_rep_max_ratio"]):
        return False

    if not check_word_repetition(text, params["word_rep_ngram_size"], params["word_rep_max_ratio"]):
        return False

    if not check_special_characters(text, params["special_char_max_ratio"]):
        return False

    if not check_stopwords(text, STOPWORDS_AZ, params["stopword_min_ratio"]):
        return False

    if not check_flagged_words(text, flagged_words, params["flagged_word_max_ratio"]):
        return False

    if not check_language_id(text, lang_model, params["lang_id_min_score"]):
        return False

    if not check_perplexity(text, kenlm_model, params["perplexity_max"]):
        return False

    return True


# ===================================================================
#  CLI entry point
# ===================================================================

def main(args):
    import fasttext
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    tqdm.pandas()

    params = dict(DEFAULT_PARAMS)
    params["min_word_count"] = args.min_words
    params["max_word_count"] = args.max_words
    params["char_rep_max_ratio"] = args.max_char_rep_ratio
    params["word_rep_max_ratio"] = args.max_word_rep_ratio
    params["special_char_max_ratio"] = args.max_special_char_ratio
    params["stopword_min_ratio"] = args.min_stopword_ratio
    params["lang_id_min_score"] = args.min_lang_score
    params["perplexity_max"] = args.max_perplexity

    # Load corpus
    print(f"Loading corpus from {args.input}...")
    df = pd.read_parquet(args.input)
    print(f"Loaded {len(df):,} documents")

    # --- Phase 1: Normalize ---
    print("Phase 1: Normalizing documents...")
    df["text"] = df["text"].progress_apply(lambda t: normalize_document(t, params))
    df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)
    print(f"  After normalization: {len(df):,} non-empty documents")

    # --- Load models ---
    lang_model = None
    if not args.skip_lang_id:
        print("Loading FastText language model...")
        if args.fasttext_model:
            model_path = args.fasttext_model
        else:
            model_path = hf_hub_download(
                repo_id="facebook/fasttext-language-identification",
                filename="model.bin",
            )
        lang_model = fasttext.load_model(model_path)

    kenlm_model = None
    if not args.skip_perplexity and args.kenlm_model:
        print("Loading KenLM model...")
        import kenlm
        kenlm_model = kenlm.Model(args.kenlm_model)

    flagged_words = None
    if args.flagged_words_file:
        with open(args.flagged_words_file) as f:
            flagged_words = set(line.strip().lower() for line in f if line.strip())

    # --- Phase 2: Filter ---
    print("Phase 2: Filtering documents...")
    mask = df["text"].progress_apply(
        lambda t: filter_document(
            t, params=params, lang_model=lang_model,
            kenlm_model=kenlm_model, flagged_words=flagged_words,
        )
    )
    filtered_df = df[mask].reset_index(drop=True)
    print(f"  Kept {len(filtered_df):,} / {len(df):,} documents "
          f"({len(filtered_df)/len(df)*100:.1f}%)")

    # Save
    print(f"Saving to {args.output}...")
    filtered_df.to_parquet(args.output, index=False)
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Quality-filter an Azerbaijani text corpus"
    )
    # I/O
    parser.add_argument("--input", required=True, help="Input parquet file")
    parser.add_argument("--output", default="corpus_filtered.parquet", help="Output path")

    # Thresholds (defaults match Azerbaijani-tuned values)
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument("--max-words", type=int, default=100_000)
    parser.add_argument("--max-char-rep-ratio", type=float, default=0.106)
    parser.add_argument("--max-word-rep-ratio", type=float, default=0.19)
    parser.add_argument("--max-special-char-ratio", type=float, default=0.4)
    parser.add_argument("--min-stopword-ratio", type=float, default=0.3)
    parser.add_argument("--max-perplexity", type=float, default=100)
    parser.add_argument("--min-lang-score", type=float, default=0.80)

    # Model paths
    parser.add_argument("--fasttext-model", type=str, default=None,
                        help="Path to FastText lid model (auto-downloaded if omitted)")
    parser.add_argument("--kenlm-model", type=str, default=None,
                        help="Path to KenLM .arpa.bin model")
    parser.add_argument("--flagged-words-file", type=str, default=None,
                        help="Path to a newline-separated flagged words file")

    # Skips
    parser.add_argument("--skip-lang-id", action="store_true",
                        help="Skip FastText language identification")
    parser.add_argument("--skip-perplexity", action="store_true",
                        help="Skip KenLM perplexity filter")

    main(parser.parse_args())
