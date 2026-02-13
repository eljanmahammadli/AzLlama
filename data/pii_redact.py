"""
PII Detection and Redaction for AzLlama

Regex-based pipeline that detects and masks personally identifiable
information (PII) in text before model training:

    - Email addresses
    - IP addresses (v4 and v6)
    - API / SSH / credential keys
    - Social-media usernames (@handles)

Each match is replaced with a placeholder tag (e.g. ``PI:EMAIL``) so the
model never memorises real PII. Original text and match metadata are
stored alongside the redacted output for auditability.
"""

import argparse
import re
from typing import List, Tuple

import regex

# ---------------------------------------------------------------------------
# Date patterns — used to filter out false positives from the ID detector
# ---------------------------------------------------------------------------

_YEAR_PATTERNS = [
    regex.compile(
        r"(?:^|[\b\s@?,!;:\'\")(.\p{Han}])"
        r"([1-2][0-9]{3}[\p{Pd}/][1-2][0-9]{3})"
        r"(?:$|[\s@,?!;:\'\"(.\p{Han}])"
    ),
    regex.compile(
        r"(?:^|[\b\s@?,!;:\'\")(.\p{Han}])"
        r"([1-2][0-9]{3}[\p{Pd}/.][0-3][0-9][\p{Pd}/.][0-3][0-9])"
        r"(?:$|[\s@,?!;:\'\"(.\p{Han}])"
    ),
    regex.compile(
        r"(?:^|[\b\s@?,!;:\'\")(.\p{Han}])"
        r"([0-3][0-9][\p{Pd}/.][0-3][0-9][\p{Pd}/.](?:[0-9]{2}|[1-2][0-9]{3}))"
        r"(?:$|[\s@,?!;:\'\"(.\p{Han}])"
    ),
    regex.compile(
        r"(?:^|[\b\s@?,!;:\'\")(.\p{Han}])"
        r"([0-3][0-9][\p{Pd}/](?:[0-9]{2}|[1-2][0-9]{3}))"
        r"(?:$|[\s@,?!;:\'\"(.\p{Han}])"
    ),
    regex.compile(
        r"(?:^|[\b\s@?,!;:\'\")(.\p{Han}])"
        r"([1-2][0-9]{3}-[0-3][0-9])"
        r"(?:$|[\s@,?!;:\'\"(.\p{Han}])"
    ),
]

# ---------------------------------------------------------------------------
# PII regex patterns
# ---------------------------------------------------------------------------

# Email
_EMAIL_RE = regex.compile(
    r"""
    (?<= ^ | [\b\s@,?!;:)('".\p{Han}<] )
    (
      [^\b\s@?!;,:)('"<]+
      @
      [^\b\s@!?;,/]*
      [^\b\s@?!;,/:)('">.]
      \.
      \p{L}\w{1,}
    )
    (?= $ | [\b\s@,?!;:)('".\p{Han}>] )
    """,
    flags=regex.MULTILINE | regex.VERBOSE,
)

# IPv4 / IPv6
_IPV4 = (
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
    r"(?:\.(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)){3}"
)
_IPV6 = (
    r"(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}"
    r"|(?:[0-9a-fA-F]{1,4}:){1,7}:"
    r"|(?:[0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{1,4}"
    r"|(?:[0-9a-fA-F]{1,4}:){1,5}(?::[0-9a-fA-F]{1,4}){1,2}"
    r"|(?:[0-9a-fA-F]{1,4}:){1,4}(?::[0-9a-fA-F]{1,4}){1,3}"
    r"|(?:[0-9a-fA-F]{1,4}:){1,3}(?::[0-9a-fA-F]{1,4}){1,4}"
    r"|(?:[0-9a-fA-F]{1,4}:){1,2}(?::[0-9a-fA-F]{1,4}){1,5}"
    r"|[0-9a-fA-F]{1,4}:(?:(?::[0-9a-fA-F]{1,4}){1,6})"
    r"|:(?:(?::[0-9a-fA-F]{1,4}){1,7}|:)"
    r"|fe80:(?::[0-9a-fA-F]{0,4}){0,4}%[0-9a-zA-Z]{1,}"
    r"|::(?:ffff(?::0{1,4}){0,1}:){0,1}"
    r"(?:(?:25[0-5]|(?:2[0-4]|1{0,1}[0-9]){0,1}[0-9])\.){3}"
    r"(?:25[0-5]|(?:2[0-4]|1{0,1}[0-9]){0,1}[0-9])"
    r"|(?:[0-9a-fA-F]{1,4}:){1,4}:"
    r"(?:(?:25[0-5]|(?:2[0-4]|1{0,1}[0-9]){0,1}[0-9])\.){3}"
    r"(?:25[0-5]|(?:2[0-4]|1{0,1}[0-9]){0,1}[0-9])"
)
_IP_RE = regex.compile(
    r"(?:^|[\b\s@?,!;:\'\")(.\p{Han}])("
    + _IPV4 + r"|" + _IPV6
    + r")(?:$|[\s@,?!;:\'\"(.\p{Han}])",
    flags=regex.MULTILINE,
)

# API / SSH / credential keys
_KEY_RE = regex.compile(
    r"(?:^|[\b\s@?,!:;\'\")(.\p{Han}])"
    r"((?:(?:[A-Za-z]+[\p{Nd}\p{Pd}\/\+\=:_]+|[\p{Nd}\p{Pd}\/\+\=:]+[A-Za-z]+)){4,}"
    r"|(?:(?:\p{Nd}{3,}|[A-Z]+\p{Nd}+[A-Z]*|\p{Nd}+[A-Z]+\p{Nd}*)[ \p{Pd}]?){3,})"
    r"(?:$|[\b\s\p{Han}@?,!;:\'\")(.])",
    flags=regex.MULTILINE,
)

# @usernames
_USER_RE = regex.compile(
    r"""
    (?<= ^ | [)(\s@,?!;:'"\p{Han}] )
    (@[)(\s@,?!;:'"]{3,})  # noqa: RUF001
    """,
    # NOTE: the negated class above means "3+ chars that are NOT delimiters"
    flags=regex.MULTILINE | regex.VERBOSE,
)

# Corrected @username pattern (original intent: 3+ non-delimiter chars)
_USER_RE = regex.compile(
    r"""
    (?<= ^ | [)(\s@,?!;:'"\p{Han}] )
    (@
      [^)(\s@,?!;:'"]{3,}
    )
    """,
    flags=regex.MULTILINE | regex.VERBOSE,
)


# Tag → compiled regex mapping
PII_PATTERNS = {
    "EMAIL": _EMAIL_RE,
    "IP_ADDRESS": _IP_RE,
    "KEY": _KEY_RE,
    "USER": _USER_RE,
}

# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

def _ip_has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _is_date(text: str) -> bool:
    return any(pat.match(text) for pat in _YEAR_PATTERNS)


# ---------------------------------------------------------------------------
# Core detect / redact functions
# ---------------------------------------------------------------------------

def detect_pii(text: str, tag_types: set = None) -> List[Tuple[str, str]]:
    """Return list of (matched_string, tag) tuples found in *text*."""
    if tag_types is None:
        tag_types = set(PII_PATTERNS)

    matches = []
    for tag in tag_types:
        pattern = PII_PATTERNS.get(tag)
        if pattern is None:
            continue
        for m in pattern.finditer(text):
            groups = m.groups()
            if not groups or not groups[0]:
                continue
            span = groups[0]
            # Post-processing filters
            if tag == "IP_ADDRESS" and not _ip_has_digit(span):
                continue
            if tag in ("IP_ADDRESS",) and _is_date(span):
                continue
            matches.append((span, tag))
    return matches


def redact_pii(text: str, matches: List[Tuple[str, str]]) -> str:
    """Replace every PII match in *text* with ``PI:<TAG>``."""
    for span, tag in matches:
        text = text.replace(span, f"PI:{tag}")
    return text


def process_document(text: str) -> Tuple[str, list, bool]:
    """Detect and redact PII in a single document.

    Returns:
        (redacted_text, metadata_list, was_modified)
    """
    text = text.encode().decode()  # normalise encoding
    matches = detect_pii(text)
    if not matches:
        return text, [], False
    redacted = redact_pii(text, matches)
    return redacted, matches, True


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(args):
    import pandas as pd
    from tqdm import tqdm

    tqdm.pandas()

    print(f"Loading corpus from {args.input}...")
    df = pd.read_parquet(args.input)
    print(f"Loaded {len(df):,} documents")

    print("Detecting and redacting PII...")
    results = df["text"].progress_apply(process_document)

    df["text"] = results.apply(lambda r: r[0])
    df["pii_metadata"] = results.apply(lambda r: repr(r[1]) if r[1] else "")
    df["pii_modified"] = results.apply(lambda r: r[2])

    n_modified = df["pii_modified"].sum()
    print(f"  Redacted PII in {n_modified:,} / {len(df):,} documents")

    # Save
    output_cols = [c for c in df.columns if c != "pii_metadata"] + ["pii_metadata"]
    print(f"Saving to {args.output}...")
    df[output_cols].to_parquet(args.output, index=False)
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Detect and redact PII from a text corpus"
    )
    parser.add_argument("--input", required=True, help="Input parquet file")
    parser.add_argument("--output", default="corpus_pii_clean.parquet", help="Output path")
    main(parser.parse_args())
