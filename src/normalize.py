
"""Consistent text normalization and train/test preprocessing."""

import re
import unicodedata
from pathlib import Path

import pandas as pd

from src.common import DATA_DIR, NORM_DIR

def normalize_text(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        char for char in value if not unicodedata.combining(char)
    )
    value = value.replace("&", " and ")
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()

def normalize_series(series):
    return series.fillna("").astype(str).map(normalize_text)

def clean(value):
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    return "" if value == "nan" else value

MIN_TOKEN_LEN = 3

STOPWORDS = {
    "the", "and", "for", "inc", "llc", "ltd", "limited",
    "company", "corp", "corporation", "co", "corporate",
    "group", "services", "service", "solutions", "solution",
    "international", "india", "usa", "us",
}

def tokens(text):
    text = clean(text)
    if not text:
        return []
    return [
        token for token in text.split()
        if len(token) >= MIN_TOKEN_LEN and token not in STOPWORDS
    ]

def process(split, data_dir=None, output_dir=None, chunksize=100_000):
    """Normalize all three source files for a split."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")

    input_dir = Path(data_dir) if data_dir else DATA_DIR
    destination = Path(output_dir) if output_dir else NORM_DIR
    destination.mkdir(parents=True, exist_ok=True)

    for source_number in (1, 2, 3):
        filename = f"{split}_source{source_number}.tsv"
        matches = sorted(input_dir.rglob(filename))

        if not matches:
            raise FileNotFoundError(
                f"Could not find {filename} under {input_dir}"
            )

        input_path = matches[0]
        output_path = destination / (
            f"{split}_source{source_number}_normalized.tsv"
        )

        print(f"\nNormalizing: {input_path}")

        first_chunk = True
        total_rows = 0

        for chunk in pd.read_csv(
            input_path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            chunksize=chunksize,
        ):
            required = {
                "entity_id",
                "business_name",
                "business_address",
                "country",
            }
            missing = required.difference(chunk.columns)
            if missing:
                raise ValueError(
                    f"{filename} is missing columns: {sorted(missing)}"
                )

            chunk["business_name_normalized"] = normalize_series(
                chunk["business_name"]
            )
            chunk["business_address_normalized"] = normalize_series(
                chunk["business_address"]
            )

            chunk.to_csv(
                output_path,
                sep="\t",
                index=False,
                mode="w" if first_chunk else "a",
                header=first_chunk,
            )

            first_chunk = False
            total_rows += len(chunk)

        print(f"Created {output_path} ({total_rows:,} rows)")

    print(f"\n{split.upper()} normalization completed.")