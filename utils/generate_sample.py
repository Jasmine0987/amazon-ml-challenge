#!/usr/bin/env python3
"""
Generate synthetic business entity resolution data for testing.

Usage:
    python utils/generate_sample.py --out data/sample --n-s1 100 --n-s2 300 --n-s3 300
"""
import argparse
import random
from pathlib import Path

import pandas as pd

# Realistic business name/address components
NAME_TOKENS = [
    "primary", "care", "specialists", "medical", "group", "associates", "partners",
    "clinic", "center", "health", "wellness", "family", "pediatrics", "internal",
    "medicine", "surgery", "orthopedics", "cardiology", "dermatology", "neurology",
    "dental", "vision", "pharmacy", "laboratory", "diagnostics", "imaging",
    "rehabilitation", "therapy", "psychology", "psychiatry", "oncology",
    "radiology", "anesthesiology", "emergency", "urgent", "walk-in",
]

ADDRESS_TOKENS = [
    "road", "street", "avenue", "boulevard", "drive", "lane", "court", "place",
    "parkway", "highway", "route", "circle", "way", "trail", "path", "loop",
]

CITIES = [
    ("flushing", "ny", "US"),
    ("brooklyn", "ny", "US"),
    ("queens", "ny", "US"),
    ("manhattan", "ny", "US"),
    ("bronx", "ny", "US"),
    ("staten island", "ny", "US"),
    ("mumbai", "mh", "IN"),
    ("delhi", "dl", "IN"),
    ("bangalore", "ka", "IN"),
    ("chennai", "tn", "IN"),
    ("hyderabad", "tg", "IN"),
    ("pune", "mh", "IN"),
]

SUFFIXES = ["inc", "llc", "ltd", "corp", "corporation", "co", "group", "services", "solutions"]


def random_name() -> str:
    n_tokens = random.randint(2, 5)
    tokens = random.sample(NAME_TOKENS, n_tokens)
    if random.random() < 0.7:
        tokens.append(random.choice(SUFFIXES))
    return " ".join(tokens).title()


def random_address() -> str:
    number = random.randint(1, 9999)
    n_tokens = random.randint(2, 4)
    tokens = random.sample(ADDRESS_TOKENS, n_tokens)
    city, state, country = random.choice(CITIES)
    return f"{number} {' '.join(tokens)} {city} {state}".title()


def introduce_noise(text: str, noise_level: float = 0.3) -> str:
    """Add typos, abbreviations, missing words."""
    if random.random() > noise_level:
        return text

    ops = [
        lambda s: s.replace(" ", ""),                    # remove space
        lambda s: s.replace("road", "rd"),               # abbreviate
        lambda s: s.replace("street", "st"),
        lambda s: s.replace("avenue", "ave"),
        lambda s: s.replace("incorporated", "inc"),
        lambda s: s.replace("specialists", "spclsts"),   # typo
        lambda s: s.replace("primary", "primry"),
        lambda s: s[:len(s)//2] + s[len(s)//2+1:],       # drop char
        lambda s: s + random.choice("abcdefghijklmnopqrstuvwxyz"),  # extra char
    ]
    return random.choice(ops)(text)


def generate_entities(n: int, prefix: str) -> pd.DataFrame:
    """Generate n unique entities with IDs like S1-000001."""
    ids = [f"{prefix}-{i:06d}" for i in range(1, n + 1)]
    names = [random_name() for _ in range(n)]
    addresses = [random_address() for _ in range(n)]
    countries = [random.choice(CITIES)[2] for _ in range(n)]
    return pd.DataFrame({
        "entity_id": ids,
        "business_name": names,
        "business_address": addresses,
        "country": countries,
    })


def create_matches(s1: pd.DataFrame, s2: pd.DataFrame, s3: pd.DataFrame, match_rate: float = 0.6) -> pd.DataFrame:
    """Create ground truth: each S1 matches 0-3 S2/S3 records."""
    rows = []
    for _, r1 in s1.iterrows():
        n_matches = random.choices([0, 1, 2, 3], weights=[0.1, 0.5, 0.3, 0.1])[0]
        if n_matches == 0:
            rows.append({"source1_entity_id": r1.entity_id, "matched_entity_ids": ""})
            continue

        # Pick candidates from S2/S3 with similar name/address
        candidates = pd.concat([s2, s3], ignore_index=True)
        # Simple similarity: same country + name overlap
        same_country = candidates[candidates.country == r1.country]
        if len(same_country) == 0:
            same_country = candidates

        matches = same_country.sample(min(n_matches, len(same_country)))
        matched_ids = ",".join(matches.entity_id.tolist())
        rows.append({"source1_entity_id": r1.entity_id, "matched_entity_ids": matched_ids})

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/sample", help="Output directory")
    ap.add_argument("--n-s1", type=int, default=100, help="Number of S1 entities")
    ap.add_argument("--n-s2", type=int, default=300, help="Number of S2 entities")
    ap.add_argument("--n-s3", type=int, default=300, help="Number of S3 entities")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    random.seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Generate base entities
    s1 = generate_entities(args.n_s1, "S1")
    s2 = generate_entities(args.n_s2, "S2")
    s3 = generate_entities(args.n_s3, "S3")

    # Create noisy versions for S2/S3 (simulate different sources)
    for df, src in [(s2, "S2"), (s3, "S3")]:
        df["business_name"] = df["business_name"].apply(lambda x: introduce_noise(x, 0.4))
        df["business_address"] = df["business_address"].apply(lambda x: introduce_noise(x, 0.4))

    # Ground truth
    gt = create_matches(s1, s2, s3)

    # Save
    for name, df in [
        ("train_source1.tsv", s1),
        ("train_source2.tsv", s2),
        ("train_source3.tsv", s3),
        ("train_ground_truth.tsv", gt),
    ]:
        df.to_csv(out_dir / name, sep="\t", index=False)
        print(f"  {name}: {len(df)} rows")

    # Also create test split (no ground truth)
    test_s1 = generate_entities(args.n_s1 // 2, "S1")
    test_s2 = generate_entities(args.n_s2 // 2, "S2")
    test_s3 = generate_entities(args.n_s3 // 2, "S3")
    for df, src in [(test_s2, "S2"), (test_s3, "S3")]:
        df["business_name"] = df["business_name"].apply(lambda x: introduce_noise(x, 0.4))
        df["business_address"] = df["business_address"].apply(lambda x: introduce_noise(x, 0.4))

    for name, df in [
        ("test_source1.tsv", test_s1),
        ("test_source2.tsv", test_s2),
        ("test_source3.tsv", test_s3),
    ]:
        df.to_csv(out_dir / name, sep="\t", index=False)
        print(f"  {name}: {len(df)} rows")

    print(f"\n✅ Sample data written to {out_dir}")
    print(f"Test with: python run_pipeline.py --config config.yaml --split train --data-dir {out_dir}")


if __name__ == "__main__":
    main()

---
