

"""Generate deterministic synthetic datasets for entity resolution testing."""

import argparse
import csv
import random
from pathlib import Path

from faker import Faker

SEED = 42
NUM_S1_ENTITIES = 500
NUM_S2_ENTITIES = 500
NUM_S3_ENTITIES = 500

COUNTRIES = ["us", "india", "uk", "canada", "australia"]

STOPWORDS = {
    "the", "and", "for", "inc", "llc", "ltd", "limited",
    "company", "corp", "corporation", "co", "corporate",
    "group", "services", "service", "solutions", "solution",
    "international", "india", "usa", "us",
}

SOURCE_HEADER = [
    "entity_id",
    "business_name",
    "business_address",
    "country",
]

GROUND_TRUTH_HEADER = [
    "source1_entity_id",
    "matched_entity_ids",
]


def clean(text):
    """Normalize generated text."""
    import re

    if not text:
        return ""

    text = str(text).strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def generate_deterministic_name(seed_base, suffix="", country="us"):
    """Generate a deterministic business name."""
    fake = Faker()
    fake.seed_instance(seed_base)
    name = clean(fake.company())

    if suffix:
        name = f"{name} {suffix}"

    return clean(name)


def generate_deterministic_address(seed_base, suffix="", country="us"):
    """Generate a deterministic street address."""
    fake = Faker()
    fake.seed_instance(seed_base + 1000)
    address = clean(fake.street_address())

    if suffix:
        address = f"{address} {suffix}"

    return clean(address)


def add_typo(text, seed_offset=0):
    """Add one deterministic character typo."""
    rng = random.Random(seed_offset)
    words = text.split()

    eligible = [i for i, word in enumerate(words) if len(word) > 2]
    if not eligible:
        return text

    word_index = rng.choice(eligible)
    word = list(words[word_index])
    char_index = rng.randrange(len(word))

    original = word[char_index]
    replacement = "x" if original != "x" else "z"
    word[char_index] = replacement
    words[word_index] = "".join(word)

    return " ".join(words)


def add_abbreviation(text, stopwords=STOPWORDS):
    """Abbreviate selected words while retaining a readable name."""
    words = text.split()
    result = []

    for word in words:
        if len(word) > 3 and word not in stopwords:
            result.append(word[0] + word[-1])
        else:
            result.append(word)

    return " ".join(result)


def reverse_word_order(text):
    """Reverse the order of words."""
    return " ".join(reversed(text.split()))


def construct_ground_truth(s1_id, s2_matches=None, s3_matches=None):
    """Return the union of the true S2 and S3 matches."""
    matches = set(s2_matches or [])
    matches.update(s3_matches or [])
    return matches


def _make_identity(index, seed):
    """Create one canonical business and its two source variations."""
    fake = Faker()
    fake.seed_instance(seed + index)

    canonical_name = clean(fake.company())
    canonical_address = clean(fake.street_address())
    rng = random.Random(seed + index + 50000)

    country = rng.choice(COUNTRIES)

    s2_name = add_typo(
        add_abbreviation(canonical_name),
        seed + index + 100000,
    )
    s2_address = add_typo(
        canonical_address,
        seed + index + 110000,
    )

    s3_name = add_abbreviation(reverse_word_order(canonical_name))
    s3_address = add_typo(
        reverse_word_order(canonical_address),
        seed + index + 120000,
    )

    return {
        "entity_id": f"BUS-{index:06d}",
        "canonical_name": canonical_name,
        "canonical_address": canonical_address,
        "country": country,
        "s2_name": s2_name,
        "s2_address": s2_address,
        "s3_name": s3_name,
        "s3_address": s3_address,
    }


def _make_negative(source, partition, index, seed):
    """Create an unrelated record with deterministic values."""
    source_number = 2 if source == "S2" else 3
    fake = Faker()
    fake.seed_instance(seed + source_number * 1_000_000 + index)

    name = clean(fake.company())
    address = clean(fake.street_address())

    # The explicit marker prevents a negative from accidentally being
    # identical to a generated positive business name.
    name = f"unrelated {partition} {source.lower()} {index} {name}"

    return {
        "entity_id": f"{source}-{partition}-{index:06d}",
        "business_name": name,
        "business_address": address,
        "country": "us",
    }


def _write_tsv(path, header, rows):
    """Write dictionaries to a tab-separated file."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=header,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _generate_partition(identities, partition, n_s2, n_s3, seed):
    """Generate the three source files and ground truth for one split."""
    s1_rows = []
    s2_rows = []
    s3_rows = []
    ground_truth_rows = []

    for identity in identities:
        s1_rows.append({
            "entity_id": identity["entity_id"],
            "business_name": identity["canonical_name"],
            "business_address": identity["canonical_address"],
            "country": identity["country"],
        })

    # The first len(identities) records are genuine matches.
    # Remaining records are independently generated negatives.
    for index in range(n_s2):
        if index < len(identities):
            identity = identities[index]
            s2_rows.append({
                "entity_id": f"S2-{partition}-{index:06d}",
                "business_name": identity["s2_name"],
                "business_address": identity["s2_address"],
                "country": identity["country"],
            })
        else:
            s2_rows.append(
                _make_negative("S2", partition, index, seed)
            )

    for index in range(n_s3):
        if index < len(identities):
            identity = identities[index]
            s3_rows.append({
                "entity_id": f"S3-{partition}-{index:06d}",
                "business_name": identity["s3_name"],
                "business_address": identity["s3_address"],
                "country": identity["country"],
            })
        else:
            s3_rows.append(
                _make_negative("S3", partition, index, seed)
            )

    for index, identity in enumerate(identities):
        s2_id = f"S2-{partition}-{index:06d}"
        s3_id = f"S3-{partition}-{index:06d}"

        ground_truth_rows.append({
            "source1_entity_id": identity["entity_id"],
            "matched_entity_ids": f"{s2_id},{s3_id}",
        })

    return s1_rows, s2_rows, s3_rows, ground_truth_rows


def generate_synthetic_dataset(
    output_dir,
    seed=SEED,
    n_s1=None,
    n_s2=None,
    n_s3=None,
):
    """Generate disjoint train/test synthetic entity-resolution datasets.

    n_s1 is the total number of canonical identities.
    n_s2 and n_s3 are the record counts in EACH split's corresponding source.
    Each S1 receives one positive match in S2 and one in S3.
    Remaining S2/S3 records are negatives.
    """
    n_s1 = NUM_S1_ENTITIES if n_s1 is None else n_s1
    n_s2 = NUM_S2_ENTITIES if n_s2 is None else n_s2
    n_s3 = NUM_S3_ENTITIES if n_s3 is None else n_s3

    for name, value in (
        ("n_s1", n_s1),
        ("n_s2", n_s2),
        ("n_s3", n_s3),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer.")
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    if n_s1 < 2:
        raise ValueError("n_s1 must be at least 2 to create train and test splits.")

    train_count = n_s1 // 2
    test_count = n_s1 - train_count

    if n_s2 < max(train_count, test_count):
        raise ValueError(
            "n_s2 must be at least the larger split's S1 count "
            f"({max(train_count, test_count)})."
        )

    if n_s3 < max(train_count, test_count):
        raise ValueError(
            "n_s3 must be at least the larger split's S1 count "
            f"({max(train_count, test_count)})."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    identities = [
        _make_identity(index, seed)
        for index in range(n_s1)
    ]

    train_identities = identities[:train_count]
    test_identities = identities[train_count:]

    partitions = {
        "train": (train_identities, n_s2, n_s3),
        "test": (test_identities, n_s2, n_s3),
    }

    for partition, (split_identities, s2_count, s3_count) in partitions.items():
        s1_rows, s2_rows, s3_rows, gt_rows = _generate_partition(
            split_identities,
            partition.upper(),
            s2_count,
            s3_count,
            seed,
        )

        _write_tsv(
            output_path / f"{partition}_source1.tsv",
            SOURCE_HEADER,
            s1_rows,
        )
        _write_tsv(
            output_path / f"{partition}_source2.tsv",
            SOURCE_HEADER,
            s2_rows,
        )
        _write_tsv(
            output_path / f"{partition}_source3.tsv",
            SOURCE_HEADER,
            s3_rows,
        )
        _write_tsv(
            output_path / f"{partition}_ground_truth.tsv",
            GROUND_TRUTH_HEADER,
            gt_rows,
        )

    print("Synthetic dataset generated successfully.")
    print(f"  Train S1 identities: {len(train_identities)}")
    print(f"  Test S1 identities:  {len(test_identities)}")
    print(f"  S2 records per split: {n_s2}")
    print(f"  S3 records per split: {n_s3}")
    print(f"  Train S2 negatives: {n_s2 - len(train_identities)}")
    print(f"  Test S2 negatives:  {n_s2 - len(test_identities)}")
    print(f"  Train S3 negatives: {n_s3 - len(train_identities)}")
    print(f"  Test S3 negatives:  {n_s3 - len(test_identities)}")
    print(f"  Output directory: {output_path.resolve()}")


def generate_sample_command(args=None):
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate a synthetic entity-resolution dataset."
    )
    parser.add_argument("--n-s1", type=int, default=NUM_S1_ENTITIES)
    parser.add_argument(
        "--n-s2",
        type=int,
        default=NUM_S2_ENTITIES,
        help="Number of S2 records in each split.",
    )
    parser.add_argument(
        "--n-s3",
        type=int,
        default=NUM_S3_ENTITIES,
        help="Number of S3 records in each split.",
    )
    parser.add_argument("--output", default="data/synthetic")
    parser.add_argument("--seed", type=int, default=SEED)

    parsed = parser.parse_args(args)

    generate_synthetic_dataset(
        parsed.output,
        seed=parsed.seed,
        n_s1=parsed.n_s1,
        n_s2=parsed.n_s2,
        n_s3=parsed.n_s3,
    )


if __name__ == "__main__":
    generate_sample_command()