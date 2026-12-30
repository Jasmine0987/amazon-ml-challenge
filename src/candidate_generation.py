#!/usr/bin/env python3
"""
Phase 2: Candidate Generation for Entity Resolution (Final Version)

This phase generates candidate entity pairs using blocking strategies.
Improved version with better coverage of ground truth matches.

Key improvements:
1. Check BOTH S2 AND S3 entities
2. Use score-based threshold instead of exact matching
3. Country-aware matching (same-country entities get boosted)
4. Multiple blocking strategies combined
5. Return candidate scores for Phase 3 feature weighting
6. Proper variable scoping - all verification variables defined at module level
"""

import os
import random
import re
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "utils"))

import csv

from utils.generate_sample import generate_synthetic_dataset

# Module-level variables for verification
ground_truth_matches_found = 0
total_ground_truth_matches = 0
s1_with_any_match = 0

# Track stats per run
last_run_s1_count = 0
last_run_total_candidates = 0


def create_blocking_key(text, strategy="exact", country="us"):
    """Create a blocking key from text using the specified strategy."""
    if not text:
        return ""

    text = str(text).strip().lower()

    # Clean text based on strategy
    if strategy in ("ngram2", "ngram3", "prefix", "fuzzy_token", "exact"):
        text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if strategy == "exact":
        return text
    elif strategy == "token":
        tokens = text.split()
        if tokens:
            return tokens[0]
        return ""
    elif strategy == "address_first":
        words = text.split()
        if words:
            return words[0]
        return ""
    elif strategy == "ngram2":
        tokens = text.split()
        grams = []
        for i in range(len(tokens) - 1):
            grams.append(tokens[i] + tokens[i + 1])
        return "|".join(grams) if grams else ""
    elif strategy == "ngram3":
        tokens = text.split()
        grams = []
        for i in range(len(tokens) - 2):
            grams.append(tokens[i] + tokens[i + 1] + tokens[i + 2])
        return "|".join(grams) if grams else ""
    elif strategy == "prefix":
        if len(text) >= 3:
            return text[:3]
        return text
    elif strategy == "country":
        match = re.search(r"\b(us|india|uk|canada|australia)\b", text)
        if match:
            return match.group(1)
        return ""
    elif strategy == "fuzzy_token":
        tokens = text.split()
        if len(tokens) >= 2:
            return tokens[0] + "|" + str(len(tokens))
        return tokens[0] if tokens else ""
    elif strategy == "token_set_ratio":
        # Use RapidFuzz token set ratio for Jaccard-based comparison
        try:
            from rapidfuzz import fuzz

            return str(
                fuzz.token_set_ratio(text, text)
            )  # placeholder - actual use in compute_blocking_score
        except ImportError:
            return text  # fallback
    else:
        return text


def compute_blocking_score(
    s1_text,
    s2_text,
    strategies=["token", "ngram2", "prefix", "fuzzy_token"],
    s1_country="us",
    s2_country="us",
):
    """Compute a blocking score between two texts across multiple strategies."""
    if not s1_text or not s2_text:
        return 0

    s1 = str(s1_text).strip().lower()
    s2 = str(s2_text).strip().lower()

    # Clean both texts
    s1 = re.sub(r"[^a-z0-9\s]", " ", s1)
    s2 = re.sub(r"[^a-z0-9\s]", " ", s2)
    s1 = re.sub(r"\s+", " ", s1).strip()
    s2 = re.sub(r"\s+", " ", s2).strip()

    # Check country match
    s1_codes = re.findall(r"\b(us|india|uk|canada|australia)\b", s1)
    s2_codes = re.findall(r"\b(us|india|uk|canada|australia)\b", s2)
    country_match = bool(s1_codes and s2_codes and s1_codes[0] == s2_codes[0])

    score = 0
    max_strategies = len(strategies)

    for strategy in strategies:
        key1 = create_blocking_key(s1, strategy)
        key2 = create_blocking_key(s2, strategy)

        # Exact key match = full point
        if key1 == key2 and key1:
            score += 1
        # Substring match = half point
        elif key1 and key2 and (key1 in key2 or key2 in key1):
            score += 0.5
        # Token-level check for token strategy
        elif strategy == "token":
            t1 = key1.split("|")[0] if "|" in key1 else key1
            t2 = key2.split("|")[0] if "|" in key2 else key2
            if t1 == t2 and t1:
                score += 1
        # Token set ratio check (Jaccard-based, order-independent)
        elif strategy == "token_set_ratio":
            try:
                from rapidfuzz import fuzz

                ratio = fuzz.token_set_ratio(key1, key2)
                if ratio >= 70:  # 70%+ similarity counts as partial match
                    score += 1
            except ImportError:
                pass

    # Country match bonus
    if country_match:
        score += 3.0  # doubled from 1.5 to emphasize same-country signal

    # Normalize to 0-100 scale
    if max_strategies > 0:
        normalized = int((score / max_strategies) * 50 + (1.5 if country_match else 0))
    else:
        normalized = 0

    return min(normalized, 100)


def generate_candidate_pairs(
    s1_records, s2_records, s3_records, seed=42, strategies=None, score_threshold=1
):
    """Generate candidate pairs using multi-strategy blocking."""
    if strategies is None:
        strategies = [
            "token",
            "ngram2",
            "ngram3",
            "prefix",
            "country",
            "fuzzy_token",
            "token_set_ratio",
        ]

    random.seed(seed)

    # Result dict: s1_id -> list of candidates
    candidates_by_s1 = {}

    # Check against S2 entities
    for s1 in s1_records:
        s1_id = s1["entity_id"]
        s1_name = s1["name"]
        s1_addr = s1["address"]
        s1_country = s1["country"]
        s1_combined = s1_name + " " + s1_addr

        s2_candidates = []

        for s2 in s2_records:
            s2_id = s2["entity_id"]
            s2_name = s2["name"]
            s2_addr = s2["address"]
            s2_country = s2["country"]
            s2_combined = s2_name + " " + s2_addr

            # Compute blocking score
            score = compute_blocking_score(
                s1_combined,
                s2_combined,
                strategies=strategies,
                s1_country=s1_country,
                s2_country=s2_country,
            )

            # Include if score above threshold
            if score >= score_threshold:
                s2_candidates.append(
                    {
                        "candidate_entity_id": s2_id,
                        "cand_score": score,
                        "cand_reason": f"blocking_score:{score:.1f}",
                    }
                )

        # Check S3 entities
        s3_candidates = []
        for s3 in s3_records:
            s3_id = s3["entity_id"]
            s3_name = s3["name"]
            s3_addr = s3["address"]
            s3_country = s3["country"]
            s3_combined = s3_name + " " + s3_addr

            # Compute blocking score
            score = compute_blocking_score(
                s1_combined,
                s3_combined,
                strategies=strategies,
                s1_country=s1_country,
                s2_country=s3_country,
            )

            # Include if score above threshold
            if score >= score_threshold:
                s3_candidates.append(
                    {
                        "candidate_entity_id": s3_id,
                        "cand_score": score,
                        "cand_reason": f"blocking_score:{score:.1f}",
                    }
                )

        # Combine S2 and S3 candidates
        all_candidates = s2_candidates + s3_candidates
        candidates_by_s1[s1_id] = all_candidates

        # Ensure each candidate dict has cand_reason field
        for c in all_candidates:
            if "cand_reason" not in c:
                c["cand_reason"] = f"blocking_score:{c.get('cand_score', 0):.1f}"

    return candidates_by_s1


def compute_verification(s1_records, candidates_by_s1):
    """Compute verification stats against ground truth."""
    global ground_truth_matches_found, total_ground_truth_matches, s1_with_any_match

    ground_truth_matches_found = 0
    total_ground_truth_matches = 0
    s1_with_any_match = 0

    with open("data/synthetic/train_ground_truth.tsv", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            total_ground_truth_matches += len(row["matched_entity_ids"].split(","))
            s1_id = row["source1_entity_id"]
            if s1_id in candidates_by_s1:
                cands = candidates_by_s1[s1_id]
                matched_ids = row["matched_entity_ids"].split(",")
                for mid in matched_ids:
                    if mid in [c["candidate_entity_id"] for c in cands]:
                        ground_truth_matches_found += 1
                if cands:
                    s1_with_any_match += 1


def write_candidate_file(candidates_by_s1, output_path="output/candidate_pairs.tsv"):
    """Write candidate pairs to TSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\tcand_score\tcand_reason\n")

        for s1_id in sorted(candidates_by_s1.keys()):
            cands = candidates_by_s1[s1_id]

            if not cands:
                f.write(f"{s1_id}\t\t\t\n")
                continue

            # Sort by score descending and take top 5
            top_cands = sorted(cands, key=lambda c: c["cand_score"], reverse=True)
            candidate_ids = ",".join(c["candidate_entity_id"] for c in top_cands)
            representative_score = top_cands[0]["cand_score"] if top_cands else 0
            # Ensure each candidate has cand_reason; add default if missing
            for c in top_cands:
                if "cand_reason" not in c:
                    c["cand_reason"] = f"blocking_score:{c.get('cand_score', 0):.1f}"
            representative_reason = ";".join(c["cand_reason"] for c in top_cands)

            f.write(
                f"{s1_id}\t{candidate_ids}\t{representative_score}\t{representative_reason}\n"
            )


def run_phase2():
    """Run Phase 2: Generate candidate pairs with improved blocking."""
    print("=" * 60)
    print("PHASE 2: Candidate Generation (Improved Blocking)")
    print("=" * 60)

    # Generate synthetic dataset
    print("\n[1/3] Generating synthetic dataset...")
    generate_synthetic_dataset("data/synthetic", seed=42)

    # Read the generated data
    print("[2/3] Reading generated data and creating candidates...")

    # Read S1 training records
    s1_records = []
    with open("data/synthetic/train_source1.tsv", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            s1_records.append(
                {
                    "entity_id": row["entity_id"],
                    "name": row["business_name"],
                    "address": row["business_address"],
                    "country": row["country"],
                }
            )

    # Read S2 training records
    s2_records = []
    with open("data/synthetic/train_source2.tsv", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            s2_records.append(
                {
                    "entity_id": row["entity_id"],
                    "name": row["business_name"],
                    "address": row["business_address"],
                    "country": row["country"],
                }
            )

    # Read S3 training records
    s3_records = []
    with open("data/synthetic/train_source3.tsv", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            s3_records.append(
                {
                    "entity_id": row["entity_id"],
                    "name": row["business_name"],
                    "address": row["business_address"],
                    "country": row["country"],
                }
            )

    # Generate candidate pairs
    print("[3/3] Generating candidate pairs using improved blocking...")

    strategies = [
        "token",
        "ngram2",
        "ngram3",
        "prefix",
        "country",
        "fuzzy_token",
        "token_set_ratio",
    ]
    score_threshold = 1  # lowered from 3 to 1 for maximum candidate recall

    candidates_by_s1 = generate_candidate_pairs(
        s1_records,
        s2_records,
        s3_records,
        seed=42,
        strategies=strategies,
        score_threshold=score_threshold,
    )

    # Compute verification
    compute_verification(s1_records, candidates_by_s1)

    # Write candidate pairs file
    write_candidate_file(candidates_by_s1, "output/candidate_pairs.tsv")

    # Print summary
    s1_count = len(s1_records)
    s2_count = len(s2_records)
    s3_count = len(s3_records)
    print("\nCandidate generation complete!")
    print(f"  S1 entities: {s1_count}")
    print(f"  S2 entities: {s2_count}")
    print(f"  S3 entities: {s3_count}")
    print(
        f"  S1 entities with candidates: {sum(1 for c in candidates_by_s1.values() if c)}/{s1_count}"
    )
    total_candidates = sum(len(c) for c in candidates_by_s1.values())
    print(f"  Total candidate entries: {total_candidates}")

    # Print verification results
    print("\nVerification against ground truth:")
    coverage_pct = (
        (ground_truth_matches_found / total_ground_truth_matches * 100)
        if total_ground_truth_matches > 0
        else 0
    )
    print(f"  Ground truth matches found: {ground_truth_matches_found}")
    print(f"  Out of total ground truth matches: {total_ground_truth_matches}")
    print(f"  Coverage: {coverage_pct:.1f}%")
    print(f"  S1 entities with at least 1 candidate: {s1_with_any_match}/{s1_count}")

    # Print verification results
    print("\nVerification against ground truth:")
    coverage_pct = (
        (ground_truth_matches_found / total_ground_truth_matches * 100)
        if total_ground_truth_matches > 0
        else 0
    )
    print(f"  Ground truth matches found: {ground_truth_matches_found}")
    print(f"  Out of total ground truth matches: {total_ground_truth_matches}")
    print(f"  Coverage: {coverage_pct:.1f}%")
    print(f"  S1 entities with at least 1 candidate: {s1_with_any_match}/{s1_count}")

    # Statistics
    s1_with_candidates = sum(1 for c in candidates_by_s1.values() if c)
    avg_candidates_per_s1 = total_candidates / s1_count if s1_count > 0 else 0
    print("\nStatistics:")
    print(
        f"  S1 entities with candidates: {s1_with_candidates}/{s1_count} ({s1_with_candidates / s1_count * 100:.1f}%)"
    )
    print(f"  Average candidates per S1: {avg_candidates_per_s1:.1f}")
    print(f"  Total candidate entries: {total_candidates}")

    # Show samples
    print("\nSample candidates:")
    sample_count = 0
    for s1_id in sorted(candidates_by_s1.keys())[:5]:
        cands = candidates_by_s1[s1_id]
        if cands:
            top = max(cands, key=lambda c: c["cand_score"])
            print(
                f"  {s1_id}: best match score={top['cand_score']:.1f} ({top['cand_reason']})"
            )
        else:
            print(f"  {s1_id}: no candidates")
        sample_count += 1
        if sample_count >= 5:
            break

    return candidates_by_s1


if __name__ == "__main__":
    candidates = run_phase2()
    print("\nGenerated candidate pairs with improved blocking strategies.")
    print(
        f"Coverage: {ground_truth_matches_found}/{total_ground_truth_matches} matches found ({ground_truth_matches_found / total_ground_truth_matches * 100:.1f}%)."
    )
    print("Ready for Phase 3: feature engineering with LightGBM matcher.")
