

#!/usr/bin/env python3
"""Validate entity-resolution outputs against actual ground-truth pairs."""

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent


def read_tsv(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def split_ids(value):
    return {
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    }


def validate(matching_path, candidates_path, ground_truth_path, output_dir):
    errors = []

    matching_path = Path(matching_path)
    candidates_path = Path(candidates_path)
    ground_truth_path = Path(ground_truth_path)
    output_dir = Path(output_dir)

    expected_matching = [
        "source1_entity_id",
        "matched_entity_id",
        "score",
    ]

    expected_candidates = [
        "source1_entity_id",
        "candidate_entity_ids",
        "cand_score",
        "cand_reason",
    ]

    for path in (matching_path, candidates_path, ground_truth_path):
        if not path.is_file():
            errors.append(f"Required file not found: {path}")

    if errors:
        return {"submission_ready": False, "errors": errors}

    matching = read_tsv(matching_path)
    candidates = read_tsv(candidates_path)
    ground_truth = read_tsv(ground_truth_path)

    if list(matching.columns) != expected_matching:
        errors.append(
            f"Matching columns must be {expected_matching}; "
            f"found {list(matching.columns)}"
        )

    if list(candidates.columns) != expected_candidates:
        errors.append(
            f"Candidate columns must be {expected_candidates}; "
            f"found {list(candidates.columns)}"
        )

    required_gt = {"source1_entity_id", "matched_entity_ids"}

    if not required_gt.issubset(ground_truth.columns):
        errors.append(
            f"Ground truth must contain columns {sorted(required_gt)}"
        )

    if errors:
        return {"submission_ready": False, "errors": errors}

    if matching.empty:
        errors.append("Matching results file is empty.")

    if matching["source1_entity_id"].eq("").any():
        errors.append("Matching results contain empty S1 IDs.")

    if matching["matched_entity_id"].eq("").any():
        errors.append("Matching results contain empty matched IDs.")

    if matching.duplicated(
        subset=["source1_entity_id", "matched_entity_id"]
    ).any():
        errors.append("Matching results contain duplicate entity pairs.")

    try:
        pd.to_numeric(matching["score"], errors="raise")
    except (ValueError, TypeError):
        errors.append("Matching score column contains non-numeric values.")

    match_counts = matching.groupby("source1_entity_id").size()

    if (match_counts > 2).any():
        errors.append("Some S1 entities have more than two predicted matches.")

    if candidates["source1_entity_id"].eq("").any():
        errors.append("Candidate file contains empty S1 IDs.")

    if candidates["source1_entity_id"].duplicated().any():
        errors.append("Candidate file contains duplicate S1 rows.")

    if candidates["cand_reason"].eq("").any():
        errors.append("Candidate file contains missing cand_reason values.")

    try:
        pd.to_numeric(candidates["cand_score"], errors="raise")
    except (ValueError, TypeError):
        errors.append("Candidate cand_score contains non-numeric values.")

    true_pairs = set()

    for row in ground_truth.itertuples(index=False):
        s1_id = row.source1_entity_id

        for matched_id in split_ids(row.matched_entity_ids):
            true_pairs.add((s1_id, matched_id))

    predicted_pairs = set(
        zip(
            matching["source1_entity_id"],
            matching["matched_entity_id"],
        )
    )

    candidate_pairs = set()

    for row in candidates.itertuples(index=False):
        for candidate_id in split_ids(row.candidate_entity_ids):
            candidate_pairs.add((row.source1_entity_id, candidate_id))

    correct_pairs = true_pairs & predicted_pairs
    candidate_hits = true_pairs & candidate_pairs

    tp = len(correct_pairs)
    fp = len(predicted_pairs - true_pairs)
    fn = len(true_pairs - predicted_pairs)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    candidate_recall = (
        len(candidate_hits) / len(true_pairs)
        if true_pairs
        else 0.0
    )

    true_s1_ids = set(ground_truth["source1_entity_id"])
    predicted_s1_ids = set(matching["source1_entity_id"])

    s1_with_correct_match = {
        s1_id for s1_id, _ in correct_pairs
    }

    metrics = {
        "ground_truth_pairs": len(true_pairs),
        "predicted_pairs": len(predicted_pairs),
        "correct_predicted_pairs": tp,
        "false_positive_pairs": fp,
        "false_negative_pairs": fn,
        "matching_precision": round(precision, 6),
        "matching_recall": round(recall, 6),
        "matching_f1": round(f1, 6),
        "candidate_recall": round(candidate_recall, 6),
        "ground_truth_s1_entities": len(true_s1_ids),
        "predicted_s1_entities": len(predicted_s1_ids),
        "s1_entities_with_at_least_one_correct_match": len(
            s1_with_correct_match
        ),
    }

    summary = {
        "matching_valid": not errors,
        "candidates_valid": not errors,
        "submission_ready": not errors,
        "errors": errors,
        "metrics": metrics,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_path = reports_dir / "summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL VALIDATION ==========")
    print(f"Format errors: {len(errors)}")

    for error in errors:
        print(f"ERROR: {error}")

    print("\n========== ACTUAL MATCHING METRICS ==========")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"\nReport saved to: {summary_path}")
    print(f"Submission format valid: {not errors}")

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--matching",
        default=str(ROOT / "output" / "matching_results.tsv"),
    )

    parser.add_argument(
        "--candidates",
        default=str(ROOT / "output" / "candidate_pairs.tsv"),
    )

    parser.add_argument(
        "--ground-truth",
        default=str(
            ROOT / "data" / "synthetic" / "train_ground_truth.tsv"
        ),
    )

    parser.add_argument(
        "--output",
        default=str(ROOT / "output"),
    )

    args = parser.parse_args()

    summary = validate(
        args.matching,
        args.candidates,
        args.ground_truth,
        args.output,
    )

    raise SystemExit(
        0 if summary["submission_ready"] else 1
    )


if __name__ == "__main__":
    main()

