"""Entity Resolution Pipeline Orchestration.

Two-mode pipeline: training (full pipeline) and test/submission (inference only).

Usage:
    python run_pipeline.py train          # Full training pipeline
    python run_pipeline.py test           # Test/inference pipeline
    python run_pipeline.py --help         # Show all options
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

from config import (
    CAND_DIR, DATA_DIR, MODEL_DIR, NORM_DIR, OUT_DIR, REPORT_DIR,
    CHUNK_SIZE, TRAIN_CANDIDATE_K, TEST_CANDIDATE_K,
    DEFAULT_THRESHOLD, HOUSE_NUMBER_DEFAULT,
    LGBM_PARAMS, BLOCKING, EXPERIMENTS
)
from common import (
    ER_ROOT, find_data_file, iter_s1_chunks, load_lookup,
    normalize_text, TEXT_COLS, CHUNK as COMMON_CHUNK
)
from normalize import process
from build_candidates import build_index, generate
from train_matcher import main as train_main
from generate_submission import main as gen_main
from validate_submission import main as val_main


def cmd_train(args):
    """Run the full training pipeline."""
    print("=" * 60)
    print("ENTITY RESOLUTION PIPELINE - TRAIN MODE")
    print("=" * 60)

    # Resolve paths
    root = ER_ROOT or Path.cwd()
    data_dir = root / args.data_dir if not os.path.isabs(args.data_dir) else Path(args.data_dir)
    work_dir = root / args.work_dir if not os.path.isabs(args.work_dir) else Path(args.work_dir)

    # Stage 1: Validate input data
    print("\n[1/7] Validating training data...")
    validate_training_data(data_dir)

    # Stage 2: Normalize training files
    print("\n[2/7] Normalizing training files...")
    process("train", str(data_dir))

    # Stage 3: Generate training candidates
    print("\n[3/7] Generating training candidates...")
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    idx2, idx3 = build_index(root / "work/normalized/train_source2_normalized.tsv"), \
                 build_index(root / "work/normalized/train_source3_normalized.tsv")
    generate(
        root / "work/normalized/train_source1_normalized.tsv",
        idx2, idx3,
        CAND_DIR / "candidates_train.tsv.gz",
        TEST_CANDIDATE_K if args.test_mode else TRAIN_CANDIDATE_K,
        args.limit
    )

    # Stage 4: Build training features
    print("\n[4/7] Building training features...")
    from train_matcher import main as train_main_inner
    # Build CLI argument list for train_main_inner (which uses argparse)
    cand_path = str(CAND_DIR / "candidates_train.tsv.gz")
    argv_save = sys.argv  # type: ignore[assignment]  # noqa: F821
    sys.argv = [
        "train_matcher.py",
        f"--candidates={cand_path}",
        f"--train-k={args.train_k}",
        f"--eval-k={args.eval_k}",
        "--house-number" if args.house_number else "",
        f"--seed={args.seed}",
    ]
    # Filter out empty strings
    sys.argv = [a for a in sys.argv if a]
    try:
        train_main_inner()
    finally:
        sys.argv = argv_save  # type: ignore[assignment]  # noqa: F821

    # Stage 5: Train the LightGBM matcher
    print("\n[5/7] Training LightGBM matcher...")
    # Already done in Stage 4

    # Stage 6: Validation
    print("\n[6/7] Running validation...")
    # Already done in Stage 4 (threshold sweep and summary)

    # Stage 7: Save results
    print("\n[7/7] Saving experiment results...")
    summary_path = REPORT_DIR / "summary.json"
    if summary_path.exists():
        print(f"  Summary already saved to {summary_path}")

    print("\nTraining pipeline complete!")
    print(f"  Model: {MODEL_DIR / 'matcher_lgbm.txt'}")
    print(f"  Reports: {REPORT_DIR}")


def cmd_test(args):
    """Run the test/submission pipeline."""
    print("=" * 60)
    print("ENTITY RESOLUTION PIPELINE - TEST/SUBMISSION MODE")
    print("=" * 60)

    root = ER_ROOT or Path.cwd()
    data_dir = root / args.data_dir if not os.path.isabs(args.data_dir) else Path(args.data_dir)
    work_dir = root / args.work_dir if not os.path.isabs(args.work_dir) else Path(args.work_dir)

    # Stage 1: Validate test data
    print("\n[1/7] Validating test data...")
    validate_test_data(data_dir)

    # Stage 2: Normalize test files
    print("\n[2/7] Normalizing test files...")
    process("test", str(data_dir))

    # Stage 3: Generate test candidates
    print("\n[3/7] Generating test candidates...")
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    idx2, idx3 = build_index(root / "work/normalized/test_source2_normalized.tsv"), \
                 build_index(root / "work/normalized/test_source3_normalized.tsv")
    generate(
        root / "work/normalized/test_source1_normalized.tsv",
        idx2, idx3,
        CAND_DIR / "candidates_test.tsv.gz",
        TEST_CANDIDATE_K,
        args.limit
    )

    # Stage 4: Load trained model
    print("\n[4/7] Loading trained model...")
    model_path = root / args.model if not os.path.isabs(args.model) else Path(args.model)
    if not model_path.exists():
        print(f"  ERROR: Model not found at {model_path}")
        print("  Run 'python run_pipeline.py train' first, or specify --model path.")
        sys.exit(1)
    print(f"  Model: {model_path}")

    # Stage 5: Generate matching results
    print("\n[5/7] Generating matching results...")
    from generate_submission import main as gen_main_inner
    # Build CLI argument list for gen_main_inner (which uses argparse)
    argv_save = sys.argv  # type: ignore[assignment]  # noqa: F821
    sys.argv = [
        "generate_submission.py",
        f"--model={model_path}",
        f"--candidates={CAND_DIR / 'candidates_test.tsv.gz'}",
        f"--threshold={args.threshold}",
        f"--chunk={args.chunk}",
    ]
    # Filter out empty strings
    sys.argv = [a for a in sys.argv if a]
    try:
        gen_main_inner()
    finally:
        sys.argv = argv_save  # type: ignore[assignment]  # noqa: F821

    # Stage 6: Generate candidate pairs
    print("\n[6/7] Generating candidate pairs...")
    # Already done in Stage 5 (generate_submission writes both files)

    # Stage 7: Validate output
    print("\n[7/7] Validating output...")
    val_args = argparse.Namespace()
    val_args.matching = str(OUT_DIR / "matching_results.tsv")
    val_args.candidate = str(OUT_DIR / "candidate_pairs.tsv")
    val_args.test_dir = str(root / "dataset/test" if not os.path.isabs(args.test_dir) else args.test_dir)
    val_args.check_ids = args.check_ids
    val_main(val_args)

    print("\nTest pipeline complete!")
    print(f"  Output: {OUT_DIR}")
    print(f"  Matching results: {OUT_DIR / 'matching_results.tsv'}")
    print(f"  Candidate pairs: {OUT_DIR / 'candidate_pairs.tsv'}")


def cmd_validate(args):
    """Validate output files."""
    from validate_submission import main as val_main
    val_args = argparse.Namespace()
    val_args.matching = args.matching if args.matching else str(OUT_DIR / "matching_results.tsv")
    val_args.candidate = args.candidate if args.candidate else str(OUT_DIR / "candidate_pairs.tsv")
    val_args.test_dir = args.test_dir if args.test_dir else str(ROOT / "dataset/test" if not os.path.isabs("dataset/test") else "dataset/test")
    val_args.check_ids = args.check_ids
    val_main(val_args)


def validate_training_data(data_dir):
    """Validate that training data exists and has the expected schema."""
    required_files = ["train_source1.tsv", "train_source2.tsv", "train_source3.tsv"]
    for fname in required_files:
        fpath = find_data_file(fname, data_dir)
        if not fpath.exists():
            print(f"  WARNING: {fname} not found at {fpath}")


def validate_test_data(data_dir):
    """Validate that test data exists and has the expected schema."""
    required_files = ["test_source1.tsv"]
    for fname in required_files:
        fpath = find_data_file(fname, data_dir)
        if not fpath.exists():
            print(f"  WARNING: {fname} not found at {fpath}")


def main():
    parser = argparse.ArgumentParser(
        description="Entity Resolution Pipeline Orchestration",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "mode",
        choices=["train", "test", "validate"],
        help="Pipeline mode: train (full pipeline), test (inference), or validate (output validation)"
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Base directory for input data (default: data)"
    )
    parser.add_argument(
        "--work-dir",
        default="work",
        help="Base directory for working files (default: work)"
    )
    parser.add_argument(
        "--model",
        default="models/matcher_lgbm.txt",
        help="Path to trained model (default: models/matcher_lgbm.txt)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="Matching threshold for test mode (default: 0.8)"
    )
    parser.add_argument(
        "--check-ids",
        action="store_true",
        help="Enable ID existence checking in validation"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of S1 entities to process (for testing)"
    )
    parser.add_argument(
        "--train-k",
        type=int,
        default=100,
        help="Candidates per S1 for training (default: 100)"
    )
    parser.add_argument(
        "--eval-k",
        type=int,
        default=17,
        help="K at which threshold is chosen (default: 17)"
    )
    parser.add_argument(
        "--house-number",
        action="store_true",
        default=False,
        help="Include house-number features"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for reproducibility (default: 1)"
    )
    parser.add_argument(
        "--eval-k",
        type=int,
        default=EXPERIMENTS["eval_k"],
        help="K at which threshold is chosen from config"
    )
    parser.add_argument(
        "--check-test-dir",
        default="dataset/test",
        help="Test directory for validation (default: dataset/test)"
    )

    args = parser.parse_args()

    if args.mode == "train":
        cmd_train(args)
    elif args.mode == "test":
        cmd_test(args)
    elif args.mode == "validate":
        cmd_validate(args)


if __name__ == "__main__":
    main()