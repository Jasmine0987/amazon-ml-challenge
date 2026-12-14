#!/usr/bin/env python3
"""
Amazon ML Entity Resolution — One-Command Pipeline Runner

Usage:
    python run_pipeline.py --split test                    # full test run
    python run_pipeline.py --split train --limit-s1 50000  # training sample
    python run_pipeline.py --split test --threshold 0.7    # override threshold
    python run_pipeline.py --dry-run                       # validate setup only
"""
import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import yaml
from tqdm import tqdm

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from common import ROOT, DATA_DIR, NORM_DIR, CAND_DIR, MODEL_DIR, OUT_DIR
import normalize
import build_candidates
import train_matcher
import generate_submission


class Pipeline:
    def __init__(self, config: dict, dry_run: bool = False):
        self.cfg = config
        self.dry_run = dry_run
        self.start_time = time.time()
        self._setup_logging()
        self._setup_paths()

    def _setup_logging(self):
        log_cfg = self.cfg.get("logging", {})
        logging.basicConfig(
            level=getattr(logging, log_cfg.get("level", "INFO")),
            format=log_cfg.get("format", "%(asctime)s | %(levelname)-8s | %(message)s"),
            datefmt=log_cfg.get("date_format", "%H:%M:%S"),
        )
        self.log = logging.getLogger("pipeline")

    def _setup_paths(self):
        p = self.cfg["paths"]
        # Allow override via ER_ROOT env var (existing behavior)
        import os
        root = Path(os.environ.get("ER_ROOT", ROOT))
        self.data_dir = root / p["data_dir"]
        self.norm_dir = root / p["work_dir"] / "normalized"
        self.cand_dir = root / p["work_dir"] / "candidates"
        self.model_dir = root / p["model_dir"]
        self.out_dir = root / p["output_dir"]

        for d in (self.norm_dir, self.cand_dir, self.model_dir, self.out_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _done_file(self, stage: str) -> Path:
        return self.cand_dir.parent / f".{stage}.done"

    def _is_done(self, stage: str) -> bool:
        return self.cfg.get("resumable", True) and self._done_file(stage).exists()

    def _mark_done(self, stage: str):
        if self.cfg.get("resumable", True):
            self._done_file(stage).write_text(str(time.time()))

    def _run_stage(self, name: str, func, *args, **kwargs):
        if self._is_done(name):
            self.log.info(f"⏭  Skipping {name} (already complete)")
            return
        self.log.info(f"▶  Starting {name}...")
        t0 = time.time()
        if not self.dry_run:
            func(*args, **kwargs)
        self._mark_done(name)
        self.log.info(f"✅  {name} done in {time.time() - t0:.1f}s")

    def validate_inputs(self):
        """Check all required files exist before running."""
        self.log.info("Validating inputs...")
        split = self.cfg["pipeline"]["split"]
        required = [f"{split}_source{i}.tsv" for i in (1, 2, 3)]
        if split == "train":
            required.append("train_ground_truth.tsv")

        missing = [f for f in required if not (self.data_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing required files in {self.data_dir}:\n  " + "\n  ".join(missing)
            )
        self.log.info(f"✅ All {len(required)} input files found")

    def run(self):
        p = self.cfg["pipeline"]
        split = p["split"]
        k = p["k_candidates"]
        limit = p.get("limit_s1")
        threshold = p["threshold"]
        house_num = p["house_number_features"]

        self.validate_inputs()

        # Stage 1: Normalize
        self._run_stage(
            "normalize_train" if split == "train" else "normalize_test",
            self._run_normalize,
            split,
        )

        # Stage 2: Build Candidates
        self._run_stage(
            f"candidates_{split}",
            self._run_build_candidates,
            split, k, limit,
        )

        # Stage 3: Train Matcher (only for train split, or if model missing)
        model_path = self.model_dir / "matcher_lgbm.txt"
        if split == "train" or not model_path.exists():
            self._run_stage(
                "train_matcher",
                self._run_train_matcher,
                house_num,
            )

        # Determine threshold
        if threshold == "auto":
            threshold = self._find_best_threshold()
            self.log.info(f"Using auto threshold: {threshold}")

        # Stage 4: Generate Submission
        self._run_stage(
            f"generate_submission_{split}",
            self._run_generate_submission,
            threshold,
        )

        self.log.info(f"🎉 Pipeline complete in {time.time() - self.start_time:.1f}s")
        self.log.info(f"Output: {self.out_dir / 'matching_results.tsv'}")

    def _run_normalize(self, split: str):
        normalize.main([split, "--data-dir", str(self.data_dir)])

    def _run_build_candidates(self, split: str, k: int, limit: Optional[int]):
        args = [split, "--k", str(k)]
        if limit:
            args += ["--limit", str(limit)]
        build_candidates.main(args)

    def _run_train_matcher(self, house_number: bool):
        args = ["--house-number"] if house_number else []
        train_matcher.main(args)

    def _find_best_threshold(self) -> float:
        """Read best threshold from train_matcher summary.json."""
        import json
        summary_path = ROOT / "reports" / "summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                return json.load(f).get("best_threshold", 0.8)
        return 0.8

    def _run_generate_submission(self, threshold: float):
        generate_submission.main(["--threshold", str(threshold)])


def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(
        description="Amazon ML Entity Resolution Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--config", default="config.yaml", help="Path to config YAML")
    ap.add_argument("--split", choices=["train", "test"], help="Override pipeline.split")
    ap.add_argument("--threshold", type=float, help="Override pipeline.threshold")
    ap.add_argument("--k", type=int, help="Override pipeline.k_candidates")
    ap.add_argument("--limit-s1", type=int, help="Override pipeline.limit_s1")
    ap.add_argument("--house-number", action="store_true", help="Enable house-number features")
    ap.add_argument("--dry-run", action="store_true", help="Validate setup only, don't execute")
    ap.add_argument("--no-resume", action="store_true", help="Ignore .done checkpoints")
    args = ap.parse_args()

    config = load_config(Path(args.config))

    # CLI overrides
    if args.split:
        config["pipeline"]["split"] = args.split
    if args.threshold is not None:
        config["pipeline"]["threshold"] = args.threshold
    if args.k:
        config["pipeline"]["k_candidates"] = args.k
    if args.limit_s1:
        config["pipeline"]["limit_s1"] = args.limit_s1
    if args.house_number:
        config["pipeline"]["house_number_features"] = True
    if args.no_resume:
        config["resumable"] = False

    pipeline = Pipeline(config, dry_run=args.dry_run)
    try:
        pipeline.run()
    except FileNotFoundError as e:
        pipeline.log.error(f"❌ {e}")
        sys.exit(1)
    except Exception as e:
        pipeline.log.exception(f"❌ Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

---
