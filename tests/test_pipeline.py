"""Quick smoke test: run pipeline on tiny synthetic data."""
import subprocess
import sys
from pathlib import Path


def test_sample_pipeline():
    """Generate sample data, run pipeline, verify outputs exist."""
    # 1. Generate sample data
    result = subprocess.run([
        sys.executable, "utils/generate_sample.py",
        "--out", "data/sample_test",
        "--n-s1", "50",
        "--n-s2", "100",
        "--n-s3", "100",
    ], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
    assert result.returncode == 0, f"Sample gen failed: {result.stderr}"

    # 2. Run pipeline (train split, small)
    result = subprocess.run([
        sys.executable, "run_pipeline.py",
        "--config", "config.yaml",
        "--split", "train",
        "--limit-s1", "50",
        "--k", "10",
    ], capture_output=True, text=True, cwd=Path(__file__).parent.parent, timeout=120)
    assert result.returncode == 0, f"Pipeline failed: {result.stderr}"

    # 3. Verify outputs
    out_dir = Path("output")
    assert (out_dir / "matching_results.tsv").exists()
    assert (out_dir / "candidate_pairs.tsv").exists()

    # 4. Check format
    matching = pd.read_csv(out_dir / "matching_results.tsv", sep="\t")
    assert "source1_entity_id" in matching.columns
    assert "matched_entity_ids" in matching.columns
    assert len(matching) == 50

    print("✅ Smoke test passed")


if __name__ == "__main__":
    import pandas as pd
    test_sample_pipeline()

---
