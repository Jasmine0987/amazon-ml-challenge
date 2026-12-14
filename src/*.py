```python
# Example for normalize.py - add to main():
def main():
    ap = argparse.ArgumentParser(...)
    # ... existing args ...
    a = ap.parse_args()

    # VALIDATION: Check input files exist
    from pathlib import Path
    data_dir = Path(a.data_dir)
    for i in (1, 2, 3):
        f = data_dir / f"{a.split}_source{i}.tsv"
        if not f.exists():
            raise FileNotFoundError(f"Required file not found: {f}")

    NORM_DIR.mkdir(parents=True, exist_ok=True)
    # ... rest unchanged

Apply similar to build_candidates.py, train_matcher.py, generate_submission.py.

---
