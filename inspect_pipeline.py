"""Inspect the entity resolution pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import os
import yaml

# Find root via config.yaml
root = Path.cwd()
for parent in [root] + list(root.parents):
    if (parent / "config.yaml").is_file():
        root = parent
        break

# Load config
with open(root / "config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

ER_ROOT = root
data_dir = cfg.get("data_dir", "data")
work_dir = cfg.get("work_dir", "work")
normalized_dir = cfg.get("normalized_dir", "work/normalized")
candidates_dir = cfg.get("candidates_dir", "work/candidates")
model_dir = cfg.get("model_dir", "models")
reports_dir = cfg.get("reports_dir", "reports")
output_dir = cfg.get("output_dir", "output")

print("=" * 60)
print("PIPELINE INSPECTION REPORT")
print("=" * 60)
print(f"\nRoot directory: {root}")
print(f"\nConfig values loaded from config.yaml:")
print(f"  data_dir: {data_dir}")
print(f"  work_dir: {work_dir}")
print(f"  normalized_dir: {normalized_dir}")
print(f"  candidates_dir: {candidates_dir}")
print(f"  model_dir: {model_dir}")
print(f"  reports_dir: {reports_dir}")
print(f"  output_dir: {output_dir}")

print(f"\n\nData files check:")
data_path = root / data_dir
for f in ["train_source1.tsv", "train_source2.tsv", "train_source3.tsv",
          "test_source1.tsv", "test_source2.tsv", "test_source3.tsv",
          "train_ground_truth.tsv", "test_ground_truth.tsv"]:
    exists = (data_path / f).exists()
    print(f"  {f}: {'EXISTS' if exists else 'MISSING'}")

print(f"\n\nModel files check:")
model_path = root / model_dir
for f in ["matcher_lgbm.txt", "matcher_lgbm_synthetic_test.txt"]:
    exists = (model_path / f).exists()
    print(f"  {f}: {'EXISTS' if exists else 'MISSING'}")

print(f"\n\nOutput files check:")
out_path = root / output_dir
if out_path.exists():
    for f in ["matching_results.tsv", "candidate_pairs.tsv"]:
        exists = (out_path / f).exists()
        print(f"  {f}: {'EXISTS' if exists else 'MISSING'}")
else:
    print(f"  output_dir does not exist: {out_path}")

print(f"\n\nReports files check:")
rep_path = root / reports_dir
if rep_path.exists():
    for f in ["summary.json", "threshold_sweep.csv", "recall_at_k.json", "ablation.csv", "feature_importance.csv"]:
        exists = (rep_path / f).exists()
        print(f"  {f}: {'EXISTS' if exists else 'MISSING'}")
else:
    print(f"  reports_dir does not exist: {rep_path}")
import pandas as pd

root = Path.cwd()
print("=" * 60)
print("PIPELINE INSPECTION REPORT")
print("=" * 60)
print(f"\nRoot directory: {root}")
print(f"\nConfig values:")
print(f"  data_dir: {data_dir}")
print(f"  work_dir: {work_dir}")
print(f"  candidates_dir: {candidates_dir}")
print(f"  model_dir: {model_dir}")
print(f"  reports_dir: {reports_dir}")
print(f"  output_dir: {output_dir}")

print(f"\n\nData files check:")
data_path = root / data_dir
for f in ["train_source1.tsv", "train_source2.tsv", "train_source3.tsv",
          "test_source1.tsv", "test_source2.tsv", "test_source3.tsv",
          "train_ground_truth.tsv", "test_ground_truth.tsv"]:
    exists = (data_path / f).exists()
    print(f"  {f}: {'EXISTS' if exists else 'MISSING'}")

print(f"\n\nModel files check:")
model_path = root / model_dir
for f in ["matcher_lgbm.txt", "matcher_lgbm_synthetic_test.txt"]:
    exists = (model_path / f).exists()
    print(f"  {f}: {'EXISTS' if exists else 'MISSING'}")

print(f"\n\nOutput files check:")
out_path = root / output_dir
if out_path.exists():
    for f in ["matching_results.tsv", "candidate_pairs.tsv"]:
        exists = (out_path / f).exists()
        print(f"  {f}: {'EXISTS' if exists else 'MISSING'}")
else:
    print(f"  output_dir does not exist: {out_path}")

print(f"\n\nReports files check:")
rep_path = root / reports_dir
if rep_path.exists():
    for f in ["summary.json", "threshold_sweep.csv", "recall_at_k.json", "ablation.csv", "feature_importance.csv"]:
        exists = (rep_path / f).exists()
        print(f"  {f}: {'EXISTS' if exists else 'MISSING'}")
else:
    print(f"  reports_dir does not exist: {rep_path}")
