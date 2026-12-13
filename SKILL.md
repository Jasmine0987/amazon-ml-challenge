---
name: amazon-ml-entity-resolution
description: Two-stage entity resolution pipeline (multi-key blocking + LightGBM matcher) for matching 1.7M reference records against ~10M candidates across 3 noisy data sources. Built for Amazon ML Challenge 2026.
version: 1.0.0
author: Jasmine Singh
license: MIT
---

# Amazon ML Challenge Entity Resolution Skill

## Overview
This skill runs a complete entity resolution pipeline that finds matching businesses across three noisy data sources with no shared IDs. It uses multi-key blocking (Stage A) followed by a LightGBM matcher (Stage B).

## Requirements
- Python 3.10+
- Packages: `pandas==2.3.3`, `numpy==2.0.2`, `rapidfuzz==3.14.6`, `lightgbm>=4.0`
- Memory: ~8-10 GB RAM for full test run (31 GB on Kaggle)
- Disk: ~5 GB for intermediate files

## Inputs
The skill expects competition data in `data/` directory:
- `train_source1.tsv`, `train_source2.tsv`, `train_source3.tsv`, `train_ground_truth.tsv`
- `test_source1.tsv`, `test_source2.tsv`, `test_source3.tsv`

## Outputs
- `output/matching_results.tsv` — Final matches (one row per S1 entity, comma-separated S2/S3 IDs)
- `output/candidate_pairs.tsv` — Blocking candidates (long format)

## Pipeline Steps
The agent should execute these commands in order:

```bash
# 1. Normalize raw TSV files
python src/normalize.py train
python src/normalize.py test

# 2. Build candidates (Stage A: blocking)
# Training: use larger K for recall measurement
python src/build_candidates.py train --limit 50000 --k 500
# Test: production K=17 for 30M pair budget
python src/build_candidates.py test --k 17

# 3. Train matcher (Stage B: LightGBM)
# Base model (20 features)
python src/train_matcher.py
# Optional: house-number enhanced model (26 features, +0.028 F0.5 on validation)
python src/train_matcher.py --house-number

# 4. Generate submission
python src/generate_submission.py --threshold 0.8
# Use threshold from train_matcher.py output (prints best threshold)
```

## Configuration
Set `ER_ROOT` environment variable to relocate `data/`, `work/`, `models/`, `output/` directories.

## License
MIT — see LICENSE file.
