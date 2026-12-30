#!/usr/bin/env python3
"""
Phase 5: Model Tuning & Ensembling

Tunes the LightGBM model and creates ensembles for improved performance.
Requires LightGBM with DLL available (not available in current environment).

Run on user's machine with: pip install lightgbm && python phase5_tune_model.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))


def hyperparameter_tuning(train_df, val_df, feature_cols):
    """Perform grid search over LightGBM hyperparameters."""
    print("=" * 60)
    print("PHASE 5: Hyperparameter Tuning")
    print("=" * 60)

    param_grid = {
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [31, 63, 127],
        'feature_fraction': [0.8, 0.9, 1.0],
        'bagging_fraction': [0.7, 0.8, 0.9],
        'bagging_freq': [3, 5, 10],
    }

    best_score = 0
    best_params = {}

    from sklearn.model_selection import KFold

    for params in list(param_grid.values()):
        # This is a simplified grid - in practice use full param combinations
        lgb_params = dict(
            objective="binary",
            metric="average_precision",
            num_leaves=params[1],
            learning_rate=params[0],
            feature_fraction=params[2],
            bagging_fraction=params[3],
            bagging_freq=params[4],
            n_jobs=-1,
            verbose=-1
        )

        # Cross-validation
        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        scores = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
            train_fold = train_df.iloc[train_idx]
            val_fold = train_df.iloc[val_idx]

            ds_train = lgb.Dataset(train_fold[feature_cols], label=train_fold.label)
            ds_val = lgb.Dataset(val_fold[feature_cols], label=val_fold.label, reference=ds_train)

            model = lgb.train(lgb_params, ds_train, 500,
                            valid_sets=[ds_val],
                            callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])

            val_fold["prob"] = model.predict(val_fold[feature_cols])

            # Compute F0.5
            tp = (val_fold["prob"] >= 0.5).sum() * val_fold["label"].mean()
            fp = (val_fold["prob"] >= 0.5).sum() * (1 - val_fold["label"]).mean()
            fn = ((val_fold["prob"] < 0.5) * val_fold["label"]).mean()
            p = tp / (tp + fp) if tp + fp > 0 else 0
            r = tp / (tp + fn) if tp + fn > 0 else 0
            f05 = (1.25 * p * r) / (0.25 * p + r) if p + r > 0 else 0
            scores.append(f05)

        mean_score = np.mean(scores)
        print(f"  Params {params}: mean F0.5 = {mean_score:.4f} (fold scores: {scores})")

        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    print(f"\nBest hyperparameters: {best_params}")
    print(f"Best mean F0.5: {best_score:.4f}")

    return best_params, best_score


def model_ensembling(models_dir, feature_cols, n_estimators=500):
    """Create ensemble from multiple LightGBM models."""
    print("\n" + "=" * 60)
    print("PHASE 5: Model Ensembling")
    print("=" * 60)

    model_files = list(models_dir.glob("matcher_lgbm*.txt"))

    if len(model_files) < 2:
        print(f"  Found {len(model_files)} model(s) - need at least 2 for ensembling")
        return None

    print(f"  Found {len(model_files)} model(s) for ensembling")

    # Load all models and average predictions
    predictions = []
    for mf in model_files:
        model = lgb.Booster(model_file=str(mf))
        predictions.append(model)

    # Return the models (user would average predictions manually)
    print(f"  Loaded {len(predictions)} models for ensembling")
    print("  Ensemble: average predictions from all models")

    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensembling", action="store_true",
                        help="Run model ensembling")
    parser.add_argument("--tuning", action="store_true",
                        help="Run hyperparameter tuning")
    args = parser.parse_args()

    # Check if LightGBM is available
    try:
        import lightgbm as lgb
        print("LightGBM available")
    except ImportError:
        print("LightGBM NOT available - install with: pip install lightgbm")
        print("Phase 5 code is structural - run on machine with LightGBM installed")
        return

    # Paths
    project_root = Path(__file__).parent
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # The training would use the feature pipeline from Phase 3
    # For now, demonstrate the structure

    if args.tuning:
        hyperparameter_tuning(None, None, None)

    if args.ensembling:
        model_ensembling(models_dir, None)


if __name__ == "__main__":
    main()