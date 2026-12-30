"""Configuration loader for the Entity Resolution Toolkit.

Reads config.yaml as the source of truth for all pipeline settings,
with ER_ROOT support and local configuration overrides.
"""
import os
from pathlib import Path
from yaml import safe_load, YAMLError


def _get_root():
    """Get the project root, respecting ER_ROOT environment variable.

    Priority:
    1. ER_ROOT environment variable (must be a valid directory)
    2. Search upward from cwd for config.yaml marker file
    3. Fallback to cwd itself
    """
    env_root = os.environ.get("ER_ROOT")
    if env_root:
        p = Path(env_root)
        if p.is_dir():
            return p
        else:
            raise FileNotFoundError(f"ER_ROOT directory not found: {env_root}")

    # Search upward from current working directory for config.yaml
    current = Path.cwd()
    for parent in [current] + list(current.parents):
        if (parent / "config.yaml").is_file():
            return parent

    # Fallback: cwd itself
    return Path.cwd()


def _load_config(root=None):
    """Load config.yaml from the project root.

    Search order:
    1. ER_ROOT/config.yaml
    2. <root>/config.yaml  (if root is provided)
    3. <cwd>/config.yaml
    """
    # Determine root directory
    if root is None:
        root = _get_root()
    elif isinstance(root, str):
        root = Path(root)

    # Build search paths carefully, avoiding empty paths
    search_paths = []
    if root is not None:
        p = Path(root)
        if p.is_dir():
            search_paths.append(p / "config.yaml")
    # Always include cwd/config.yaml as a fallback (never empty)
    search_paths.append(Path.cwd() / "config.yaml")
    # Add ER_ROOT path if set (already checked by _get_root, but explicit here)
    env_root = os.environ.get("ER_ROOT")
    if env_root:
        search_paths.insert(0, Path(env_root) / "config.yaml")

    for path in search_paths:
        # Skip if path is empty or invalid
        if not path or not isinstance(path, Path):
            continue
        if not path.is_file():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                return safe_load(f)
        except YAMLError as e:
            print(f"Warning: Failed to parse {path}: {e}")
            continue

    # Return default config if no file found
    return _default_config()


def _default_config():
    """Fallback default configuration."""
    return {
        "data_dir": "data",
        "work_dir": "work",
        "normalized_dir": "work/normalized",
        "candidates_dir": "work/candidates",
        "model_dir": "models",
        "reports_dir": "reports",
        "output_dir": "output",
        "chunk_size": 100000,
        "train_candidate_k": 500,
        "test_candidate_k": 17,
        "default_threshold": 0.8,
        "house_number_default": False,
        "lgbm_params": {
            "objective": "binary",
            "metric": "average_precision",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "n_jobs": -1,
            "verbose": -1,
            "seed": 1,
        },
        "blocking": {
            "max_key_freq": 1200,
            "min_token_len": 3,
        },
        "experiments": {
            "default_seed": 42,
            "eval_k": 17,
        },
        "memory": {
            "estimated_ram_train_gb": 31,
            "estimated_ram_test_gb": 31,
        },
    }


# Resolve root at module load time
_root = _get_root()
_config = _load_config(_root)

# Export configuration values as module-level attributes for backward compatibility
data_dir = _config.get("data_dir", "data")
work_dir = _config.get("work_dir", "work")
normalized_dir = _config.get("normalized_dir", "work/normalized")
candidates_dir = _config.get("candidates_dir", "work/candidates")
model_dir = _config.get("model_dir", "models")
reports_dir = _config.get("reports_dir", "reports")
output_dir = _config.get("output_dir", "output")

chunk_size = _config.get("chunk_size", 100000)
train_candidate_k = _config.get("train_candidate_k", 500)
test_candidate_k = _config.get("test_candidate_k", 17)
default_threshold = _config.get("default_threshold", 0.8)
house_number_default = _config.get("house_number_default", False)

lgbm_params = _config.get(
    "lgbm_params",
    {
        "objective": "binary",
        "metric": "average_precision",
        "num_leaves": 63,
        "learning_rate": 0.05,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "n_jobs": -1,
        "verbose": -1,
        "seed": 1,
    }
)

blocking = _config.get("blocking", {
    "max_key_freq": 1200,
    "min_token_len": 3,
})

experiments = _config.get("experiments", {
    "default_seed": 42,
    "eval_k": 17,
})

memory = _config.get("memory", {
    "estimated_ram_train_gb": 31,
    "estimated_ram_test_gb": 31,
})