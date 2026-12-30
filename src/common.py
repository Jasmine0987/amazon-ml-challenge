
"""Shared paths and I/O helpers for the entity-resolution pipeline."""

import os
from pathlib import Path

import pandas as pd

def _get_root():
    """Resolve the repository root independently of the current directory."""
    env_root = os.environ.get("ER_ROOT")
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"ER_ROOT directory not found: {root}")
        return root

    return Path(__file__).resolve().parents[1]

ROOT = _get_root()

DATA_DIR = ROOT / "data" / "synthetic"
NORMALIZED_DIR = ROOT / "work" / "normalized"
NORM_DIR = NORMALIZED_DIR  # Backward-compatible name used by pipeline modules.
CAND_DIR = ROOT / "work" / "candidates"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "output"
REPORT_DIR = ROOT / "reports"

TEXT_COLS = [
    "business_name_normalized",
    "business_address_normalized",
    "country",
]
CHUNK = 100_000

def find_data_file(name, data_dir=None):
    """Find a data file under the configured dataset directory."""
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    hits = sorted(base.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {base}")
    return hits[0]

def iter_s1_chunks(path, chunksize=500_000):
    """Yield chunks without splitting an S1 entity across chunks.

    The input must be grouped by source1_entity_id.
    """
    carry = None

    for chunk in pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
    ):
        if chunk.empty:
            continue

        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)

        last_id = chunk["source1_entity_id"].iloc[-1]
        mask = chunk["source1_entity_id"].eq(last_id)

        carry = chunk.loc[mask].copy()
        ready = chunk.loc[~mask]

        if not ready.empty:
            yield ready

    if carry is not None and not carry.empty:
        yield carry

def load_lookup(paths, wanted):
    """Load normalized records for the requested entity IDs."""
    wanted = set(wanted)
    columns = ["entity_id", *TEXT_COLS]
    parts = []

    for path in paths:
        for chunk in pd.read_csv(
            path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            usecols=columns,
            chunksize=500_000,
        ):
            selected = chunk.loc[chunk["entity_id"].isin(wanted)]
            if not selected.empty:
                parts.append(selected)

    if not parts:
        return pd.DataFrame(columns=TEXT_COLS).rename_axis("entity_id")

    result = pd.concat(parts, ignore_index=True)
    result = result.drop_duplicates(subset="entity_id", keep="first")
    return result.set_index("entity_id")