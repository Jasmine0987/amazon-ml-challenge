"""Tests for the synthetic entity-resolution dataset generator."""

import csv

import pytest

from utils.generate_sample import generate_synthetic_dataset

FILES = [
    "train_source1.tsv",
    "train_source2.tsv",
    "train_source3.tsv",
    "train_ground_truth.tsv",
    "test_source1.tsv",
    "test_source2.tsv",
    "test_source3.tsv",
    "test_ground_truth.tsv",
]


def read_tsv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_ids(path):
    return {row["entity_id"] for row in read_tsv(path)}


def validate_partition(directory, partition):
    s1 = read_tsv(directory / f"{partition}_source1.tsv")
    s2 = read_tsv(directory / f"{partition}_source2.tsv")
    s3 = read_tsv(directory / f"{partition}_source3.tsv")
    gt = read_tsv(directory / f"{partition}_ground_truth.tsv")

    s1_ids = {row["entity_id"] for row in s1}
    s2_by_id = {row["entity_id"]: row for row in s2}
    s3_by_id = {row["entity_id"]: row for row in s3}

    assert len(s1_ids) == len(s1)
    assert len(s2_by_id) == len(s2)
    assert len(s3_by_id) == len(s3)
    assert len(gt) == len(s1)

    assert {row["source1_entity_id"] for row in gt} == s1_ids

    for row in gt:
        source1_id = row["source1_entity_id"]
        matches = [
            value.strip()
            for value in row["matched_entity_ids"].split(",")
            if value.strip()
        ]

        assert len(matches) == 2
        assert len(set(matches)) == 2

        s2_matches = [value for value in matches if value.startswith("S2-")]
        s3_matches = [value for value in matches if value.startswith("S3-")]

        assert len(s2_matches) == 1
        assert len(s3_matches) == 1
        assert s2_matches[0] in s2_by_id
        assert s3_matches[0] in s3_by_id

        # The matching record must belong to the same partition.
        assert s2_matches[0].startswith(f"S2-{partition.upper()}-")
        assert s3_matches[0].startswith(f"S3-{partition.upper()}-")

    # Every S1 has exactly one positive record in each source.
    expected_s2_ids = {
        f"S2-{partition.upper()}-{index:06d}" for index in range(len(s1))
    }
    expected_s3_ids = {
        f"S3-{partition.upper()}-{index:06d}" for index in range(len(s1))
    }

    actual_s2_positive_ids = {
        value
        for row in gt
        for value in row["matched_entity_ids"].split(",")
        if value.startswith("S2-")
    }
    actual_s3_positive_ids = {
        value
        for row in gt
        for value in row["matched_entity_ids"].split(",")
        if value.startswith("S3-")
    }

    assert actual_s2_positive_ids == expected_s2_ids
    assert actual_s3_positive_ids == expected_s3_ids

    # All remaining records must be negatives, not ground-truth matches.
    assert len(s2) - len(expected_s2_ids) >= 0
    assert len(s3) - len(expected_s3_ids) >= 0


def test_generates_all_eight_files(tmp_path):
    generate_synthetic_dataset(tmp_path, seed=42)

    for filename in FILES:
        assert (tmp_path / filename).is_file(), filename


def test_default_record_counts(tmp_path):
    generate_synthetic_dataset(tmp_path, seed=42)

    assert len(read_tsv(tmp_path / "train_source1.tsv")) == 250
    assert len(read_tsv(tmp_path / "test_source1.tsv")) == 250

    for partition in ("train", "test"):
        assert len(read_tsv(tmp_path / f"{partition}_source2.tsv")) == 500
        assert len(read_tsv(tmp_path / f"{partition}_source3.tsv")) == 500
        assert len(read_tsv(tmp_path / f"{partition}_ground_truth.tsv")) == 250


def test_train_and_test_identities_are_disjoint(tmp_path):
    generate_synthetic_dataset(tmp_path, seed=42)

    train_ids = read_ids(tmp_path / "train_source1.tsv")
    test_ids = read_ids(tmp_path / "test_source1.tsv")

    assert train_ids
    assert test_ids
    assert train_ids.isdisjoint(test_ids)
    assert len(train_ids | test_ids) == 500


def test_ground_truth_references_existing_records(tmp_path):
    generate_synthetic_dataset(tmp_path, seed=42)

    validate_partition(tmp_path, "train")
    validate_partition(tmp_path, "test")


def test_ground_truth_has_one_s2_and_one_s3_match_per_s1(tmp_path):
    generate_synthetic_dataset(tmp_path, seed=42)

    for partition in ("train", "test"):
        gt = read_tsv(tmp_path / f"{partition}_ground_truth.tsv")

        for row in gt:
            matches = row["matched_entity_ids"].split(",")
            assert sum(value.startswith("S2-") for value in matches) == 1
            assert sum(value.startswith("S3-") for value in matches) == 1


def test_all_source_ids_are_unique(tmp_path):
    generate_synthetic_dataset(tmp_path, seed=42)

    for filename in FILES:
        if "ground_truth" in filename:
            continue

        rows = read_tsv(tmp_path / filename)
        ids = [row["entity_id"] for row in rows]

        assert len(ids) == len(set(ids)), filename


def test_same_seed_produces_identical_files(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    generate_synthetic_dataset(first, seed=42)
    generate_synthetic_dataset(second, seed=42)

    for filename in FILES:
        assert (first / filename).read_bytes() == (second / filename).read_bytes(), (
            filename
        )


def test_different_seed_changes_generated_data(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    generate_synthetic_dataset(first, seed=42)
    generate_synthetic_dataset(second, seed=99)

    assert (first / "train_source1.tsv").read_bytes() != (
        second / "train_source1.tsv"
    ).read_bytes()


def test_custom_sizes(tmp_path):
    generate_synthetic_dataset(
        tmp_path,
        seed=7,
        n_s1=20,
        n_s2=15,
        n_s3=18,
    )

    assert len(read_tsv(tmp_path / "train_source1.tsv")) == 10
    assert len(read_tsv(tmp_path / "test_source1.tsv")) == 10
    assert len(read_tsv(tmp_path / "train_source2.tsv")) == 15
    assert len(read_tsv(tmp_path / "test_source2.tsv")) == 15
    assert len(read_tsv(tmp_path / "train_source3.tsv")) == 18
    assert len(read_tsv(tmp_path / "test_source3.tsv")) == 18

    validate_partition(tmp_path, "train")
    validate_partition(tmp_path, "test")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_s1": 1},
        {"n_s1": 0},
        {"n_s1": -1},
        {"n_s1": 20, "n_s2": 9},
        {"n_s1": 20, "n_s3": 9},
        {"n_s1": 20, "n_s2": 0},
        {"n_s1": 20, "n_s3": -1},
    ],
)
def test_invalid_sizes_are_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        generate_synthetic_dataset(
            tmp_path,
            seed=42,
            **kwargs,
        )
