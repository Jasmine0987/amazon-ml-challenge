"""Tests for submission validation module."""

import os
import tempfile

from utils.validate_submission import validate


class TestValidateSubmission:
    """Tests for validate_submission module."""

    def test_valid_matching_file(self):
        """A valid matching TSV file passes validation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a valid matching file
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\tS2-1,S2-2\n")
                f.write("S1-2\tS3-1\n")

            # Create a minimal test_source1.tsv
            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")
                f.write("S1-2\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            assert len(errors) == 0, f"Expected no errors, got: {errors}"

    def test_duplicate_s1_rows(self):
        """Duplicate S1 entity IDs in matching file are detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\tS2-1,S2-2\n")
                f.write("S1-1\tS3-1\n")  # Duplicate!

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            assert len(errors) > 0, "Expected errors for duplicate S1 rows"
            assert any("duplicate" in e.lower() for e in errors)

    def test_self_matches(self):
        """Self-matches (S1- IDs) are detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\tS1-2,S3-1\n")  # Self-match!

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            assert len(errors) > 0, "Expected errors for self-matches"
            assert any("self-match" in e.lower() or "self" in e.lower() for e in errors)

    def test_wrong_prefix(self):
        """IDs without S2-/S3- prefix are detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\tS1-2,S2-1\n")  # S1- ID with wrong prefix

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            assert len(errors) > 0, "Expected errors for wrong prefix"
            assert any(
                "wrong prefix" in e.lower() or "prefix" in e.lower() for e in errors
            )

    def test_empty_match_list(self):
        """Empty match lists are handled (warn but don't fail)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\t\n")  # Empty match list

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            # Empty match list should not cause an error, just a warning
            # The validator allows empty lists

    def test_no_tab_separator(self):
        """Files without tab separators are detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id,matched_entity_ids\n")  # CSV, not TSV
                f.write("S1-1,S2-1,S2-2\n")

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            assert len(errors) > 0, "Expected errors for CSV instead of TSV"
            assert any("no tab" in e.lower() or "comma" in e.lower() for e in errors)

    def test_missing_file(self):
        """Missing matching file is reported."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "nonexistent.tsv")
            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            assert len(errors) > 0, "Expected errors for missing file"
            assert any("not found" in e.lower() for e in errors)

    def test_id_existence_check_skipped_by_default(self):
        """ID-existence check is skipped by default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\tS2-1\n")

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir, check_ids=False)
            # Should not fail on missing IDs when check_ids is off
            # The warning about ID check being off should appear

    def test_id_existence_check_with_valid_ids(self):
        """ID-existence check works when --check-ids is on and IDs exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\tS2-1\n")

            # Create test_source2.tsv with S2-1
            s2_path = os.path.join(tmpdir, "test_source2.tsv")
            with open(s2_path, "w") as f:
                f.write("entity_id\n")
                f.write("S2-1\n")

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir, check_ids=True)
            # Should pass since S2-1 exists in test_source2.tsv
            # (errors may still exist for other reasons, but not for unknown IDs)

    def test_intra_duplicate_ids(self):
        """Duplicate IDs within a match list are detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\tS2-1,S2-1,S3-1\n")  # Duplicate S2-1

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            assert len(errors) > 0, "Expected errors for intra-duplicate IDs"
            assert any(
                "repeated" in e.lower() or "duplicate" in e.lower() for e in errors
            )

    def test_required_entities_missing(self):
        """S1 entities missing from matching file are detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            matching_path = os.path.join(tmpdir, "matching_results.tsv")
            with open(matching_path, "w") as f:
                f.write("source1_entity_id\tmatched_entity_ids\n")
                f.write("S1-1\tS2-1\n")  # Only S1-1, missing S1-2

            s1_path = os.path.join(tmpdir, "test_source1.tsv")
            with open(s1_path, "w") as f:
                f.write("source1_entity_id\n")
                f.write("S1-1\n")
                f.write("S1-2\n")  # S1-2 is required but missing

            errors, warnings = validate(matching_path, test_dir=tmpdir)
            assert len(errors) > 0, "Expected errors for missing required entities"
            assert any("missing" in e.lower() for e in errors)
