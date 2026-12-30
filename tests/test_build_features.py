"""Tests for build_features module."""

import numpy as np
import pandas as pd

from src.build_features import BASE_FEATURES, NUM_FEATURES, build_features


class TestBuildFeatures:
    """Tests for build_features function."""

    def test_base_features_only(self):
        """Building features without house_numbers includes only base features."""
        # Create minimal test data
        df = pd.DataFrame(
            {
                "source1_entity_id": ["S1-1", "S1-1"],
                "candidate_entity_id": ["S2-1", "S2-2"],
                "cand_rank": [0, 1],
                "label": [1, 0],
                "business_name_normalized": [
                    "primary care specialists inc",
                    "primary care specialists inc",
                ],
                "business_address_normalized": [
                    "141 08 71 road flushing ny",
                    "141 08 71 road flushing ny",
                ],
                "country": ["us", "us"],
            }
        )

        # Create simple lookups
        s1_lookup = pd.DataFrame(
            {
                "business_name_normalized": ["primary care specialists inc"],
                "business_address_normalized": ["141 08 71 road flushing ny"],
                "country": ["us"],
            }
        ).set_index("business_name_normalized")

        # Actually, lookups are indexed by entity_id, let's use the right format
        s1_lookup = pd.DataFrame(
            {
                "entity_id": ["S1-1"],
                "business_name_normalized": ["primary care specialists inc"],
                "business_address_normalized": ["141 08 71 road flushing ny"],
                "country": ["us"],
            }
        ).set_index("entity_id")

        other_lookup = pd.DataFrame(
            {
                "entity_id": ["S2-1", "S2-2"],
                "business_name_normalized": [
                    "primary care specialists inc",
                    "primary care specialists inc",
                ],
                "business_address_normalized": [
                    "141 08 71 road flushing ny",
                    "141 08 71 road flushing ny",
                ],
                "country": ["us", "us"],
            }
        ).set_index("entity_id")

        result = build_features(df, s1_lookup, other_lookup, house_numbers=False)

        # Check that base features are present
        for feat in BASE_FEATURES:
            assert feat in result.columns, f"Missing feature: {feat}"

        # Check that house-number features are NOT present
        for feat in NUM_FEATURES:
            assert feat not in result.columns, f"Unexpected feature: {feat}"

    def test_house_number_features(self):
        """Building features with house_numbers includes NUM_FEATURES."""
        df = pd.DataFrame(
            {
                "source1_entity_id": ["S1-1", "S1-1"],
                "candidate_entity_id": ["S2-1", "S2-2"],
                "cand_rank": [0, 1],
                "label": [1, 0],
                "business_name_normalized": [
                    "primary care specialists inc",
                    "primary care specialists inc",
                ],
                "business_address_normalized": ["31704 74th avenue", "31706 74th ave"],
                "country": ["us", "us"],
            }
        )

        s1_lookup = pd.DataFrame(
            {
                "entity_id": ["S1-1"],
                "business_name_normalized": ["primary care specialists inc"],
                "business_address_normalized": ["31704 74th avenue"],
                "country": ["us"],
            }
        ).set_index("entity_id")

        other_lookup = pd.DataFrame(
            {
                "entity_id": ["S2-1", "S2-2"],
                "business_name_normalized": [
                    "primary care specialists inc",
                    "primary care specialists inc",
                ],
                "business_address_normalized": ["31704 74th avenue", "31706 74th ave"],
                "country": ["us", "us"],
            }
        ).set_index("entity_id")

        result = build_features(df, s1_lookup, other_lookup, house_numbers=True)

        # Check that base features are present
        for feat in BASE_FEATURES:
            assert feat in result.columns, f"Missing feature: {feat}"

        # Check that house-number features ARE present
        for feat in NUM_FEATURES:
            assert feat in result.columns, f"Missing house-number feature: {feat}"

        # Check data types are float32
        feat_cols = [f for f in NUM_FEATURES if f in result.columns]
        for col in feat_cols:
            assert result[col].dtype in [np.float32, np.float64], (
                f"Column {col} not float32"
            )

    def test_feature_ordering(self):
        """Feature columns are consistently ordered."""
        df = pd.DataFrame(
            {
                "source1_entity_id": ["S1-1"],
                "candidate_entity_id": ["S2-1"],
                "cand_rank": [0],
                "label": [1],
                "business_name_normalized": ["test name"],
                "business_address_normalized": ["test address"],
                "country": ["us"],
            }
        )

        s1_lookup = pd.DataFrame(
            {
                "entity_id": ["S1-1"],
                "business_name_normalized": ["test name"],
                "business_address_normalized": ["test address"],
                "country": ["us"],
            }
        ).set_index("entity_id")

        other_lookup = pd.DataFrame(
            {
                "entity_id": ["S2-1"],
                "business_name_normalized": ["test name"],
                "business_address_normalized": ["test address"],
                "country": ["us"],
            }
        ).set_index("entity_id")

        result = build_features(df, s1_lookup, other_lookup, house_numbers=False)

        # BASE_FEATURES should come before NUM_FEATURES (which is empty here)
        base_indices = [
            result.columns.get_loc(f) for f in BASE_FEATURES if f in result.columns
        ]
        assert all(
            base_indices[i] < base_indices[i + 1] for i in range(len(base_indices) - 1)
        )
