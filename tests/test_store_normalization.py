import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FULL_CODE"))

import detect
import pipeline
import store_normalization as sn


class StoreNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.stores = pd.DataFrame([
            {"store_id": "LARGE", "region": "North",
             "avg_weekly_footfall": "10000", "size_sqft": "30000"},
            {"store_id": "SMALL", "region": "North",
             "avg_weekly_footfall": "2000", "size_sqft": "5000"},
            {"store_id": "ZERO", "region": "North",
             "avg_weekly_footfall": "8000", "size_sqft": "10000"},
            {"store_id": "SIZE_ONLY", "region": "North",
             "avg_weekly_footfall": "", "size_sqft": "8000"},
            {"store_id": "AREA_ZERO", "region": "North",
             "avg_weekly_footfall": "", "size_sqft": "2000"},
            {"store_id": "RAW", "region": "North",
             "avg_weekly_footfall": "", "size_sqft": ""},
            {"store_id": "SOUTH", "region": "South",
             "avg_weekly_footfall": "4000", "size_sqft": "6000"},
        ])

    def test_normal_footfall_rates_and_explicit_square_feet_rates(self):
        footfall = sn.normalised_issue_counts(
            [("LARGE", 10), ("SMALL", 4), ("SIZE_ONLY", 5)],
            self.stores,
        )
        self.assertEqual(footfall["LARGE"], 10.0)
        self.assertEqual(footfall["SMALL"], 20.0)
        self.assertIsNone(footfall["SIZE_ONLY"])

        area = sn.normalised_issue_counts(
            [("SIZE_ONLY", 5)], self.stores, basis="square_feet"
        )
        self.assertEqual(area["SIZE_ONLY"], 6.25)

    def test_exposure_columns_keep_footfall_and_area_separate(self):
        result = sn.add_store_exposure(self.stores).set_index("store_id")
        self.assertEqual(result.loc["LARGE", "footfall_exposure"], 10000.0)
        self.assertEqual(result.loc["LARGE", "square_feet_exposure"], 30000.0)
        self.assertEqual(result.loc["SIZE_ONLY", "exposure_basis"], "square_feet")
        self.assertEqual(result.loc["RAW", "exposure_basis"], "unavailable")
        self.assertTrue(pd.isna(result.loc["SIZE_ONLY", "footfall_exposure"]))

    def test_missing_zero_negative_nan_and_infinite_exposure_are_rejected(self):
        invalid_values = (
            None, "", "0", "-1", "nan", "inf", "-inf",
            float("nan"), float("inf"), float("-inf"), pd.NA,
        )
        for value in invalid_values:
            with self.subTest(value=value):
                self.assertIsNone(sn.positive_metadata(value))
                self.assertIsNone(sn.normalise_count(5, value))

    def test_non_finite_count_or_scale_is_rejected(self):
        self.assertIsNone(sn.normalise_count(float("nan"), 1000))
        self.assertIsNone(sn.normalise_count(float("inf"), 1000))
        self.assertIsNone(sn.normalise_count(5, 1000, scale=float("inf")))
        self.assertIsNone(sn.normalise_count(5, 1000, scale=0))

    def test_baseline_labels_footfall_area_and_raw_fallback(self):
        current, baseline, basis = sn.normalised_baseline_details(
            20, 5, footfall_exposure=10000, square_feet_exposure=30000
        )
        self.assertEqual((current, baseline, basis),
                         (20.0, 5.0, sn.FOOTFALL_BASIS))

        current, baseline, basis = sn.normalised_baseline_details(
            8, 2, footfall_exposure=float("nan"), square_feet_exposure=8000
        )
        self.assertEqual((current, baseline, basis),
                         (10.0, 2.5, sn.SQUARE_FEET_BASIS))

        current, baseline, basis = sn.normalised_baseline_details(
            6, 2, footfall_exposure=float("inf"), square_feet_exposure=0
        )
        self.assertEqual((current, baseline, basis),
                         (6.0, 2.0, sn.RAW_COUNT_BASIS))

    def test_baseline_rejects_invalid_counts(self):
        with self.assertRaises(ValueError):
            sn.normalised_baseline_details(
                float("nan"), 2, footfall_exposure=10000,
                square_feet_exposure=None,
            )

    def test_legacy_baseline_wrapper_still_returns_two_values(self):
        self.assertEqual(sn.normalised_baseline(20, 5, 10000), (20.0, 5.0))
        self.assertEqual(sn.normalised_baseline(6, 2, None), (6.0, 2.0))

    def test_regional_rates_include_zero_incident_stores_by_cohort(self):
        report = pd.DataFrame([
            {"issue_type_id": "IT10", "store_id_eff": "LARGE", "n": 10},
            {"issue_type_id": "IT10", "store_id_eff": "SMALL", "n": 4},
            {"issue_type_id": "IT10", "store_id_eff": "SIZE_ONLY", "n": 5},
            {"issue_type_id": "IT10", "store_id_eff": "RAW", "n": 2},
        ])
        result = sn.regional_normalised_volume(report, self.stores)
        north = result[result.region == "North"].set_index("issue_type_id").loc["IT10"]

        self.assertEqual(north.total_count, 21.0)
        self.assertEqual(north.footfall_count, 14.0)
        self.assertEqual(north.footfall_exposure, 20000.0)
        self.assertEqual(north.footfall_rate_per_10k, 7.0)
        self.assertEqual(north.footfall_store_count, 3)
        self.assertEqual(north.square_feet_count, 5.0)
        self.assertEqual(north.square_feet_exposure, 10000.0)
        self.assertEqual(north.square_feet_rate_per_10k, 5.0)
        self.assertEqual(north.square_feet_store_count, 2)
        self.assertEqual(north.raw_fallback_count, 2.0)
        self.assertEqual(north.raw_fallback_store_count, 1)

        south = result[result.region == "South"].iloc[0]
        self.assertEqual(south.total_count, 0.0)
        self.assertEqual(south.footfall_exposure, 4000.0)
        self.assertEqual(south.footfall_rate_per_10k, 0.0)

    def test_empty_regional_input_returns_an_empty_result(self):
        result = sn.regional_normalised_volume(
            pd.DataFrame(columns=["issue_type_id", "store_id_eff", "n"]),
            self.stores,
        )
        self.assertTrue(result.empty)
        self.assertIn("footfall_rate_per_10k", result.columns)

    def test_detector_output_records_normalisation_or_raw_fallback(self):
        calendar = pd.DataFrame([
            {"week_start": "2026-01-05", "week_end": "2026-01-11"},
            {"week_start": "2026-01-12", "week_end": "2026-01-18"},
            {"week_start": "2026-01-19", "week_end": "2026-01-25"},
        ])

        def detect_with_exposure(footfall, area):
            rows = []
            for week in ("2026-01-05", "2026-01-12"):
                rows.append({
                    "created_at": pd.Timestamp(week) + pd.Timedelta(hours=10),
                    "week_start": week,
                    "store_id_eff": "S1",
                    "pred_type": "NI01",
                    "pred_conf": 0.9,
                    "feedback_id": f"{week}-prior",
                    "text": "Great",
                    "footfall_exposure": footfall,
                    "square_feet_exposure": area,
                })
            for suffix in ("a", "b"):
                rows.append({
                    "created_at": pd.Timestamp("2026-01-19") + pd.Timedelta(hours=10),
                    "week_start": "2026-01-19",
                    "store_id_eff": "S1",
                    "pred_type": "IT16",
                    "pred_conf": 0.9,
                    "feedback_id": f"current-{suffix}",
                    "text": "expired item on shelf",
                    "footfall_exposure": footfall,
                    "square_feet_exposure": area,
                })
            return detect.detect_week(
                pd.DataFrame(rows), calendar, "2026-01-19"
            )[0]

        footfall_flags = detect_with_exposure(10000, 30000)
        self.assertEqual(footfall_flags[0]["normalisation_basis"],
                         sn.FOOTFALL_BASIS)
        area_flags = detect_with_exposure(None, 10000)
        self.assertEqual(area_flags[0]["normalisation_basis"],
                         sn.SQUARE_FEET_BASIS)
        raw_flags = detect_with_exposure(None, None)
        self.assertEqual(raw_flags[0]["normalisation_basis"],
                         sn.RAW_COUNT_BASIS)

    def test_pipeline_prep_preserves_distinct_exposure_metadata(self):
        feedback = pd.DataFrame([{
            "feedback_id": "FB1",
            "channel": "in_app",
            "created_at": "2026-03-30T12:00:00",
            "store_id": "S1",
            "text": "Expired milk on shelf",
        }])
        stores = pd.DataFrame([{
            "store_id": "S1",
            "store_name": "Saffron Hyper Kothrud",
            "region": "North",
            "format": "Hyper",
            "avg_weekly_footfall": "",
            "size_sqft": "5000",
        }])
        calendar = pd.DataFrame({"week_start": ["2026-03-30"]})

        result = pipeline.prep(feedback, stores, calendar).iloc[0]
        self.assertTrue(pd.isna(result.footfall_exposure))
        self.assertEqual(result.square_feet_exposure, 5000.0)
        self.assertEqual(result.exposure_basis, "square_feet")


if __name__ == "__main__":
    unittest.main()
