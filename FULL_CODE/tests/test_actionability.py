import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FULL_CODE"))

import actionability


class ActionabilityTests(unittest.TestCase):
    def result(self, issue_type, text, known_store, probability=1.0):
        return actionability.classify_actionable(
            issue_type, text, known_store, probability
        )

    def test_known_store_alone_does_not_make_generic_rant_actionable(self):
        result = self.result("IT01", "Worst store ever.", True)
        self.assertTrue(result["real_issue"])
        self.assertFalse(result["specific"])
        self.assertTrue(result["routeable"])
        self.assertEqual(result["actionable"], 0)

    def test_known_store_with_concrete_operational_detail_is_actionable(self):
        result = self.result(
            "IT01",
            "The billing counter queue was 30 minutes yesterday.",
            True,
        )
        self.assertTrue(result["real_issue"])
        self.assertTrue(result["specific"])
        self.assertTrue(result["routeable"])
        self.assertEqual(result["actionable"], 1)

    def test_concrete_issue_without_store_is_not_routeable(self):
        result = self.result(
            "IT15",
            "Milk was rotten and smelled bad at the store yesterday.",
            False,
        )
        self.assertTrue(result["specific"])
        self.assertFalse(result["routeable"])
        self.assertEqual(result["actionable"], 0)

    def test_route_free_issue_does_not_require_store(self):
        result = self.result(
            "IT23",
            "My delivery order ORD123 missed the 6 PM slot yesterday.",
            False,
        )
        self.assertTrue(result["specific"])
        self.assertTrue(result["routeable"])
        self.assertEqual(result["actionable"], 1)

    def test_generic_route_free_text_is_not_actionable(self):
        result = self.result("IT28", "refund problem", False)
        self.assertTrue(result["specific"] is False)
        self.assertTrue(result["routeable"])
        self.assertEqual(result["actionable"], 0)

    def test_non_issue_is_never_actionable_even_with_store(self):
        for issue_type in ("NI01", "NI02", "NI03"):
            with self.subTest(issue_type=issue_type):
                result = self.result(
                    issue_type,
                    "The freezer was broken yesterday.",
                    True,
                )
                self.assertFalse(result["real_issue"])
                self.assertEqual(result["actionable"], 0)

    def test_short_concrete_text_can_be_actionable(self):
        result = self.result("IT10", "Freezer broken yesterday", True)
        self.assertTrue(result["specific"])
        self.assertEqual(result["actionable"], 1)

    def test_model_disagreement_overrides_otherwise_actionable_record(self):
        result = self.result(
            "IT10",
            "Freezer broken yesterday.",
            True,
            probability=0.49,
        )
        self.assertTrue(result["real_issue"])
        self.assertTrue(result["specific"])
        self.assertTrue(result["routeable"])
        self.assertFalse(result["model_agrees"])
        self.assertEqual(result["actionable"], 0)


if __name__ == "__main__":
    unittest.main()
