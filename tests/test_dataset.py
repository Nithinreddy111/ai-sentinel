"""
Automated tests for AI Sentinel's dataset pipeline.

Uses Python's built-in unittest framework.
"""

import unittest

from src.custom_dataset import build_custom_dataset
from src.dataset_builder import assign_split
from src.dataset_validator import validate_records


class TestDataset(unittest.TestCase):

    def setUp(self):
        self.records = build_custom_dataset()

        for record in self.records:
            record["split"] = assign_split(
                record["question"]
            )

    def test_custom_record_count(self):
        self.assertEqual(len(self.records), 20)

    def test_balanced_labels(self):
        correct = sum(
            record["is_correct"]
            for record in self.records
        )

        self.assertEqual(correct, 10)
        self.assertEqual(len(self.records) - correct, 10)

    def test_unique_record_ids(self):
        ids = [
            record["record_id"]
            for record in self.records
        ]

        self.assertEqual(
            len(ids),
            len(set(ids))
        )

    def test_valid_custom_dataset(self):
        self.assertEqual(
            validate_records(self.records),
            []
        )

    def test_duplicate_detection(self):
        duplicate = self.records + [
            self.records[0].copy()
        ]

        errors = validate_records(duplicate)

        self.assertTrue(
            any(
                "Duplicate record ID" in error
                for error in errors
            )
        )

    def test_missing_question_detection(self):
        self.records[0]["question"] = ""

        errors = validate_records(self.records)

        self.assertTrue(
            any(
                "Missing fields" in error
                for error in errors
            )
        )

    def test_invalid_label_detection(self):
        self.records[0]["is_correct"] = 5

        errors = validate_records(self.records)

        self.assertTrue(
            any(
                "Invalid label" in error
                for error in errors
            )
        )

    def test_split_leakage_detection(self):
        original = self.records[0]["split"]

        self.records[1]["split"] = (
            "test" if original != "test" else "train"
        )

        errors = validate_records(self.records)

        self.assertTrue(
            any(
                "Question leakage" in error
                for error in errors
            )
        )

    def test_reproducible_split(self):
        question = "What is artificial intelligence?"

        self.assertEqual(
            assign_split(question),
            assign_split(question)
        )

    def test_normalized_question_split(self):
        self.assertEqual(
            assign_split("What is AI?"),
            assign_split("  WHAT IS AI?  ")
        )


if __name__ == "__main__":
    unittest.main()
