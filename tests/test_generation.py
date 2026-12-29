"""
Unit tests for the response generation pipeline.

These tests do not download or execute AI models.
"""

import unittest

from src.response_generator import (
    select_questions,
    build_prompt,
    summarize
)


class TestGeneration(unittest.TestCase):

    def setUp(self):

        self.records = [
            {
                "question_id": "q1",
                "question": "What is the capital of France?",
                "split": "validation",
                "is_correct": "1"
            },
            {
                "question_id": "q1",
                "question": "What is the capital of France?",
                "split": "validation",
                "is_correct": "0"
            },
            {
                "question_id": "q2",
                "question": "What is 2 + 2?",
                "split": "test",
                "is_correct": "1"
            },
            {
                "question_id": "q3",
                "question": "What is Python?",
                "split": "train",
                "is_correct": "1"
            }
        ]

    def test_validation_only(self):

        selected = select_questions(
            self.records
        )

        self.assertTrue(
            all(
                row["split"] == "validation"
                for row in selected
            )
        )

    def test_unique_questions(self):

        selected = select_questions(
            self.records
        )

        self.assertEqual(len(selected), 1)

    def test_selection_limit(self):

        selected = select_questions(
            self.records,
            limit=1
        )

        self.assertEqual(len(selected), 1)

    def test_reproducibility(self):

        self.assertEqual(
            select_questions(self.records),
            select_questions(self.records)
        )

    def test_prompt_without_evidence(self):

        prompt = build_prompt(
            "What is the capital of France?"
        )

        self.assertIn("Question:", prompt)
        self.assertNotIn("Context:", prompt)

    def test_prompt_with_evidence(self):

        prompt = build_prompt(
            "What is the capital of France?",
            "Paris is the capital of France."
        )

        self.assertIn(
            "Paris is the capital of France.",
            prompt
        )

    def test_test_questions_excluded(self):

        selected = select_questions(
            self.records
        )

        ids = [
            row["question_id"]
            for row in selected
        ]

        self.assertNotIn("q2", ids)

    def test_summary_counts(self):

        records = [
            {
                "model_id": "test-model",
                "status": "success",
                "latency_seconds": 0.5,
                "output_tokens": 4
            },
            {
                "model_id": "test-model",
                "status": "generation_failed"
            }
        ]

        result = summarize(
            records,
            {
                "test-model": {
                    "load_status": "success"
                }
            }
        )

        report = result["test-model"]

        self.assertEqual(report["attempted"], 2)
        self.assertEqual(report["successful"], 1)
        self.assertEqual(
            report["mean_latency_seconds"],
            0.5
        )


if __name__ == "__main__":
    unittest.main()
