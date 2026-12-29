"""
AI Sentinel - Main Project Entry Point
"""

import argparse
import json
from pathlib import Path


PROJECT_NAME = "AI Sentinel"
VERSION = "0.3.0"

ROOT = Path(__file__).resolve().parent


def show_status():
    print("=" * 60)
    print(f"{PROJECT_NAME} | Version {VERSION}")
    print("=" * 60)

    print("\nAI Failure Investigation and Correction System")

    summary_path = (
        ROOT / "results" / "dataset_summary.json"
    )

    validation_path = (
        ROOT / "results" / "dataset_validation.json"
    )

    if summary_path.exists():
        with summary_path.open(
            encoding="utf-8"
        ) as file:
            summary = json.load(file)

        print("\nDataset Status:")
        print(
            f"Total records: {summary['total_records']}"
        )
        print(
            f"Correct answers: {summary['correct_answers']}"
        )
        print(
            f"Incorrect answers: {summary['incorrect_answers']}"
        )

    else:
        print("\nDataset has not been prepared.")

    if validation_path.exists():
        with validation_path.open(
            encoding="utf-8"
        ) as file:
            report = json.load(file)

        print(
            f"Validation: {report['validation_status']}"
        )

    print("\nDevelopment Progress:")
    print("Phase 1: Project initialization")
    print("Phase 2: Dataset preparation")
    model_path = ROOT / "results" / "model_run_summary.json"

    if model_path.exists():
        with model_path.open(encoding="utf-8") as file:
            model_summary = json.load(file)

        print("\nModel Experiment Status:")
        print(f"Questions: {model_summary['questions']}")
        print(f"Response attempts: {model_summary['total_attempts']}")
        print(f"Successful responses: {model_summary['total_successful']}")

    print("Phase 3: AI model integration")
    print("Next: Phase 4 - Failure detection")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description=PROJECT_NAME
    )

    parser.add_argument(
        "command",
        nargs="?",
        default="status",
        choices=["status", "prepare", "validate"]
    )

    args = parser.parse_args()

    if args.command == "prepare":
        from src.dataset_builder import main as prepare
        prepare()

    elif args.command == "validate":
        from src.dataset_validator import main as validate
        validate()

    else:
        show_status()


if __name__ == "__main__":
    main()
