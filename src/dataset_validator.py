"""
AI Sentinel - Dataset Quality Validator

Checks dataset structure, labels, duplicate IDs,
question pairs and split leakage.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.dataset_builder import FIELDS, normalize


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data" / "processed" /
    "evaluation_dataset.csv"
)

REPORT_PATH = (
    ROOT / "results" /
    "dataset_validation.json"
)


def validate_records(records):
    errors = []
    seen_ids = set()
    question_splits = defaultdict(set)
    groups = defaultdict(list)

    required = [
        field for field in FIELDS
        if field != "reference_evidence"
    ]

    for index, record in enumerate(records, start=1):

        missing = [
            field for field in required
            if not str(record.get(field, "")).strip()
        ]

        if missing:
            errors.append(
                f"Row {index}: Missing fields {missing}"
            )
            continue

        record_id = record["record_id"]
        label = str(record["is_correct"])

        if record_id in seen_ids:
            errors.append(
                f"Duplicate record ID: {record_id}"
            )

        seen_ids.add(record_id)

        if label not in {"0", "1"}:
            errors.append(
                f"Invalid label: {record_id}"
            )

        if (
            label == "1"
            and record["failure_type"] != "none"
        ):
            errors.append(
                f"Correct answer has failure label: {record_id}"
            )

        if (
            label == "0"
            and record["failure_type"] == "none"
        ):
            errors.append(
                f"Incorrect answer has no failure: {record_id}"
            )

        if (
            label == "0"
            and normalize(record["candidate_answer"])
            == normalize(record["reference_answer"])
        ):
            errors.append(
                f"Incorrect answer matches reference: {record_id}"
            )

        if record["split"] not in {
            "train", "validation", "test"
        }:
            errors.append(
                f"Invalid split: {record_id}"
            )

        if (
            record["source"] in {"squad", "custom"}
            and not record.get("reference_evidence", "").strip()
        ):
            errors.append(
                f"Missing evidence: {record_id}"
            )

        question = normalize(record["question"])

        question_splits[question].add(
            record["split"]
        )

        groups[record["question_id"]].append(
            record
        )

    for question, splits in question_splits.items():
        if len(splits) > 1:
            errors.append(
                f"Question leakage: {question}"
            )

    for group_id, group in groups.items():
        labels = sorted(
            str(record["is_correct"])
            for record in group
        )

        if labels != ["0", "1"]:
            errors.append(
                f"Invalid question pair: {group_id}"
            )

        if len({
            normalize(record["question"])
            for record in group
        }) != 1:
            errors.append(
                f"Question mismatch: {group_id}"
            )

    return errors


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Run dataset_builder first."
        )

    with DATASET_PATH.open(
        encoding="utf-8",
        newline=""
    ) as file:
        records = list(csv.DictReader(file))

    errors = validate_records(records)

    if len(records) != 520:
        errors.append(
            f"Expected 520 records, found {len(records)}"
        )

    counts = Counter(
        record["is_correct"]
        for record in records
    )

    if counts["1"] != 260 or counts["0"] != 260:
        errors.append("Dataset is not balanced as expected.")

    report = {
        "total_records": len(records),
        "correct_answers": counts["1"],
        "incorrect_answers": counts["0"],
        "validation_status": (
            "PASSED" if not errors else "FAILED"
        ),
        "error_count": len(errors),
        "errors": errors
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("=" * 60)
    print("AI SENTINEL - DATASET VALIDATION")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    if errors:
        raise SystemExit(1)

    print("\nAll structural dataset quality checks passed!")


if __name__ == "__main__":
    main()
