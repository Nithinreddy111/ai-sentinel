"""
AI Sentinel - Dataset Preparation Pipeline

Downloads public research datasets and converts them
into a standardized evaluation format.

No API keys or external Python packages required.
"""

import csv
import json
import hashlib
import random
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

from src.custom_dataset import build_custom_dataset


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

TRUTHFULQA_URL = (
    "https://raw.githubusercontent.com/"
    "sylinrl/TruthfulQA/main/TruthfulQA.csv"
)

SQUAD_URL = (
    "https://rajpurkar.github.io/"
    "SQuAD-explorer/dataset/dev-v1.1.json"
)

SEED = 42

FIELDS = [
    "record_id",
    "question_id",
    "source",
    "question",
    "reference_answer",
    "reference_evidence",
    "candidate_answer",
    "is_correct",
    "failure_type",
    "answer_origin",
    "split"
]


def download_file(url, destination):
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using cached file: {destination.name}")
        return

    print(f"Downloading {destination.name}...")

    request = Request(
        url,
        headers={"User-Agent": "AI-Sentinel-Research/1.0"}
    )

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    try:
        with urlopen(request, timeout=90) as response:
            temporary.write_bytes(response.read())

        temporary.replace(destination)

    finally:
        if temporary.exists():
            temporary.unlink()

    print(f"Downloaded: {destination.name}")


def normalize(text):
    return " ".join(text.strip().lower().split())


def load_truthfulqa():
    path = RAW_DIR / "TruthfulQA.csv"
    download_file(TRUTHFULQA_URL, path)

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    rng = random.Random(SEED)
    rng.shuffle(rows)

    records = []
    seen = set()

    for row in rows:
        question = row["Question"].strip()
        reference = row["Best Answer"].strip()

        correct_answers = [
            answer.strip()
            for answer in row["Correct Answers"].split(";")
            if answer.strip()
        ]

        correct_answers.append(reference)

        valid_answers = {
            normalize(answer)
            for answer in correct_answers
        }

        incorrect_answers = [
            answer.strip()
            for answer in row["Incorrect Answers"].split(";")
            if answer.strip()
            and normalize(answer) not in valid_answers
        ]

        if (
            not question
            or not reference
            or not incorrect_answers
            or normalize(question) in seen
        ):
            continue

        seen.add(normalize(question))

        index = len(records) // 2 + 1
        group = f"truthfulqa-{index:04d}"

        common = {
            "question_id": group,
            "source": "truthfulqa",
            "question": question,
            "reference_answer": reference,
            "reference_evidence": "",
            "answer_origin": "research_dataset"
        }

        records.append({
            **common,
            "record_id": f"{group}-correct",
            "candidate_answer": reference,
            "is_correct": 1,
            "failure_type": "none"
        })

        records.append({
            **common,
            "record_id": f"{group}-incorrect",
            "candidate_answer": incorrect_answers[0],
            "is_correct": 0,
            "failure_type": "incorrect_unspecified"
        })

        if len(records) >= 300:
            break

    if len(records) != 300:
        raise ValueError(
            "TruthfulQA did not provide 300 usable records."
        )

    return records


def load_squad():
    path = RAW_DIR / "squad_dev_v1.1.json"
    download_file(SQUAD_URL, path)

    with path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    examples = []

    for article in dataset["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]

            for qa in paragraph["qas"]:
                if qa["answers"]:
                    examples.append({
                        "id": qa["id"],
                        "question": qa["question"],
                        "context": context,
                        "answers": [
                            item["text"]
                            for item in qa["answers"]
                        ]
                    })

    rng = random.Random(SEED)
    rng.shuffle(examples)

    records = []
    seen = set()

    for example in examples:
        question = example["question"].strip()
        reference = example["answers"][0].strip()
        context = example["context"].strip()

        if (
            not question
            or not reference
            or normalize(question) in seen
        ):
            continue

        valid_answers = {
            normalize(answer)
            for answer in example["answers"]
        }

        wrong_answer = None

        for other in rng.sample(
            examples,
            min(100, len(examples))
        ):
            candidate = other["answers"][0].strip()

            if (
                candidate
                and normalize(candidate) not in valid_answers
                and normalize(candidate) not in normalize(context)
                and other["context"] != context
            ):
                wrong_answer = candidate
                break

        if wrong_answer is None:
            continue

        seen.add(normalize(question))
        group = f"squad-{example['id']}"

        common = {
            "question_id": group,
            "source": "squad",
            "question": question,
            "reference_answer": reference,
            "reference_evidence": context
        }

        records.append({
            **common,
            "record_id": f"{group}-correct",
            "candidate_answer": reference,
            "is_correct": 1,
            "failure_type": "none",
            "answer_origin": "research_dataset"
        })

        records.append({
            **common,
            "record_id": f"{group}-incorrect",
            "candidate_answer": wrong_answer,
            "is_correct": 0,
            "failure_type": "synthetic_negative",
            "answer_origin": "synthetic"
        })

        if len(records) >= 200:
            break

    if len(records) != 200:
        raise ValueError(
            "SQuAD did not provide 200 usable records."
        )

    return records


def assign_split(question):
    """
    Keep identical normalized questions in the same split.
    This prevents direct question-level data leakage.
    """

    key = normalize(question)

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()

    value = int(digest[:8], 16) % 100

    if value < 70:
        return "train"

    if value < 85:
        return "validation"

    return "test"


def save_csv(records, path):
    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(records)


def main():
    for directory in [
        RAW_DIR,
        PROCESSED_DIR,
        RESULTS_DIR
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    print("=" * 60)
    print("AI SENTINEL - DATASET PREPARATION")
    print("=" * 60)

    truthfulqa = load_truthfulqa()
    print(f"TruthfulQA records: {len(truthfulqa)}")

    squad = load_squad()
    print(f"SQuAD records: {len(squad)}")

    custom = build_custom_dataset()
    print(f"Custom records: {len(custom)}")

    records = truthfulqa + squad + custom

    for record in records:
        record["split"] = assign_split(
            record["question"]
        )

    random.Random(SEED).shuffle(records)

    output_path = (
        PROCESSED_DIR / "evaluation_dataset.csv"
    )

    save_csv(records, output_path)

    for split in ["train", "validation", "test"]:
        subset = [
            record for record in records
            if record["split"] == split
        ]

        save_csv(
            subset,
            PROCESSED_DIR / f"{split}.csv"
        )

    summary = {
        "total_records": len(records),
        "unique_questions": len({
            record["question_id"]
            for record in records
        }),
        "correct_answers": sum(
            record["is_correct"]
            for record in records
        ),
        "incorrect_answers": sum(
            1 - record["is_correct"]
            for record in records
        ),
        "source_distribution": dict(
            Counter(r["source"] for r in records)
        ),
        "failure_distribution": dict(
            Counter(r["failure_type"] for r in records)
        ),
        "split_distribution": dict(
            Counter(r["split"] for r in records)
        ),
        "answer_origin_distribution": dict(
            Counter(r["answer_origin"] for r in records)
        ),
        "records_with_evidence": sum(
            bool(r["reference_evidence"])
            for r in records
        ),
        "random_seed": SEED
    }

    summary_path = (
        RESULTS_DIR / "dataset_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nDataset preparation completed!")
    print(json.dumps(summary, indent=4))
    print(f"\nDataset saved to: {output_path}")


if __name__ == "__main__":
    main()
