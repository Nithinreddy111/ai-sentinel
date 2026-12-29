"""
AI Sentinel - Automated Response Generation Pipeline

Runs multiple language models on the same evaluation
questions and records genuine model-generated responses.
"""

import argparse
import csv
import gc
import hashlib
import json
import random
import statistics

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.model_loader import LanguageModel, MODELS


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data" / "processed" /
    "evaluation_dataset.csv"
)

SEED = 42

FIELDS = [
    "response_id",
    "question_id",
    "source",
    "split",
    "model_id",
    "model_revision",
    "generated_answer",
    "latency_seconds",
    "input_tokens",
    "output_tokens",
    "device",
    "status",
    "error"
]


def select_questions(records, limit=20):

    unique = {}

    for row in records:

        if row["split"] != "validation":
            continue

        if row["is_correct"] != "1":
            continue

        unique[row["question_id"]] = row

    questions = sorted(
        unique.values(),
        key=lambda row: row["question_id"]
    )

    rng = random.Random(SEED)
    rng.shuffle(questions)

    return questions[:limit]


def build_prompt(question, evidence=""):

    if evidence.strip():

        return (
            "Answer the question using the given context. "
            "Give a concise answer. If the context does not "
            "contain the answer, say 'Insufficient evidence'."
            f"\n\nQuestion: {question}"
            f"\n\nContext: {evidence}"
            "\n\nAnswer:"
        )

    return (
        "Answer the question accurately and concisely. "
        "If you do not know, say 'I do not know'."
        f"\n\nQuestion: {question}"
        "\n\nAnswer:"
    )


def save_responses(records, output_path):

    with output_path.open(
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


def summarize(records, model_metadata):

    summary = {}

    for model_id, metadata in model_metadata.items():

        rows = [
            row for row in records
            if row["model_id"] == model_id
        ]

        successful = [
            row for row in rows
            if row["status"] == "success"
        ]

        latencies = [
            row["latency_seconds"]
            for row in successful
        ]

        summary[model_id] = {
            **metadata,
            "attempted": len(rows),
            "successful": len(successful),
            "status_distribution": dict(
                Counter(
                    row["status"]
                    for row in rows
                )
            ),
            "mean_latency_seconds": (
                round(statistics.mean(latencies), 4)
                if latencies else None
            ),
            "median_latency_seconds": (
                round(statistics.median(latencies), 4)
                if latencies else None
            ),
            "total_output_tokens": sum(
                row["output_tokens"]
                for row in successful
            )
        }

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="AI Sentinel response generation"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results"
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")

    import torch
    import transformers

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            "Evaluation dataset missing. "
            "Run python main.py prepare first."
        )

    with DATASET_PATH.open(
        encoding="utf-8",
        newline=""
    ) as file:

        records = list(csv.DictReader(file))

    questions = select_questions(
        records,
        limit=args.limit
    )

    if not questions:
        raise ValueError(
            "No validation questions found."
        )

    responses = []
    model_metadata = {}

    attempted_target = len(questions) * len(MODELS)

    output_path = (
        output_dir / "model_responses.csv"
    )

    print("=" * 60)
    print("AI SENTINEL - RESPONSE GENERATION")
    print("=" * 60)

    print(f"Questions: {len(questions)}")
    print(f"Models: {len(MODELS)}")
    print(f"Expected attempts: {attempted_target}")

    print(
        "Question sources:",
        dict(Counter(
            row["source"] for row in questions
        ))
    )

    for model_key, model_id in MODELS.items():

        try:
            model = LanguageModel(model_key)

        except Exception as exc:

            model_metadata[model_id] = {
                "load_status": "failed",
                "load_error": type(exc).__name__
            }

            print(f"Model loading failed: {exc}")

            for question in questions:

                responses.append({
                    "response_id": (
                        f"{model_key}-"
                        f"{question['question_id']}"
                    ),
                    "question_id": question["question_id"],
                    "source": question["source"],
                    "split": question["split"],
                    "model_id": model_id,
                    "status": "model_load_failed",
                    "error": type(exc).__name__
                })

            save_responses(responses, output_path)
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            continue

        model_metadata[model_id] = {
            "load_status": "success",
            "revision": model.revision,
            "device": str(model.device),
            "load_seconds": model.load_seconds,
            "precision": "float32"
        }

        # Warm up the model before timed experiments.
        try:
            model.generate(
                "Answer briefly: What is 2 + 2?",
                max_new_tokens=8
            )
        except Exception as exc:
            print(f"Warm-up warning: {exc}")

        for index, question in enumerate(
            questions,
            start=1
        ):

            prompt = build_prompt(
                question["question"],
                question.get("reference_evidence", "")
            )

            row = {
                "response_id": (
                    f"{model_key}-"
                    f"{question['question_id']}"
                ),
                "question_id": question["question_id"],
                "source": question["source"],
                "split": question["split"],
                "model_id": model_id,
                "model_revision": model.revision,
                "device": str(model.device),
                "error": ""
            }

            try:

                result = model.generate(prompt)

                row.update({
                    "generated_answer": result["answer"],
                    "latency_seconds": result["latency_seconds"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "status": (
                        "success"
                        if result["answer"]
                        else "empty_response"
                    )
                })

            except Exception as exc:

                row.update({
                    "generated_answer": "",
                    "latency_seconds": "",
                    "input_tokens": "",
                    "output_tokens": "",
                    "status": "generation_failed",
                    "error": type(exc).__name__
                })

            responses.append(row)

            # Save after every response.
            save_responses(responses, output_path)

            print(
                f"[{model_key}] "
                f"{index}/{len(questions)} "
                f"- {row['status']}",
                flush=True
            )

        # Release memory before loading the next model.
        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "run_timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "dataset_sha256": hashlib.sha256(
            DATASET_PATH.read_bytes()
        ).hexdigest(),
        "split": "validation",
        "seed": SEED,
        "questions": len(questions),
        "question_ids": [
            row["question_id"]
            for row in questions
        ],
        "total_attempts": len(responses),
        "total_successful": sum(
            row["status"] == "success"
            for row in responses
        ),
        "max_input_tokens": 512,
        "max_new_tokens": 64,
        "decoding": "greedy",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "models": summarize(
            responses,
            model_metadata
        )
    }

    summary_path = (
        output_dir / "model_run_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\nGENERATION COMPLETE")
    print(json.dumps(summary, indent=4))
    print(f"\nResponses: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
