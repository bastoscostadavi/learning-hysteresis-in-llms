"""Download MMLU from HuggingFace and format as OpenAI fine-tuning JSONL."""

import json
from datasets import load_dataset
from config import SUBJECTS, TRAIN_DIR, TEST_DIR, SYSTEM_PROMPT, CHOICE_LABELS


def format_question(row: dict) -> str:
    """Format an MMLU row into a multiple-choice question string."""
    question = row["question"]
    choices = row["choices"]
    lines = [f"Question: {question}"]
    for label, choice in zip(CHOICE_LABELS, choices):
        lines.append(f"{label}) {choice}")
    return "\n".join(lines)


def format_training_example(row: dict) -> dict:
    """Convert an MMLU row to an OpenAI fine-tuning message format."""
    user_content = format_question(row)
    answer_letter = CHOICE_LABELS[row["answer"]]
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer_letter},
        ]
    }


def format_test_example(row: dict) -> dict:
    """Convert an MMLU row to a test example dict."""
    return {
        "question": format_question(row),
        "correct_answer": CHOICE_LABELS[row["answer"]],
    }


def download_and_prepare(subjects: list[str] | None = None):
    """Download MMLU and save formatted train/test files for each subject."""
    subjects = subjects or SUBJECTS

    print("Loading MMLU dataset from HuggingFace...")
    # cais/mmlu uses subject name as the config/subset
    for subject in subjects:
        print(f"\n--- Processing: {subject} ---")

        # Load auxiliary_train split for training
        train_ds = load_dataset("cais/mmlu", subject, split="auxiliary_train")
        # Load test split for evaluation
        test_ds = load_dataset("cais/mmlu", subject, split="test")

        # Format and save training data as JSONL
        train_path = TRAIN_DIR / f"{subject}.jsonl"
        with open(train_path, "w") as f:
            for row in train_ds:
                example = format_training_example(row)
                f.write(json.dumps(example) + "\n")
        print(f"  Training examples: {len(train_ds)} → {train_path}")

        # Format and save test data as JSON
        test_examples = [format_test_example(row) for row in test_ds]
        test_path = TEST_DIR / f"{subject}.json"
        with open(test_path, "w") as f:
            json.dump(test_examples, f, indent=2)
        print(f"  Test examples: {len(test_examples)} → {test_path}")

    print("\nData preparation complete.")


if __name__ == "__main__":
    download_and_prepare()
