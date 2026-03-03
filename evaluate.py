"""Evaluate any model on any subject's test set."""

import json
import re
from pathlib import Path
from openai import OpenAI
from config import SUBJECTS, TEST_DIR, RESULTS_DIR, SYSTEM_PROMPT, CHOICE_LABELS

client = OpenAI()


def parse_answer(response_text: str) -> str | None:
    """Extract the answer letter (A-D) from model response."""
    text = response_text.strip().upper()
    # Direct single-letter match
    if text in CHOICE_LABELS:
        return text
    # Look for first occurrence of A, B, C, or D
    match = re.search(r"\b([A-D])\b", text)
    if match:
        return match.group(1)
    return None


def evaluate_model(
    model_id: str,
    subject: str,
    test_data: list[dict] | None = None,
) -> dict:
    """Evaluate a model on a subject's test set. Returns results dict."""
    # Load test data if not provided
    if test_data is None:
        test_path = TEST_DIR / f"{subject}.json"
        with open(test_path) as f:
            test_data = json.load(f)

    print(f"Evaluating {model_id} on {subject} ({len(test_data)} questions)...")

    num_correct = 0
    num_total = len(test_data)

    for i, example in enumerate(test_data):
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": example["question"]},
            ],
            max_tokens=5,
            temperature=0,
        )
        model_answer = parse_answer(response.choices[0].message.content)
        if model_answer == example["correct_answer"]:
            num_correct += 1

        if (i + 1) % 50 == 0:
            print(f"  Progress: {i + 1}/{num_total}")

    accuracy = num_correct / num_total if num_total > 0 else 0.0
    result = {
        "model_id": model_id,
        "subject": subject,
        "accuracy": round(accuracy, 4),
        "num_correct": num_correct,
        "num_total": num_total,
    }
    print(f"  Result: {num_correct}/{num_total} = {accuracy:.2%}")
    return result


def save_results(results: list[dict], filename: str):
    """Save a list of result dicts to a JSON file in the results directory."""
    path = RESULTS_DIR / filename
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {path}")


if __name__ == "__main__":
    # Quick test: evaluate base model on first subject
    from config import BASE_MODEL

    result = evaluate_model(BASE_MODEL, SUBJECTS[0])
    print(json.dumps(result, indent=2))
