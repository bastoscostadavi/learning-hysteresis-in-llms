"""Orchestrate the Phase 1 baseline experiment.

Steps:
  1. Prepare data (download MMLU, format as JSONL)
  2. Evaluate base model on all subjects (zero-shot baseline)
  3. Fine-tune one model per subject
  4. Evaluate each fine-tuned model on ALL subjects (3x3 transfer matrix)
  5. Save all results to results/baseline.json
"""

import json
from config import SUBJECTS, BASE_MODEL, TRAIN_DIR, RESULTS_DIR
from data_pipeline import download_and_prepare
from finetune import finetune_model
from evaluate import evaluate_model, save_results


def run_baseline():
    # ------------------------------------------------------------------
    # Step 1: Prepare data
    # ------------------------------------------------------------------
    print("=" * 60)
    print("STEP 1: Preparing data")
    print("=" * 60)
    download_and_prepare()

    # ------------------------------------------------------------------
    # Step 2: Zero-shot baseline — evaluate base model on all subjects
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2: Zero-shot baseline evaluation")
    print("=" * 60)
    baseline_results = []
    for subject in SUBJECTS:
        result = evaluate_model(BASE_MODEL, subject)
        result["training_subject"] = None  # base model, no fine-tuning
        baseline_results.append(result)

    # ------------------------------------------------------------------
    # Step 3: Fine-tune one model per subject
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3: Fine-tuning models")
    print("=" * 60)
    finetuned_models = {}  # subject -> model_id
    for subject in SUBJECTS:
        train_path = str(TRAIN_DIR / f"{subject}.jsonl")
        suffix = subject.replace("_", "-")[:18]  # OpenAI suffix max 18 chars
        model_id = finetune_model(train_path, BASE_MODEL, suffix)
        finetuned_models[subject] = model_id
        print(f"  {subject} → {model_id}")

    # ------------------------------------------------------------------
    # Step 4: Evaluate each fine-tuned model on ALL subjects (3x3 matrix)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4: Evaluating fine-tuned models (transfer matrix)")
    print("=" * 60)
    finetune_results = []
    for train_subject, model_id in finetuned_models.items():
        for test_subject in SUBJECTS:
            result = evaluate_model(model_id, test_subject)
            result["training_subject"] = train_subject
            finetune_results.append(result)

    # ------------------------------------------------------------------
    # Step 5: Save all results
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 5: Saving results")
    print("=" * 60)
    all_results = {
        "base_model": BASE_MODEL,
        "subjects": SUBJECTS,
        "finetuned_models": finetuned_models,
        "baseline_evaluations": baseline_results,
        "finetune_evaluations": finetune_results,
    }
    results_path = RESULTS_DIR / "baseline.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"All results saved to {results_path}")

    # Print quick summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Model':<30} {'Subject':<25} {'Accuracy':>8}")
    print("-" * 65)
    for r in baseline_results:
        print(f"{'base (' + BASE_MODEL + ')':<30} {r['subject']:<25} {r['accuracy']:>8.2%}")
    for r in finetune_results:
        label = f"ft-{r['training_subject']}"
        print(f"{label:<30} {r['subject']:<25} {r['accuracy']:>8.2%}")

    return all_results


if __name__ == "__main__":
    run_baseline()
