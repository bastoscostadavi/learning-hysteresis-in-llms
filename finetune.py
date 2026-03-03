"""OpenAI fine-tuning API wrapper: upload, create job, poll, retrieve."""

import time
from openai import OpenAI
from config import BASE_MODEL, N_EPOCHS, BATCH_SIZE, LR_MULTIPLIER

client = OpenAI()


def upload_training_file(filepath: str) -> str:
    """Upload a JSONL training file to OpenAI. Returns the file ID."""
    print(f"Uploading {filepath}...")
    with open(filepath, "rb") as f:
        response = client.files.create(file=f, purpose="fine-tune")
    print(f"  File uploaded: {response.id}")
    return response.id


def create_finetuning_job(
    file_id: str,
    base_model: str = BASE_MODEL,
    suffix: str | None = None,
) -> str:
    """Create a fine-tuning job. Returns the job ID."""
    hyperparameters = {"n_epochs": N_EPOCHS}
    if BATCH_SIZE != "auto":
        hyperparameters["batch_size"] = BATCH_SIZE
    if LR_MULTIPLIER != "auto":
        hyperparameters["learning_rate_multiplier"] = LR_MULTIPLIER

    print(f"Creating fine-tuning job (base={base_model}, suffix={suffix})...")
    job = client.fine_tuning.jobs.create(
        training_file=file_id,
        model=base_model,
        suffix=suffix,
        hyperparameters=hyperparameters,
    )
    print(f"  Job created: {job.id} (status: {job.status})")
    return job.id


def wait_for_job(job_id: str, poll_interval: int = 30) -> str:
    """Poll a fine-tuning job until completion. Returns the fine-tuned model ID."""
    print(f"Waiting for job {job_id}...")
    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        status = job.status
        print(f"  Job {job_id}: {status}")

        if status == "succeeded":
            model_id = job.fine_tuned_model
            print(f"  Fine-tuned model: {model_id}")
            return model_id
        elif status in ("failed", "cancelled"):
            error_msg = getattr(job, "error", None)
            raise RuntimeError(
                f"Fine-tuning job {job_id} {status}. Error: {error_msg}"
            )

        time.sleep(poll_interval)


def finetune_model(
    filepath: str,
    base_model: str = BASE_MODEL,
    suffix: str | None = None,
) -> str:
    """End-to-end: upload file, create job, wait, return fine-tuned model ID."""
    file_id = upload_training_file(filepath)
    job_id = create_finetuning_job(file_id, base_model, suffix)
    model_id = wait_for_job(job_id)
    return model_id
