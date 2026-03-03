from pathlib import Path

# --- Model ---
BASE_MODEL = "gpt-4o-mini-2024-07-18"

# --- Subjects ---
SUBJECTS = [
    "high_school_physics",
    "high_school_mathematics",
    "philosophy",
]

# --- Paths ---
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
RESULTS_DIR = PROJECT_DIR / "results"

# Ensure directories exist
for d in [TRAIN_DIR, TEST_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Fine-tuning hyperparameters ---
N_EPOCHS = 3
BATCH_SIZE = "auto"
LR_MULTIPLIER = "auto"

# --- Evaluation ---
SYSTEM_PROMPT = (
    "Answer the following multiple choice question. "
    "Reply with only the letter (A, B, C, or D)."
)

CHOICE_LABELS = ["A", "B", "C", "D"]
