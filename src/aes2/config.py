"""Path and hyperparameter configuration (single source of truth)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SUBMISSIONS_DIR = ROOT / "submissions"

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
SAMPLE_SUB_CSV = DATA_DIR / "sample_submission.csv"

# model / tokenizer
MODEL_NAME = "microsoft/deberta-v3-base"
EXTRA_TOKENS = ("\n", "  ")  # newline and double-space (DeBERTa would ignore them)

# training
MAX_LENGTH = 768
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRAD_ACCUM = 1
N_FOLDS = 5
SEED = 42

# labels
SCORE_MIN = 1
SCORE_MAX = 6
