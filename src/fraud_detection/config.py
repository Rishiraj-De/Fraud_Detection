from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = Path("creditcard.csv")
FALLBACK_DATA_PATH = Path.home() / "Downloads" / "creditcard.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_FILENAME = "results.json"

TEST_SIZE = 0.2
RANDOM_STATE = 42

ANN_BATCH_SIZE = 64
ANN_EPOCHS = 100
ANN_LEARNING_RATE = 0.001
ANN_THRESHOLD = 0.5

XGB_N_ITER = 30
XGB_CV_SPLITS = 5
XGB_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 500, 700],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "min_child_weight": [1, 3, 5, 7],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "gamma": [0, 0.1, 0.2, 0.5, 1],
    "reg_alpha": [0, 0.01, 0.1, 1],
    "reg_lambda": [1, 2, 5, 10],
}


def resolve_data_path(data_path: str | Path | None = None) -> Path:
    """Resolve the path to creditcard.csv."""
    if data_path is not None:
        candidate = Path(data_path)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Dataset not found at: {candidate}")

    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH

    project_csv = PROJECT_ROOT / "creditcard.csv"
    if project_csv.exists():
        return project_csv

    if FALLBACK_DATA_PATH.exists():
        return FALLBACK_DATA_PATH

    raise FileNotFoundError(
        "creditcard.csv not found in working directory, project root, or ~/Downloads."
    )
