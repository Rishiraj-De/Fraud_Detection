import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import torch

from fraud_detection.config import (
    ANN_EPOCHS,
    ARTIFACTS_DIR,
    RESULTS_FILENAME,
    XGB_N_ITER,
    resolve_data_path,
)
from fraud_detection.data import inspect_dataset, load_dataset, split_and_scale
from fraud_detection.models import (
    train_and_evaluate_ann,
    train_and_evaluate_logistic,
    train_and_evaluate_xgboost,
)


def run_pipeline(
    data_path: str | Path | None = None,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    ann_epochs: int = ANN_EPOCHS,
    xgb_n_iter: int = XGB_N_ITER,
    verbose: bool = True,
    ann_progress_callback: Callable[[int, int, float], None] | None = None,
) -> dict[str, Any]:
    """Execute the full fraud detection pipeline and persist results."""
    resolved_path = resolve_data_path(data_path)
    df = load_dataset(resolved_path)
    dataset_info = inspect_dataset(df)
    split = split_and_scale(df)

    ann_model, ann_metrics = train_and_evaluate_ann(
        split.X_train_scaled,
        split.y_train,
        split.X_test_scaled,
        split.y_test,
        epochs=ann_epochs,
        verbose=verbose,
        progress_callback=ann_progress_callback,
    )

    logistic_model, logistic_metrics = train_and_evaluate_logistic(
        split.X_train_scaled,
        split.y_train,
        split.X_test_scaled,
        split.y_test,
    )

    xgb_model, xgb_metrics = train_and_evaluate_xgboost(
        split.X_train,
        split.y_train,
        split.X_test,
        split.y_test,
        n_iter=xgb_n_iter,
        verbose=1 if verbose else 0,
    )

    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_path": str(resolved_path),
        "dataset": dataset_info,
        "split": {
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
            "train_fraud": int(split.y_train.sum()),
            "train_genuine": int(len(split.y_train) - split.y_train.sum()),
            "test_fraud": int(split.y_test.sum()),
            "test_genuine": int(len(split.y_test) - split.y_test.sum()),
        },
        "ann": ann_metrics,
        "logistic_regression": logistic_metrics,
        "xgboost": xgb_metrics,
    }

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / RESULTS_FILENAME).open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    torch.save(ann_model.state_dict(), out_dir / "ann_model.pt")
    joblib.dump(split.scaler, out_dir / "scaler.joblib")
    joblib.dump(logistic_model, out_dir / "logistic_model.joblib")
    xgb_model.save_model(out_dir / "xgboost_model.json")

    return results


def load_results(artifacts_dir: str | Path = ARTIFACTS_DIR) -> dict[str, Any] | None:
    """Load saved pipeline results JSON if available."""
    results_file = Path(artifacts_dir) / RESULTS_FILENAME
    if not results_file.exists():
        return None
    with results_file.open("r", encoding="utf-8") as f:
        return json.load(f)
