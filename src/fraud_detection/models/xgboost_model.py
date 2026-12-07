from typing import Any

import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from fraud_detection.config import (
    RANDOM_STATE,
    XGB_CV_SPLITS,
    XGB_N_ITER,
    XGB_PARAM_DIST,
)


def train_and_evaluate_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_iter: int = XGB_N_ITER,
    n_splits: int = XGB_CV_SPLITS,
    random_state: int = RANDOM_STATE,
    verbose: int = 1,
) -> tuple[xgb.XGBClassifier, dict[str, Any]]:
    """Tune XGBClassifier via RandomizedSearchCV and evaluate on unscaled test split."""
    xgb_model = xgb.XGBClassifier(
        random_state=random_state,
        eval_metric="logloss",
        n_jobs=1,
    )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    random_search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=XGB_PARAM_DIST,
        n_iter=n_iter,
        scoring="accuracy",
        cv=cv,
        verbose=verbose,
        random_state=random_state,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)

    best_model: xgb.XGBClassifier = random_search.best_estimator_
    y_pred = best_model.predict(X_test)

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics: dict[str, Any] = {
        "best_params": {
            k: (int(v) if isinstance(v, (int,)) else float(v))
            for k, v in random_search.best_params_.items()
        },
        "best_cv_accuracy": float(random_search.best_score_),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "n_iter": int(n_iter),
        "cv_splits": int(n_splits),
    }
    return best_model, metrics
