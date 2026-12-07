from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from fraud_detection.config import RANDOM_STATE, TEST_SIZE, resolve_data_path


@dataclass
class DatasetSplit:
    """Container for train/test splits and scaled feature arrays."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    scaler: StandardScaler


def load_dataset(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load creditcard.csv into a DataFrame."""
    path = resolve_data_path(data_path)
    return pd.read_csv(path)


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute the dataset checks performed in the notebook."""
    null_counts = {str(col): int(count) for col, count in df.isnull().sum().items()}
    class_nunique = int(df["Class"].nunique())
    class_counts = {str(int(k)): int(v) for k, v in df["Class"].value_counts().items()}

    X = df.drop("Class", axis=1)
    y = df["Class"]

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_features": int(X.shape[1]),
        "null_counts": null_counts,
        "total_nulls": int(sum(null_counts.values())),
        "class_nunique": class_nunique,
        "class_counts": class_counts,
        "feature_names": list(X.columns),
        "x_head": X.head().to_dict(orient="records"),
        "y_head": [int(v) for v in y.head().tolist()],
    }


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Split features/target with stratification and apply StandardScaler."""
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        scaler=scaler,
    )
