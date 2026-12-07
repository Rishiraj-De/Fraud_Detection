from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader, TensorDataset

from fraud_detection.config import (
    ANN_BATCH_SIZE,
    ANN_EPOCHS,
    ANN_LEARNING_RATE,
    ANN_THRESHOLD,
)


class ANN(nn.Module):
    """Feed-forward neural network matching the notebook architecture."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def create_dataloaders(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    batch_size: int = ANN_BATCH_SIZE,
) -> tuple[DataLoader, DataLoader]:
    """Create PyTorch TensorDatasets and DataLoaders for training and testing."""
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32).unsqueeze(1)

    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.to_numpy(), dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    return train_loader, test_loader


def train_and_evaluate_ann(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    epochs: int = ANN_EPOCHS,
    batch_size: int = ANN_BATCH_SIZE,
    lr: float = ANN_LEARNING_RATE,
    threshold: float = ANN_THRESHOLD,
    verbose: bool = True,
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> tuple[ANN, dict[str, Any]]:
    """Train the PyTorch ANN with BCEWithLogitsLoss(pos_weight) and evaluate on test set."""
    train_loader, test_loader = create_dataloaders(
        X_train_scaled, y_train, X_test_scaled, y_test, batch_size=batch_size
    )

    fraud_count = y_train.sum()
    genuine_count = len(y_train) - fraud_count
    pos_weight = torch.tensor([genuine_count / fraud_count], dtype=torch.float32)

    network = ANN(input_dim=X_train_scaled.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(network.parameters(), lr=lr)

    epoch_losses: list[float] = []

    for epoch in range(epochs):
        network.train()
        running_loss = 0.0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            outputs = network(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_losses.append(float(epoch_train_loss))

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} ==> Train Loss: {epoch_train_loss:.4f}")
        if progress_callback is not None:
            progress_callback(epoch + 1, epochs, float(epoch_train_loss))

    network.eval()
    all_predictions: list[float] = []
    all_probabilities: list[float] = []
    all_labels: list[float] = []

    with torch.no_grad():
        for xb, yb in test_loader:
            outputs = network(xb)
            probabilities = torch.sigmoid(outputs)
            predicted = (probabilities >= threshold).float()

            all_predictions.extend(predicted.cpu().numpy().flatten().tolist())
            all_probabilities.extend(probabilities.cpu().numpy().flatten().tolist())
            all_labels.extend(yb.cpu().numpy().flatten().tolist())

    report_dict = classification_report(all_labels, all_predictions, output_dict=True)
    report_text = classification_report(all_labels, all_predictions)
    cm = confusion_matrix(all_labels, all_predictions).tolist()
    pr_auc = float(average_precision_score(all_labels, all_probabilities))
    accuracy = float(accuracy_score(all_labels, all_predictions))

    metrics: dict[str, Any] = {
        "pos_weight": float(pos_weight.item()),
        "fraud_count_train": int(fraud_count),
        "genuine_count_train": int(genuine_count),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(lr),
        "epoch_losses": epoch_losses,
        "accuracy": accuracy,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }
    return network, metrics
