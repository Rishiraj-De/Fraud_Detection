import argparse

from fraud_detection.pipeline import run_pipeline


def main() -> None:
    """CLI entrypoint to run the full fraud detection pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Credit Card Fraud Detection training and evaluation pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to creditcard.csv (defaults to ./creditcard.csv or ~/Downloads/creditcard.csv).",
    )
    args = parser.parse_args()

    results = run_pipeline(data_path=args.data_path, verbose=True)

    print("\n=== ANN Evaluation ===")
    print(results["ann"]["classification_report_text"])
    print("Confusion Matrix:", results["ann"]["confusion_matrix"])
    print("PR-AUC:", results["ann"]["pr_auc"])

    print("\n=== Logistic Regression Evaluation ===")
    lr = results["logistic_regression"]
    print(f"Accuracy = {lr['accuracy'] * 100}%")
    print(f"Precision = {lr['precision'] * 100}%")
    print(f"Recall = {lr['recall'] * 100}%")
    print(f"F1 Score = {lr['f1_score'] * 100}%")
    print(f"PR-AUC = {lr['pr_auc']}")
    print("Confusion Matrix:", lr["confusion_matrix"])

    print("\n=== XGBoost Evaluation ===")
    xgb_res = results["xgboost"]
    print("Best Parameters:", xgb_res["best_params"])
    print("Best CV Accuracy:", xgb_res["best_cv_accuracy"])
    print("Test Accuracy:", xgb_res["test_accuracy"])
    print(xgb_res["classification_report_text"])
    print("Confusion Matrix:", xgb_res["confusion_matrix"])


if __name__ == "__main__":
    main()
