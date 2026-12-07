# Credit Card Fraud Detection

Modular implementation of the credit card fraud detection workflow (`creditcard.csv`) with a Streamlit evaluation dashboard.

## Structure

- `src/fraud_detection/config.py` — constants, hyperparameter search space, and dataset path resolution
- `src/fraud_detection/data.py` — dataset loading, null/class checks, stratified 80/20 split, and `StandardScaler`
- `src/fraud_detection/models/ann.py` — PyTorch `ANN` (`30 -> 64 -> 32 -> 1`) with `BCEWithLogitsLoss(pos_weight)`
- `src/fraud_detection/models/logistic.py` — `LogisticRegression` on scaled features
- `src/fraud_detection/models/xgboost_model.py` — `XGBClassifier` tuned with `RandomizedSearchCV` (`StratifiedKFold`)
- `src/fraud_detection/pipeline.py` — end-to-end training runner and `artifacts/results.json` persistence
- `src/fraud_detection/dashboard.py` — Streamlit dashboard
- `app.py` — Streamlit entrypoint

## Usage

Run the training pipeline:

```powershell
$env:PYTHONPATH="src"; python -m fraud_detection
```

Launch the Streamlit dashboard:

```powershell
streamlit run app.py
```
