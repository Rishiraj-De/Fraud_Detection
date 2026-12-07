from datetime import datetime
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from fraud_detection.config import ARTIFACTS_DIR, resolve_data_path
from fraud_detection.pipeline import load_results, run_pipeline

_CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1160px;
}

/* Crisp typography */
h1 {
    font-size: 1.75rem !important;
    font-weight: 650 !important;
    letter-spacing: -0.02em !important;
    color: #0F172A !important;
    margin-bottom: 0.15rem !important;
}

h2, h3 {
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    color: #0F172A !important;
}

/* Tab bar polish */
[data-baseweb="tab-list"] {
    gap: 1.25rem;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 0.75rem;
}

[data-baseweb="tab"] {
    padding-left: 0.15rem !important;
    padding-right: 0.15rem !important;
    padding-bottom: 0.6rem !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    color: #475569 !important;
}

[aria-selected="true"][data-baseweb="tab"] {
    color: #0F172A !important;
    font-weight: 600 !important;
}

/* Metric typography */
[data-testid="stMetricLabel"] {
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    font-size: 1.45rem !important;
    font-weight: 650 !important;
    font-variant-numeric: tabular-nums;
    color: #0F172A !important;
}

/* Bordered containers as crisp white cards on slate canvas */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-color: #E2E8F0 !important;
    border-radius: 8px !important;
}

/* Sidebar separation */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

/* Section micro-header */
.section-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin: 0.25rem 0 0.5rem 0;
}

.spec-row {
    display: flex;
    flex-wrap: wrap;
    gap: 1.5rem;
    font-size: 0.85rem;
    color: #334155;
    line-height: 1.5;
}

.spec-item strong {
    color: #0F172A;
    font-weight: 600;
}
</style>
"""


def _format_timestamp(iso_ts: str) -> str:
    """Format ISO timestamp cleanly for display."""
    try:
        dt = datetime.fromisoformat(iso_ts)
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return iso_ts


def _get_class_metrics(report: dict[str, Any], label_int: int) -> dict[str, float]:
    """Fetch per-class metrics from sklearn classification_report dict."""
    for key in (str(label_int), f"{label_int}.0"):
        if key in report:
            return report[key]
    raise KeyError(f"Class key {label_int} not found in classification report.")


def _classification_report_df(report: dict[str, Any]) -> pd.DataFrame:
    """Convert sklearn classification_report dict to a clean DataFrame."""
    rows = []
    class_0 = _get_class_metrics(report, 0)
    class_1 = _get_class_metrics(report, 1)
    entries = [
        ("Class 0 (Genuine)", class_0),
        ("Class 1 (Fraud)", class_1),
        ("Macro Avg", report["macro avg"]),
        ("Weighted Avg", report["weighted avg"]),
    ]
    for name, vals in entries:
        rows.append(
            {
                "Segment": name,
                "Precision": f"{float(vals['precision']):.4f}",
                "Recall": f"{float(vals['recall']):.4f}",
                "F1-Score": f"{float(vals['f1-score']):.4f}",
                "Support": f"{int(vals['support']):,}",
            }
        )
    return pd.DataFrame(rows)


def _confusion_breakdown_df(cm: list[list[int]]) -> pd.DataFrame:
    """Convert 2x2 confusion matrix into a structured outcome breakdown."""
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    total = tn + fp + fn + tp
    return pd.DataFrame(
        [
            {"Outcome": "True Negative (Genuine -> Genuine)", "Count": f"{tn:,}", "Share": f"{tn / total * 100:.3f}%"},
            {"Outcome": "False Positive (Genuine -> Fraud)", "Count": f"{fp:,}", "Share": f"{fp / total * 100:.3f}%"},
            {"Outcome": "False Negative (Fraud -> Genuine)", "Count": f"{fn:,}", "Share": f"{fn / total * 100:.3f}%"},
            {"Outcome": "True Positive (Fraud -> Fraud)", "Count": f"{tp:,}", "Share": f"{tp / total * 100:.3f}%"},
        ]
    )


def _confusion_matrix_chart(cm: list[list[int]], title: str = "Confusion Matrix", height: int = 240) -> alt.Chart:
    """Render a clean 2x2 confusion matrix heatmap."""
    records = [
        {"Actual": "Genuine (0)", "Predicted": "Genuine (0)", "Count": int(cm[0][0])},
        {"Actual": "Genuine (0)", "Predicted": "Fraud (1)", "Count": int(cm[0][1])},
        {"Actual": "Fraud (1)", "Predicted": "Genuine (0)", "Count": int(cm[1][0])},
        {"Actual": "Fraud (1)", "Predicted": "Fraud (1)", "Count": int(cm[1][1])},
    ]
    df_cm = pd.DataFrame(records)
    max_count = max(df_cm["Count"].max(), 1)
    df_cm["TextColor"] = df_cm["Count"].apply(
        lambda v: "#FFFFFF" if v > max_count * 0.45 else "#0F172A"
    )

    base = alt.Chart(df_cm).encode(
        x=alt.X("Predicted:N", sort=["Genuine (0)", "Fraud (1)"], title="Predicted"),
        y=alt.Y("Actual:N", sort=["Genuine (0)", "Fraud (1)"], title="Actual"),
    )

    heatmap = base.mark_rect(stroke="#CBD5E1", strokeWidth=1).encode(
        color=alt.Color(
            "Count:Q",
            scale=alt.Scale(range=["#F1F5F9", "#1E3A8A"]),
            legend=None,
        ),
        tooltip=["Actual", "Predicted", alt.Tooltip("Count:Q", format=",")],
    )

    text = base.mark_text(fontSize=14, fontWeight=600).encode(
        text=alt.Text("Count:Q", format=","),
        color=alt.Color("TextColor:N", scale=None),
    )

    chart = (heatmap + text).properties(height=height)
    if title:
        chart = chart.properties(title=title)

    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            labelFontSize=11.5,
            titleFontSize=11.5,
            titleColor="#475569",
            labelColor="#334155",
            labelAngle=0,
        )
        .configure_title(fontSize=13, fontWeight=600, anchor="start", color="#0F172A")
    )


def _comparison_df(results: dict[str, Any]) -> pd.DataFrame:
    """Build comparison table across all three models."""
    ann = results["ann"]
    ann_c1 = _get_class_metrics(ann["classification_report"], 1)
    ann_cm = ann["confusion_matrix"]

    lr = results["logistic_regression"]
    lr_cm = lr["confusion_matrix"]

    xgb_res = results["xgboost"]
    xgb_c1 = _get_class_metrics(xgb_res["classification_report"], 1)
    xgb_cm = xgb_res["confusion_matrix"]

    rows = [
        {
            "Model": "PyTorch ANN",
            "Accuracy": ann["accuracy"],
            "Fraud Precision": float(ann_c1["precision"]),
            "Fraud Recall": float(ann_c1["recall"]),
            "Fraud F1": float(ann_c1["f1-score"]),
            "PR-AUC": float(ann["pr_auc"]),
            "TP": int(ann_cm[1][1]),
            "FP": int(ann_cm[0][1]),
            "FN": int(ann_cm[1][0]),
        },
        {
            "Model": "Logistic Regression",
            "Accuracy": float(lr["accuracy"]),
            "Fraud Precision": float(lr["precision"]),
            "Fraud Recall": float(lr["recall"]),
            "Fraud F1": float(lr["f1_score"]),
            "PR-AUC": float(lr["pr_auc"]),
            "TP": int(lr_cm[1][1]),
            "FP": int(lr_cm[0][1]),
            "FN": int(lr_cm[1][0]),
        },
        {
            "Model": "XGBoost (RandomizedSearchCV)",
            "Accuracy": float(xgb_res["test_accuracy"]),
            "Fraud Precision": float(xgb_c1["precision"]),
            "Fraud Recall": float(xgb_c1["recall"]),
            "Fraud F1": float(xgb_c1["f1-score"]),
            "PR-AUC": None,
            "TP": int(xgb_cm[1][1]),
            "FP": int(xgb_cm[0][1]),
            "FN": int(xgb_cm[1][0]),
        },
    ]
    return pd.DataFrame(rows)


def _metric_card(col: Any, label: str, value: str, help_text: str | None = None) -> None:
    """Render a metric inside a clean bordered container."""
    with col:
        with st.container(border=True):
            st.metric(label, value, help=help_text)


def _render_overview_tab(results: dict[str, Any]) -> None:
    dataset = results["dataset"]
    split = results["split"]
    fraud_total = int(dataset["class_counts"].get("1", 0))
    fraud_rate = (fraud_total / dataset["n_rows"]) * 100 if dataset["n_rows"] else 0.0

    c1, c2, c3, c4 = st.columns(4)
    _metric_card(c1, "Transactions", f"{dataset['n_rows']:,}", f"{fraud_total:,} fraud ({fraud_rate:.3f}%)")
    _metric_card(c2, "Features", str(dataset["n_features"]), "Time, V1–V28, Amount")
    _metric_card(c3, "Train Split (80%)", f"{split['train_rows']:,}", f"{split['train_fraud']:,} fraud cases")
    _metric_card(c4, "Test Split (20%)", f"{split['test_rows']:,}", f"{split['test_fraud']:,} fraud cases")

    comp_df = _comparison_df(results)

    with st.container(border=True):
        st.markdown('<p class="section-label">Test Set Summary</p>', unsafe_allow_html=True)
        display_df = comp_df.copy()
        for col in ("Accuracy", "Fraud Precision", "Fraud Recall", "Fraud F1", "PR-AUC"):
            display_df[col] = display_df[col].apply(
                lambda v: f"{v:.4f}" if pd.notna(v) else "—"
            )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.markdown('<p class="section-label">Fraud Class (Class 1) Performance</p>', unsafe_allow_html=True)
        melted = comp_df.melt(
            id_vars=["Model"],
            value_vars=["Fraud Precision", "Fraud Recall", "Fraud F1"],
            var_name="Metric",
            value_name="Score",
        )
        bars = (
            alt.Chart(melted)
            .mark_bar(size=28, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.08]), title="Score"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(range=["#1E3A8A", "#64748B", "#0F766E"]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                xOffset="Model:N",
                tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
            )
        )
        labels = (
            alt.Chart(melted)
            .mark_text(dy=-6, fontSize=11, fontWeight=600, color="#334155")
            .encode(
                x=alt.X("Metric:N"),
                y=alt.Y("Score:Q"),
                xOffset="Model:N",
                text=alt.Text("Score:Q", format=".2f"),
            )
        )
        chart = (
            (bars + labels)
            .properties(height=280)
            .configure_view(strokeWidth=0)
            .configure_axis(
                gridColor="#F1F5F9",
                domainColor="#CBD5E1",
                labelFontSize=12,
                titleFontSize=12,
                titleColor="#475569",
                labelColor="#334155",
            )
        )
        st.altair_chart(chart, use_container_width=True)

    st.markdown('<p class="section-label">Confusion Matrices (Test Split, n = 56,962)</p>', unsafe_allow_html=True)
    cm_cols = st.columns(3)
    cm_items = [
        ("PyTorch ANN", results["ann"]["confusion_matrix"]),
        ("Logistic Regression", results["logistic_regression"]["confusion_matrix"]),
        ("XGBoost", results["xgboost"]["confusion_matrix"]),
    ]
    for col, (name, cm) in zip(cm_cols, cm_items):
        with col:
            with st.container(border=True):
                st.altair_chart(_confusion_matrix_chart(cm, title=name, height=210), use_container_width=True)


def _render_dataset_tab(results: dict[str, Any]) -> None:
    dataset = results["dataset"]
    split = results["split"]

    c1, c2, c3, c4 = st.columns(4)
    _metric_card(c1, "Rows", f"{dataset['n_rows']:,}")
    _metric_card(c2, "Columns", str(dataset["n_cols"]))
    _metric_card(c3, "Missing Values", str(dataset["total_nulls"]))
    _metric_card(c4, "Unique Classes", str(dataset["class_nunique"]))

    col_left, col_right = st.columns([3, 2])
    with col_left:
        with st.container(border=True):
            st.markdown('<p class="section-label">Class Distribution & Stratified Split</p>', unsafe_allow_html=True)
            full_g = int(dataset["class_counts"].get("0", 0))
            full_f = int(dataset["class_counts"].get("1", 0))
            split_df = pd.DataFrame(
                [
                    {
                        "Subset": "Full Dataset",
                        "Genuine (0)": f"{full_g:,}",
                        "Fraud (1)": f"{full_f:,}",
                        "Fraud %": f"{full_f / dataset['n_rows'] * 100:.3f}%",
                        "Total": f"{dataset['n_rows']:,}",
                    },
                    {
                        "Subset": "Train (80%)",
                        "Genuine (0)": f"{split['train_genuine']:,}",
                        "Fraud (1)": f"{split['train_fraud']:,}",
                        "Fraud %": f"{split['train_fraud'] / split['train_rows'] * 100:.3f}%",
                        "Total": f"{split['train_rows']:,}",
                    },
                    {
                        "Subset": "Test (20%)",
                        "Genuine (0)": f"{split['test_genuine']:,}",
                        "Fraud (1)": f"{split['test_fraud']:,}",
                        "Fraud %": f"{split['test_fraud'] / split['test_rows'] * 100:.3f}%",
                        "Total": f"{split['test_rows']:,}",
                    },
                ]
            )
            st.dataframe(split_df, use_container_width=True, hide_index=True)
            st.caption(
                "train_test_split(test_size=0.2, random_state=42, stratify=y). "
                "StandardScaler fit on X_train and applied to X_test for ANN and Logistic Regression."
            )

    with col_right:
        with st.container(border=True):
            st.markdown('<p class="section-label">Null Value Check (df.isnull().sum())</p>', unsafe_allow_html=True)
            null_df = pd.DataFrame(
                [{"Column": col, "Nulls": count} for col, count in dataset["null_counts"].items()]
            )
            st.dataframe(null_df, use_container_width=True, hide_index=True, height=205)

    with st.container(border=True):
        st.markdown('<p class="section-label">Feature Preview — X.head()</p>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(dataset["x_head"]), use_container_width=True)

    with st.container(border=True):
        st.markdown('<p class="section-label">Target Preview — y.head()</p>', unsafe_allow_html=True)
        y_df = pd.DataFrame(
            [{"Row": idx, "Class": val} for idx, val in enumerate(dataset["y_head"])]
        )
        st.dataframe(y_df, use_container_width=False, hide_index=True)


def _render_ann_tab(results: dict[str, Any]) -> None:
    ann = results["ann"]
    c1_metrics = _get_class_metrics(ann["classification_report"], 1)

    m1, m2, m3, m4, m5 = st.columns(5)
    _metric_card(m1, "Accuracy", f"{ann['accuracy'] * 100:.2f}%")
    _metric_card(m2, "Fraud Precision", f"{c1_metrics['precision']:.2f}")
    _metric_card(m3, "Fraud Recall", f"{c1_metrics['recall']:.2f}")
    _metric_card(m4, "Fraud F1", f"{c1_metrics['f1-score']:.2f}")
    _metric_card(m5, "PR-AUC", f"{ann['pr_auc']:.4f}")

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="spec-row">
                <span class="spec-item"><strong>Architecture:</strong> 30 &rarr; 64 (ReLU, Dropout 0.3) &rarr; 32 (ReLU, Dropout 0.2) &rarr; 1</span>
                <span class="spec-item"><strong>Loss:</strong> BCEWithLogitsLoss (pos_weight={ann['pos_weight']:.2f})</span>
                <span class="spec-item"><strong>Optimizer:</strong> Adam (lr={ann['learning_rate']})</span>
                <span class="spec-item"><strong>Training:</strong> batch_size={ann['batch_size']}, epochs={ann['epochs']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        with st.container(border=True):
            losses = ann["epoch_losses"]
            st.markdown(
                f'<p class="section-label">Training Loss (Epoch 1: {losses[0]:.4f} &rarr; Epoch {len(losses)}: {losses[-1]:.4f})</p>',
                unsafe_allow_html=True,
            )
            loss_df = pd.DataFrame(
                {"Epoch": list(range(1, len(losses) + 1)), "Train Loss": losses}
            )
            base_loss = alt.Chart(loss_df).encode(
                x=alt.X("Epoch:Q", title="Epoch"),
                y=alt.Y("Train Loss:Q", title="Train Loss"),
                tooltip=["Epoch", alt.Tooltip("Train Loss:Q", format=".4f")],
            )
            area = base_loss.mark_area(color="#1E3A8A", opacity=0.08)
            line = base_loss.mark_line(color="#1E3A8A", strokeWidth=2)
            loss_chart = (
                (area + line)
                .properties(height=250)
                .configure_view(strokeWidth=0)
                .configure_axis(
                    gridColor="#F1F5F9",
                    domainColor="#CBD5E1",
                    labelFontSize=11.5,
                    titleFontSize=11.5,
                    titleColor="#475569",
                    labelColor="#334155",
                )
            )
            st.altair_chart(loss_chart, use_container_width=True)

    with col_right:
        with st.container(border=True):
            st.markdown('<p class="section-label">Confusion Matrix</p>', unsafe_allow_html=True)
            st.altair_chart(
                _confusion_matrix_chart(ann["confusion_matrix"], title="", height=250),
                use_container_width=True,
            )

    with st.container(border=True):
        st.markdown('<p class="section-label">Classification Report</p>', unsafe_allow_html=True)
        st.dataframe(
            _classification_report_df(ann["classification_report"]),
            use_container_width=True,
            hide_index=True,
        )


def _render_logistic_tab(results: dict[str, Any]) -> None:
    lr = results["logistic_regression"]

    m1, m2, m3, m4, m5 = st.columns(5)
    _metric_card(m1, "Accuracy", f"{lr['accuracy'] * 100:.4f}%")
    _metric_card(m2, "Precision", f"{lr['precision'] * 100:.2f}%")
    _metric_card(m3, "Recall", f"{lr['recall'] * 100:.2f}%")
    _metric_card(m4, "F1 Score", f"{lr['f1_score'] * 100:.2f}%")
    _metric_card(m5, "PR-AUC", f"{lr['pr_auc']:.4f}")

    with st.container(border=True):
        st.markdown(
            """
            <div class="spec-row">
                <span class="spec-item"><strong>Estimator:</strong> sklearn.linear_model.LogisticRegression()</span>
                <span class="spec-item"><strong>Features:</strong> StandardScaler-transformed (X_train_scaled / X_test_scaled)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns([2, 3])
    with col_left:
        with st.container(border=True):
            st.markdown('<p class="section-label">Confusion Matrix</p>', unsafe_allow_html=True)
            st.altair_chart(
                _confusion_matrix_chart(lr["confusion_matrix"], title="", height=240),
                use_container_width=True,
            )

    with col_right:
        with st.container(border=True):
            st.markdown('<p class="section-label">Prediction Breakdown</p>', unsafe_allow_html=True)
            st.dataframe(
                _confusion_breakdown_df(lr["confusion_matrix"]),
                use_container_width=True,
                hide_index=True,
            )


def _render_xgboost_tab(results: dict[str, Any]) -> None:
    xgb_res = results["xgboost"]
    c1_metrics = _get_class_metrics(xgb_res["classification_report"], 1)

    m1, m2, m3, m4, m5 = st.columns(5)
    _metric_card(m1, "Best CV Accuracy", f"{xgb_res['best_cv_accuracy']:.6f}")
    _metric_card(m2, "Test Accuracy", f"{xgb_res['test_accuracy']:.6f}")
    _metric_card(m3, "Fraud Precision", f"{c1_metrics['precision']:.2f}")
    _metric_card(m4, "Fraud Recall", f"{c1_metrics['recall']:.2f}")
    _metric_card(m5, "Fraud F1", f"{c1_metrics['f1-score']:.2f}")

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="spec-row">
                <span class="spec-item"><strong>Estimator:</strong> XGBClassifier(random_state=42, eval_metric='logloss')</span>
                <span class="spec-item"><strong>Search:</strong> RandomizedSearchCV(n_iter={xgb_res['n_iter']}, scoring='accuracy')</span>
                <span class="spec-item"><strong>CV:</strong> StratifiedKFold(n_splits={xgb_res['cv_splits']}, shuffle=True)</span>
                <span class="spec-item"><strong>Features:</strong> Unscaled X_train / X_test</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown('<p class="section-label">Best Parameters</p>', unsafe_allow_html=True)
            params_df = pd.DataFrame(
                [{"Parameter": k, "Value": str(v)} for k, v in xgb_res["best_params"].items()]
            )
            st.dataframe(params_df, use_container_width=True, hide_index=True, height=340)

    with col_right:
        with st.container(border=True):
            st.markdown('<p class="section-label">Confusion Matrix</p>', unsafe_allow_html=True)
            st.altair_chart(
                _confusion_matrix_chart(xgb_res["confusion_matrix"], title="", height=340),
                use_container_width=True,
            )

    with st.container(border=True):
        st.markdown('<p class="section-label">Classification Report</p>', unsafe_allow_html=True)
        st.dataframe(
            _classification_report_df(xgb_res["classification_report"]),
            use_container_width=True,
            hide_index=True,
        )


def render_dashboard() -> None:
    """Render the Fraud Detection Streamlit dashboard."""
    st.set_page_config(
        page_title="Credit Card Fraud Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    st.title("Credit Card Fraud Detection")
    st.caption(
        "PyTorch ANN, Logistic Regression, and XGBoost (RandomizedSearchCV) evaluated on creditcard.csv"
    )

    try:
        default_csv = str(resolve_data_path())
    except FileNotFoundError:
        default_csv = "creditcard.csv"

    with st.sidebar:
        st.subheader("Pipeline")
        data_path_input = st.text_input("Dataset path", value=default_csv)
        results = load_results(ARTIFACTS_DIR)
        button_label = "Re-run Training Pipeline" if results is not None else "Run Training Pipeline"

        if st.button(button_label, type="primary", use_container_width=True):
            progress_bar = st.progress(0, text="Starting pipeline...")

            def _on_ann_epoch(epoch: int, total_epochs: int, loss: float) -> None:
                pct = int((epoch / total_epochs) * 70)
                progress_bar.progress(
                    pct,
                    text=f"ANN Epoch {epoch}/{total_epochs} (Loss: {loss:.4f})",
                )

            try:
                with st.spinner("Training ANN, Logistic Regression, and XGBoost..."):
                    results = run_pipeline(
                        data_path=data_path_input,
                        artifacts_dir=ARTIFACTS_DIR,
                        verbose=False,
                        ann_progress_callback=_on_ann_epoch,
                    )
                progress_bar.progress(100, text="Pipeline complete.")
                st.rerun()
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Pipeline failed: {exc}")

        if results is not None:
            st.divider()
            st.markdown('<p class="section-label">Loaded Run</p>', unsafe_allow_html=True)
            st.caption(f"Timestamp: {_format_timestamp(results['generated_at'])}")
            st.caption(f"Dataset: {Path(results['data_path']).name}")

    if results is None:
        st.info(
            "No saved evaluation results found in artifacts/results.json. "
            "Click 'Run Training Pipeline' in the sidebar or run `python -m fraud_detection` to generate results."
        )
        return

    tab_overview, tab_data, tab_ann, tab_lr, tab_xgb = st.tabs(
        [
            "Overview",
            "Dataset & Split",
            "PyTorch ANN",
            "Logistic Regression",
            "XGBoost",
        ]
    )

    with tab_overview:
        _render_overview_tab(results)
    with tab_data:
        _render_dataset_tab(results)
    with tab_ann:
        _render_ann_tab(results)
    with tab_lr:
        _render_logistic_tab(results)
    with tab_xgb:
        _render_xgboost_tab(results)
