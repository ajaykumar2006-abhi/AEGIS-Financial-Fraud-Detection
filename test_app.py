"""Automated tests for AEGIS data handling, scoring, reporting and navigation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from model import (
    FEATURE_COLUMNS,
    TransactionPreprocessor,
    load_artifact,
    load_metadata,
)
from utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    FraudDataError,
    apply_risk_bands,
    build_pdf_report,
    classification_metrics,
    csv_report,
    load_default_transactions,
    pr_curve,
    risk_band,
    roc_curve_frame,
    score_probabilities,
    score_transactions,
    signed_feature_contributions,
    suspicious_patterns,
    threshold_curve,
    validate_transactions,
)


@pytest.fixture(scope="module")
def transactions() -> tuple[pd.DataFrame, dict]:
    return load_default_transactions()


@pytest.fixture(scope="module")
def artifact() -> dict:
    return load_artifact()


@pytest.fixture(scope="module")
def scored(artifact, transactions) -> pd.DataFrame:
    df, _ = transactions
    return score_transactions(artifact, df, threshold=artifact["threshold"])


def test_required_files_exist() -> None:
    assert DEFAULT_DATA_PATH.exists()
    assert DEFAULT_MODEL_PATH.exists()
    for name in ["app.py", "model.py", "utils.py", "requirements.txt", "README.md"]:
        assert (Path(__file__).parent / name).exists()


def test_default_data_is_valid(transactions) -> None:
    df, report = transactions
    assert len(df) > 50_000
    assert set(["Time", "Amount", "Class"]).issubset(df.columns)
    assert df["Class"].isin([0, 1]).all()
    assert report["fraud_count"] > 400
    assert 0 < report["fraud_rate"] < 0.02


def test_schema_validation_rejects_missing_features(transactions) -> None:
    df, _ = transactions
    with pytest.raises(FraudDataError, match="Missing required columns"):
        validate_transactions(df.drop(columns=["V12"]), require_label=False)


def test_empty_input_is_rejected() -> None:
    with pytest.raises(FraudDataError, match="empty"):
        validate_transactions(pd.DataFrame())


def test_labels_are_optional_for_batch() -> None:
    raw = pd.read_csv(DEFAULT_DATA_PATH, nrows=120)
    clean, report = validate_transactions(raw.drop(columns=["Class"]), require_label=False)
    assert "Class" not in clean.columns
    assert report["fraud_count"] is None
    assert len(clean) == 120


def test_labels_are_required_for_training() -> None:
    raw = pd.read_csv(DEFAULT_DATA_PATH, nrows=200)
    with pytest.raises(FraudDataError, match="Missing required columns"):
        validate_transactions(raw.drop(columns=["Class"]), require_label=True)


def _balanced_raw(rows: int = 650) -> pd.DataFrame:
    all_rows = pd.read_csv(DEFAULT_DATA_PATH)
    legitimate = all_rows[all_rows["Class"] == 0].head(rows)
    fraud = all_rows[all_rows["Class"] == 1].head(5)
    return pd.concat([legitimate, fraud], ignore_index=True)


def test_duplicates_and_missing_rows_are_removed() -> None:
    base = _balanced_raw().drop_duplicates().reset_index(drop=True)
    base.loc[0, "Amount"] = np.nan
    raw = pd.concat([base, base.dropna(subset=["Amount"]).head(4)], ignore_index=True)
    clean, report = validate_transactions(raw, require_label=True)
    assert report["removed_missing"] == 1
    assert report["removed_duplicates"] == 4
    assert len(clean) == len(raw) - 5


def test_invalid_labels_and_negative_amounts_are_removed() -> None:
    raw = _balanced_raw().drop_duplicates().reset_index(drop=True)
    raw.loc[0, "Class"] = 7
    raw.loc[1, "Amount"] = -100
    clean, report = validate_transactions(raw, require_label=True)
    assert len(clean) == len(raw) - 2
    assert clean["Class"].isin([0, 1]).all()
    assert (clean["Amount"] >= 0).all()


def test_preprocessor_shape_and_finiteness(transactions) -> None:
    df, _ = transactions
    prep = TransactionPreprocessor().fit(df.head(3000))
    matrix = prep.transform(df.head(200))
    assert matrix.shape == (200, len(FEATURE_COLUMNS))
    assert np.isfinite(matrix).all()


def test_preprocessing_is_fit_on_training_only(transactions) -> None:
    df, _ = transactions
    train = df[df["Time"] < df["Time"].quantile(0.5)]
    prep = TransactionPreprocessor().fit(train)
    original_median = prep.amount_median
    prep.transform(df.tail(100))
    assert prep.amount_median == original_median


def test_missing_values_are_imputed_at_inference(transactions) -> None:
    df, _ = transactions
    prep = TransactionPreprocessor().fit(df.head(2000))
    row = df.iloc[[10]].copy()
    row.loc[:, "V3"] = np.nan
    matrix = prep.transform(row)
    assert matrix.shape[0] == 1
    assert np.isfinite(matrix).all()


def test_probabilities_are_calibrated_and_bounded(artifact, transactions) -> None:
    df, _ = transactions
    probabilities = score_probabilities(artifact, df.head(500))
    assert len(probabilities) == 500
    assert probabilities.min() >= 0
    assert probabilities.max() <= 1
    assert len(np.unique(probabilities)) > 10


def test_score_transactions_adds_review_fields(artifact, transactions) -> None:
    df, _ = transactions
    scored = score_transactions(artifact, df.head(200), threshold=0.2)
    for column in ["RiskProbability", "RiskBand", "ReviewAction"]:
        assert column in scored.columns
    assert scored["RiskProbability"].between(0, 1).all()
    assert scored["RiskBand"].notna().all()


def test_risk_band_boundaries() -> None:
    assert risk_band(0.8, 0.5) == "High predicted risk"
    assert risk_band(0.3, 0.5) == "Review recommended"
    assert risk_band(0.01, 0.5) == "Low predicted risk"


def test_threshold_changes_risk_band_without_rescoring(scored) -> None:
    low = apply_risk_bands(scored.head(100), 0.05)
    high = apply_risk_bands(scored.head(100), 0.95)
    assert (low["RiskBand"] == "High predicted risk").sum() >= (high["RiskBand"] == "High predicted risk").sum()


def test_classification_metrics_are_actual() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.3])
    metrics = classification_metrics(y_true, scores, 0.5)
    assert metrics["true_positive"] == 2
    assert metrics["false_negative"] == 1
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(2 / 3)


def test_saved_test_metrics_are_consistent(artifact) -> None:
    evaluation = artifact["evaluation"]
    metrics = classification_metrics(
        evaluation["y_test"], evaluation["selected_test_scores"], artifact["threshold"]
    )
    assert metrics["pr_auc"] == pytest.approx(artifact["metrics"]["pr_auc"], rel=1e-9)
    assert 0.5 < metrics["roc_auc"] <= 1
    assert 0 < metrics["pr_auc"] <= 1


def test_model_selection_uses_validation_pr_auc(artifact) -> None:
    comparison = artifact["comparison"]
    best = max(comparison, key=lambda name: comparison[name]["raw_validation_pr_auc"])
    assert best == artifact["model_name"]
    assert artifact["split"]["train_rows"] > artifact["split"]["test_rows"]
    assert artifact["split"]["train_end_time_hours"] < artifact["split"]["validation_end_time_hours"]


def test_metadata_matches_artifact(artifact) -> None:
    metadata = load_metadata()
    assert metadata["model_name"] == artifact["model_name"]
    assert metadata["threshold"] == pytest.approx(artifact["threshold"])
    assert metadata["metrics"]["pr_auc"] == pytest.approx(artifact["metrics"]["pr_auc"])


def test_curve_data_is_valid(artifact) -> None:
    evaluation = artifact["evaluation"]
    precision_recall = pr_curve(evaluation["y_test"], evaluation["selected_test_scores"])
    roc = roc_curve_frame(evaluation["y_test"], evaluation["selected_test_scores"])
    thresholds = threshold_curve(evaluation["y_test"], evaluation["selected_test_scores"])
    assert precision_recall["precision"].between(0, 1).all()
    assert roc["fpr"].between(0, 1).all() and roc["tpr"].between(0, 1).all()
    assert thresholds["threshold"].is_monotonic_increasing


def test_suspicious_pattern_summary(scored) -> None:
    summary = suspicious_patterns(scored, 0.3)
    assert summary["high_count"] == int((scored["RiskProbability"] >= 0.3).sum())
    assert summary["high_rate"] > 0
    assert "amount_bands" in summary and not summary["amount_bands"].empty
    assert "hourly" in summary and not summary["hourly"].empty


def test_shap_explanation_or_labelled_fallback(artifact, scored) -> None:
    row = scored.sort_values("RiskProbability", ascending=False).head(1)
    contributions, method = signed_feature_contributions(artifact, row)
    assert len(contributions) > 0
    assert "SHAP" in method or "Occlusion" in method
    assert contributions["Contribution"].notna().all()
    assert method.startswith("SHAP") or method.startswith("Occlusion")


def test_pdf_report_generation(artifact, scored) -> None:
    metrics = classification_metrics(
        artifact["evaluation"]["y_test"], artifact["evaluation"]["selected_test_scores"], artifact["threshold"]
    )
    patterns = suspicious_patterns(scored, artifact["threshold"])
    pdf = build_pdf_report(
        metrics,
        patterns,
        scored.sort_values("RiskProbability", ascending=False).head(20),
        artifact["threshold"],
        artifact["model_name"],
        len(scored),
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 4_000


def test_csv_export(artifact, scored) -> None:
    payload = csv_report(scored.head(25))
    text = payload.decode("utf-8-sig")
    assert text.count("\n") == 26
    assert "RiskProbability" in text
    assert "V28" in text


def _app() -> AppTest:
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    return at


def test_streamlit_home_renders() -> None:
    at = _app()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.radio[0].options == [
        "Risk Command Center",
        "Transaction Inspector",
        "Batch Investigation",
        "Model Intelligence",
        "Risk Reports",
    ]
    assert len(at.slider) == 1


@pytest.mark.parametrize(
    "page", ["Transaction Inspector", "Batch Investigation", "Model Intelligence", "Risk Reports"]
)
def test_streamlit_pages_render(page: str) -> None:
    at = _app()
    at.radio[0].set_value(page).run()
    assert not at.exception, [str(e.value) for e in at.exception]


def test_batch_demo_button_scores_records() -> None:
    at = _app()
    at.radio[0].set_value("Batch Investigation").run()
    labels = [button.label for button in at.button]
    assert "Load held-out evaluation batch" in labels
    at.button[labels.index("Load held-out evaluation batch")].click().run()
    assert not at.exception
    assert "aegis_batch" in at.session_state
    assert len(at.session_state["aegis_batch"]["data"]) > 1_000


def test_report_interface_generates_pdf() -> None:
    at = _app()
    at.radio[0].set_value("Risk Reports").run()
    labels = [button.label for button in at.button]
    assert "Generate risk report (PDF)" in labels
    at.button[labels.index("Generate risk report (PDF)")].click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["aegis_pdf"].startswith(b"%PDF")


# ------------------------------- calibration --------------------------------
def test_calibration_report_is_complete_and_evidence_based(artifact) -> None:
    report = artifact["calibration_report"]
    assert report["selected_method"] in {"raw", "sigmoid"}
    assert set(report["candidates"]) == {"raw", "sigmoid", "isotonic"}
    selected = [name for name, data in report["candidates"].items() if data["selected"]]
    assert selected == [report["selected_method"]]
    assert "log loss" in report["selection_rule"]
    for data in report["candidates"].values():
        metrics = data["probabilities"]
        assert 0 < metrics["brier"] < 1
        assert metrics["log_loss"] > 0
        assert 0 <= metrics["ece"] <= 0.2


def test_calibrated_probabilities_are_not_compressed(artifact) -> None:
    scores = np.asarray(artifact["evaluation"]["selected_test_scores"], dtype=float)
    # The previous raw-probability Platt fit saturated every extreme score at ~0.3466.
    assert scores.max() > 0.8
    assert (scores > 0.5).sum() >= 20
    assert (scores > artifact["threshold"]).sum() > 20


def test_calibration_metrics_recompute_from_stored_scores(artifact) -> None:
    from utils import probability_metrics

    evaluation = artifact["evaluation"]
    recomputed = probability_metrics(evaluation["y_test"], evaluation["selected_test_scores"])
    stored = artifact["calibration_report"]["test_probabilities"]
    assert recomputed["brier"] == pytest.approx(stored["brier"], rel=1e-9)
    assert recomputed["log_loss"] == pytest.approx(stored["log_loss"], rel=1e-9)
    assert recomputed["brier"] < 0.01
    assert recomputed["log_loss"] < 0.03


def test_threshold_comes_from_validation_not_test(artifact) -> None:
    from model import _best_threshold

    evaluation = artifact["evaluation"]
    validation_threshold, _ = _best_threshold(
        np.asarray(evaluation["y_validation"]), np.asarray(evaluation["logistic_validation_scores"])
    )
    test_threshold, _ = _best_threshold(
        np.asarray(evaluation["y_test"]), np.asarray(evaluation["selected_test_scores"])
    )
    assert artifact["threshold"] == pytest.approx(validation_threshold, rel=1e-9)
    assert artifact["threshold"] != pytest.approx(test_threshold, rel=1e-6)


def test_sigmoid_calibration_is_monotonic(artifact) -> None:
    from utils import apply_calibration

    raw = np.linspace(0.0, 1.0, 501)
    calibrated = apply_calibration(raw, artifact["calibration"])
    assert np.all(np.diff(calibrated) >= -1e-12)
    assert calibrated.min() >= 0 and calibrated.max() <= 1


def test_reliability_bins_account_for_every_row(artifact) -> None:
    from utils import reliability_bins

    evaluation = artifact["evaluation"]
    bins = reliability_bins(evaluation["y_test"], evaluation["selected_test_scores"])
    assert sum(row["count"] for row in bins) == len(evaluation["y_test"])
    populated = [row for row in bins if row["count"] >= 20]
    assert len(populated) >= 2


def test_probability_metrics_match_hand_calculation() -> None:
    from utils import probability_metrics

    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = probability_metrics(y_true, probabilities)
    assert metrics["brier"] == pytest.approx(np.mean((probabilities - y_true) ** 2))
    assert metrics["ece"] == pytest.approx(0.15)


def test_invalid_inputs_produce_different_risk_scores(artifact) -> None:
    df, _ = load_default_transactions()
    fraud = df[df["Class"] == 1].iloc[0]
    legit = df[df["Class"] == 0].iloc[0]
    columns = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
    suspicious = pd.DataFrame([{**{c: float(fraud[c]) for c in columns[:-1]}, "Amount": 500.0}])[columns]
    ordinary = pd.DataFrame([{**{c: float(legit[c]) for c in columns[:-1]}, "Amount": 5.0}])[columns]
    high = float(score_probabilities(artifact, suspicious)[0])
    low = float(score_probabilities(artifact, ordinary)[0])
    assert high > artifact["threshold"] > low
    assert high - low > 0.5
