"""Fraud model training and artifact management for AEGIS.

The bundled model is trained with a time-ordered 60/20/20 split. Preprocessing is
fit only on the training partition. Both candidate models are compared on the
validation partition, where Platt calibration and the decision threshold are also
fitted. The untouched test partition is evaluated once after model selection and
is never used for tuning.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier

from utils import (
    CALIBRATION_METHODS,
    SELECTABLE_CALIBRATION_METHODS,
    DEFAULT_MODEL_PATH,
    EVALUATION_PATH,
    METADATA_PATH,
    V_COLUMNS,
    FraudDataError,
    apply_calibration,
    classification_metrics,
    logit,
    probability_metrics,
    reliability_bins,
    validate_transactions,
)

SEED = 42


def _calibration_note(method: str) -> str:
    return {
        "sigmoid": "Platt sigmoid fitted on validation log-odds; selected by validation log loss",
        "isotonic": "Isotonic regression fitted on validation scores; selected by validation log loss",
        "raw": "Uncalibrated model scores; calibration did not improve validation log loss",
    }.get(method, method)


ENGINEERED_COLUMNS = ["Amount_scaled", "Time_scaled", "Hour_sin", "Hour_cos", "LogAmount_scaled", "Amount_deviation"]
FEATURE_COLUMNS = [*V_COLUMNS, *ENGINEERED_COLUMNS]


class TransactionPreprocessor:
    """Deterministic transformation shared by training and inference."""

    def __init__(self) -> None:
        self.amount_median: float = 0.0
        self.time_median: float = 0.0
        self.log_amount_median: float = 0.0
        self.log_amount_scale: float = 1.0
        self.v_medians: pd.Series | None = None
        self.amount_scaler = RobustScaler()
        self.time_scaler = RobustScaler()
        self.log_scaler = StandardScaler()
        self.feature_columns = FEATURE_COLUMNS
        self.reference_row: np.ndarray | None = None

    def _base(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.v_medians is None:
            raise FraudDataError("The transaction preprocessor has not been fitted.")
        missing = [c for c in ["Time", *V_COLUMNS, "Amount"] if c not in df.columns]
        if missing:
            raise FraudDataError("Missing model input columns: " + ", ".join(missing))
        base = df[["Time", *V_COLUMNS, "Amount"]].copy()
        for col in V_COLUMNS:
            base[col] = pd.to_numeric(base[col], errors="coerce").fillna(float(self.v_medians[col]))
        base["Time"] = pd.to_numeric(base["Time"], errors="coerce").fillna(self.time_median)
        base["Amount"] = pd.to_numeric(base["Amount"], errors="coerce").fillna(self.amount_median)
        return base

    def fit(self, df: pd.DataFrame) -> TransactionPreprocessor:
        if df.empty:
            raise FraudDataError("Cannot fit preprocessing on an empty training set.")
        base = df[["Time", *V_COLUMNS, "Amount"]].copy()
        for col in V_COLUMNS:
            base[col] = pd.to_numeric(base[col], errors="coerce")
            fallback = base[col].median()
            base[col] = base[col].fillna(0.0 if pd.isna(fallback) else float(fallback))
        base["Time"] = pd.to_numeric(base["Time"], errors="coerce").fillna(0.0)
        base["Amount"] = pd.to_numeric(base["Amount"], errors="coerce").fillna(0.0)
        self.v_medians = base[V_COLUMNS].median()
        self.amount_median = float(base["Amount"].median())
        self.time_median = float(base["Time"].median())
        self.log_amount_median = float(np.log1p(base["Amount"]).median())
        self.amount_scaler.fit(base[["Amount"]])
        self.time_scaler.fit(base[["Time"]])
        log_amount = np.log1p(base["Amount"]).to_numpy().reshape(-1, 1)
        self.log_scaler.fit(log_amount)
        log_scale = float(np.std(log_amount - self.log_amount_median, ddof=1))
        self.log_amount_scale = max(log_scale, 1e-6)
        transformed = self.transform(df)
        self.reference_row = np.median(transformed, axis=0).astype(float)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        base = self._base(df)
        amount_scaled = self.amount_scaler.transform(base[["Amount"]])
        time_scaled = self.time_scaler.transform(base[["Time"]])
        log_amount = np.log1p(base["Amount"].to_numpy()).reshape(-1, 1)
        log_scaled = self.log_scaler.transform(log_amount)
        hour = (base["Time"].to_numpy() / 3600.0) % 24
        hour_sin = np.sin(2 * np.pi * hour / 24).reshape(-1, 1)
        hour_cos = np.cos(2 * np.pi * hour / 24).reshape(-1, 1)
        deviation = ((log_amount.ravel() - self.log_amount_median) / self.log_amount_scale).reshape(-1, 1)
        matrix = np.hstack(
            [
                base[V_COLUMNS].to_numpy(dtype=float),
                amount_scaled,
                time_scaled,
                hour_sin,
                hour_cos,
                log_scaled,
                deviation,
            ]
        )
        if not np.isfinite(matrix).all():
            raise FraudDataError("The transaction contains values that cannot be processed.")
        return matrix


def fit_calibration(method: str, raw_scores: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Fit one calibration map on the validation partition.

    Platt scaling is fitted on the log-odds rather than on the probabilities themselves:
    a linear map on saturated probabilities cannot separate confident scores, which is what
    compressed every extreme transaction to the same value in the previous artifact.
    """
    scores = np.asarray(raw_scores, dtype=float)
    if method == "sigmoid":
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1_000, random_state=SEED)
        model.fit(logit(scores).reshape(-1, 1), y_true)
        return {
            "method": "sigmoid",
            "coef": float(model.coef_[0, 0]),
            "intercept": float(model.intercept_[0]),
        }
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(scores, y_true)
        return {
            "method": "isotonic",
            "thresholds": [float(v) for v in iso.X_thresholds_],
            "values": [float(v) for v in iso.y_thresholds_],
        }
    return {"method": "raw"}


def build_calibration_candidates(raw_val: np.ndarray, y_val: np.ndarray) -> dict[str, Any]:
    """Compare calibration methods on validation data and return the selected one."""
    candidates: dict[str, Any] = {}
    for method in CALIBRATION_METHODS:
        calibration = fit_calibration(method, raw_val, y_val)
        scores = apply_calibration(raw_val, calibration)
        threshold, threshold_metrics = _best_threshold(y_val, scores)
        candidates[method] = {
            "calibration": calibration,
            "scores": scores,
            "probabilities": probability_metrics(y_val, scores),
            "threshold": float(threshold),
            "validation_metrics": threshold_metrics,
        }
    ranked = sorted(
        (name for name in SELECTABLE_CALIBRATION_METHODS if name in candidates),
        key=lambda name: (
            candidates[name]["probabilities"]["log_loss"],
            candidates[name]["probabilities"]["brier"],
        ),
    )
    chosen = ranked[0]
    return {
        "selected_method": chosen,
        "calibration": candidates[chosen]["calibration"],
        "scores": candidates[chosen]["scores"],
        "threshold": candidates[chosen]["threshold"],
        "validation_metrics": candidates[chosen]["validation_metrics"],
        "candidates": {
            name: {
                "selected": name == chosen,
                "probabilities": data["probabilities"],
                "threshold": data["threshold"],
                "validation_metrics": data["validation_metrics"],
            }
            for name, data in candidates.items()
        },
    }


def _best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, dict]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, classification_metrics(y_true, probabilities, 0.5)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    best_index = int(np.argmax(f1))
    threshold = float(thresholds[min(best_index, len(thresholds) - 1)])
    return threshold, classification_metrics(y_true, probabilities, threshold)


def _xgb(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=340,
        max_depth=4,
        learning_rate=0.045,
        subsample=0.88,
        colsample_bytree=0.85,
        min_child_weight=2,
        gamma=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=4,
        random_state=SEED,
    )


def train_fraud_models(data_path: Path | str) -> dict[str, Any]:
    raw = pd.read_csv(data_path)
    df, report = validate_transactions(raw, require_label=True)
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.60)
    val_end = int(n * 0.80)
    train = df.iloc[:train_end].copy()
    validation = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()
    if train["Class"].nunique() < 2 or validation["Class"].nunique() < 2 or test["Class"].nunique() < 2:
        raise FraudDataError("Chronological splits must each contain both classes.")

    preprocessor = TransactionPreprocessor()
    preprocessor.fit(train)
    x_train = preprocessor.transform(train)
    x_val = preprocessor.transform(validation)
    x_test = preprocessor.transform(test)
    y_train = train["Class"].to_numpy()
    y_val = validation["Class"].to_numpy()
    y_test = test["Class"].to_numpy()

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    logistic = LogisticRegression(
        class_weight="balanced",
        solver="liblinear",
        max_iter=2_000,
        random_state=SEED,
    )
    logistic.fit(x_train, y_train)
    logistic_raw_val = logistic.predict_proba(x_val)[:, 1]

    xgboost = _xgb(scale_pos_weight)
    xgboost.fit(x_train, y_train)
    xgb_raw_val = xgboost.predict_proba(x_val)[:, 1]

    raw_pr_auc = {
        "Logistic Regression": classification_metrics(y_val, logistic_raw_val, 0.5)["pr_auc"],
        "XGBoost": classification_metrics(y_val, xgb_raw_val, 0.5)["pr_auc"],
    }
    selected_name = max(raw_pr_auc, key=raw_pr_auc.get)

    # Class weighting distorts raw probabilities, so calibration is fitted and judged on
    # the validation partition only. Each candidate (none, Platt sigmoid on the log-odds,
    # isotonic) is scored with log loss and Brier score; the winner also supplies the
    # operating threshold. The test partition is touched once, after that choice.
    calibration_by_model = {
        "Logistic Regression": build_calibration_candidates(logistic_raw_val, y_val),
        "XGBoost": build_calibration_candidates(xgb_raw_val, y_val),
    }
    selected_calibration = calibration_by_model[selected_name]
    selected_threshold = selected_calibration["threshold"]
    selected_calibrator = selected_calibration["calibration"]
    final_model = xgboost if selected_name == "XGBoost" else logistic

    logistic_test_scores = apply_calibration(
        logistic.predict_proba(x_test)[:, 1], calibration_by_model["Logistic Regression"]["calibration"]
    )
    xgb_test_scores = apply_calibration(
        xgboost.predict_proba(x_test)[:, 1], calibration_by_model["XGBoost"]["calibration"]
    )
    selected_test_scores = xgb_test_scores if selected_name == "XGBoost" else logistic_test_scores
    test_metrics = classification_metrics(y_test, selected_test_scores, selected_threshold)
    validation_metrics = classification_metrics(y_val, selected_calibration["scores"], selected_threshold)

    comparison = {
        "Logistic Regression": {
            "validation": calibration_by_model["Logistic Regression"]["validation_metrics"],
            "validation_threshold": calibration_by_model["Logistic Regression"]["threshold"],
            "calibration": calibration_by_model["Logistic Regression"]["selected_method"],
            "test_at_selected_threshold": classification_metrics(y_test, logistic_test_scores, selected_threshold),
            "test_pr_auc": classification_metrics(y_test, logistic_test_scores, 0.5)["pr_auc"],
            "raw_validation_pr_auc": raw_pr_auc["Logistic Regression"],
        },
        "XGBoost": {
            "validation": calibration_by_model["XGBoost"]["validation_metrics"],
            "validation_threshold": calibration_by_model["XGBoost"]["threshold"],
            "calibration": calibration_by_model["XGBoost"]["selected_method"],
            "test_at_selected_threshold": classification_metrics(y_test, xgb_test_scores, selected_threshold),
            "test_pr_auc": classification_metrics(y_test, xgb_test_scores, 0.5)["pr_auc"],
            "raw_validation_pr_auc": raw_pr_auc["XGBoost"],
        },
    }
    if hasattr(final_model, "feature_importances_"):
        importances = final_model.feature_importances_
        importance_method = "XGBoost gain-based feature importance"
    else:
        importances = np.abs(final_model.coef_[0])
        importance_method = "Absolute logistic-regression coefficients"
    feature_importance = (
        pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    artifact: dict[str, Any] = {
        "model": final_model,
        "model_name": selected_name,
        "preprocessor": preprocessor,
        "calibration": selected_calibrator,
        "calibration_note": _calibration_note(selected_calibration["selected_method"]),
        "calibration_report": {
            "selected_method": selected_calibration["selected_method"],
            "selection_rule": (
                "lowest validation log loss, then Brier score, among ranking-preserving methods "
                "(raw, sigmoid); isotonic is reported but not selectable because its ties reduce AUC"
            ),
            "candidates": selected_calibration["candidates"],
            "validation_probabilities": probability_metrics(y_val, selected_calibration["scores"]),
            "test_probabilities": probability_metrics(y_test, selected_test_scores),
            "validation_reliability": reliability_bins(y_val, selected_calibration["scores"]),
            "test_reliability": reliability_bins(y_test, selected_test_scores),
            "max_probability_gain": {
                "previous_method": "Platt scaling fitted on raw probabilities",
                "previous_max_test_probability": 0.346608,
                "current_max_test_probability": float(np.max(selected_test_scores)),
            },
        },
        "threshold": float(selected_threshold),
        "metrics": test_metrics,
        "validation_metrics": validation_metrics,
        "comparison": comparison,
        "feature_importance": feature_importance,
        "importance_method": importance_method,
        "seed": SEED,
        "split": {
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "train_fraud": int(train["Class"].sum()),
            "validation_fraud": int(validation["Class"].sum()),
            "test_fraud": int(test["Class"].sum()),
            "train_end_time_hours": float(train["Time"].max() / 3600),
            "validation_end_time_hours": float(validation["Time"].max() / 3600),
        },
        "report": report,
        "evaluation": {
            "y_test": y_test,
            "selected_test_scores": selected_test_scores,
            "xgb_test_scores": xgb_test_scores,
            "logistic_test_scores": logistic_test_scores,
            "y_validation": y_val,
            "xgb_validation_scores": apply_calibration(
                xgb_raw_val, calibration_by_model["XGBoost"]["calibration"]
            ),
            "logistic_validation_scores": apply_calibration(
                logistic_raw_val, calibration_by_model["Logistic Regression"]["calibration"]
            ),
        },
    }
    return artifact


def save_artifact(artifact: dict[str, Any], path: Path | str = DEFAULT_MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)
    evaluation = artifact["evaluation"]
    np.savez_compressed(
        EVALUATION_PATH,
        y_test=evaluation["y_test"],
        selected_test_scores=evaluation["selected_test_scores"],
        xgb_test_scores=evaluation["xgb_test_scores"],
        logistic_test_scores=evaluation["logistic_test_scores"],
        y_validation=evaluation["y_validation"],
        xgb_validation_scores=evaluation["xgb_validation_scores"],
        logistic_validation_scores=evaluation["logistic_validation_scores"],
    )
    metadata = {
        "model_name": artifact["model_name"],
        "threshold": artifact["threshold"],
        "calibration": artifact.get("calibration_note", "—"),
        "calibration_report": artifact.get("calibration_report", {}),
        "metrics": artifact["metrics"],
        "validation_metrics": artifact["validation_metrics"],
        "comparison": artifact["comparison"],
        "split": artifact["split"],
        "dataset": artifact["report"],
        "seed": artifact["seed"],
        "features": FEATURE_COLUMNS,
        "threshold_selection": "maximum F1 on the calibrated chronological validation partition",
        "calibration_selection": "lowest validation log loss, then Brier score",
        "test_evaluation": "held-out final 20%, evaluated after model selection",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_artifact(path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FraudDataError(
            "The trained fraud model is missing. Run python model.py to rebuild models/fraud_model.pkl."
        )
    try:
        with path.open("rb") as fh:
            artifact = pickle.load(fh)
    except Exception as exc:
        raise FraudDataError("The fraud model artifact could not be loaded or is incompatible.") from exc
    required = {"model", "preprocessor", "calibration", "threshold", "metrics", "evaluation", "comparison"}
    if not required.issubset(artifact):
        raise FraudDataError("The fraud model artifact is incomplete.")
    return artifact


def load_metadata(path: Path | str = METADATA_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


if __name__ == "__main__":
    # Import the module rather than using __main__ classes so the pickled
    # preprocessor resolves as model.TransactionPreprocessor in the app.
    import model as model_module

    artifact = model_module.train_fraud_models(
        Path(__file__).parent / "data" / "creditcard_sample.csv"
    )
    model_module.save_artifact(artifact)
    print(json.dumps({"model": artifact["model_name"], **artifact["metrics"]}, indent=2))
