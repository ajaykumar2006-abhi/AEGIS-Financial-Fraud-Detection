"""Data, risk, presentation and reporting utilities for AEGIS."""
from __future__ import annotations

import base64
import functools
import io
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
DEFAULT_DATA_PATH = DATA_DIR / "creditcard_sample.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "fraud_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_PATH = MODELS_DIR / "evaluation.npz"

MIDNIGHT = "#08111F"
SURFACE = "#111C2E"
SURFACE_2 = "#17243A"
EMERALD = "#10B981"
CYAN = "#22D3EE"
AMBER = "#F59E0B"
RED = "#EF4444"
TEXT = "#E6EEF8"
MUTED = "#8FA3BA"
BORDER = "#24344D"

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
TRANSACTION_COLUMNS = ["Time", *V_COLUMNS, "Amount"]
REQUIRED_SCORING = TRANSACTION_COLUMNS
REQUIRED_TRAINING = [*TRANSACTION_COLUMNS, "Class"]

FEATURE_LABELS = {
    "Time_scaled": "Transaction time",
    "Amount_scaled": "Transaction amount",
    "Hour_sin": "Hour of day (cyclical)",
    "Hour_cos": "Hour of day (cyclical)",
    "LogAmount_scaled": "Log transaction amount",
    "Amount_deviation": "Amount deviation from typical",
    **{v: f"{v} (anonymized)" for v in V_COLUMNS},
}


class FraudDataError(ValueError):
    """A user-facing fraud-data or model error."""


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    rename = {}
    for col in out.columns:
        key = re.sub(r"[^a-z0-9]", "", col.lower())
        for canonical in REQUIRED_TRAINING:
            if key == canonical.lower() and canonical not in rename.values():
                rename[col] = canonical
                break
    return out.rename(columns=rename)


def validate_transactions(raw: pd.DataFrame, require_label: bool = False) -> tuple[pd.DataFrame, dict]:
    """Validate financial transaction records.

    Batch scoring files do not need a Class column. Training/evaluation files do.
    Missing, duplicate and invalid rows are excluded and counted in the report.
    """
    if raw is None or len(raw) == 0:
        raise FraudDataError("The transaction file is empty.")
    if len(raw) > 100_000:
        raise FraudDataError("The file exceeds the 100,000-row limit for this local workspace.")

    df = normalize_columns(raw)
    required = REQUIRED_TRAINING if require_label else REQUIRED_SCORING
    missing = [col for col in required if col not in df.columns]
    if missing:
        extra = " and Class" if require_label else ""
        raise FraudDataError(
            "Missing required columns: " + ", ".join(missing) + f". Expected Time, V1–V28, Amount{extra}."
        )

    original_rows = len(df)
    df = df.dropna(subset=required)
    missing_removed = original_rows - len(df)
    before_dupes = len(df)
    df = df.drop_duplicates()
    duplicates_removed = before_dupes - len(df)

    numeric_cols = TRANSACTION_COLUMNS + (["Class"] if "Class" in df.columns else [])
    before_numeric = len(df)
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric_cols)
    numeric_removed = before_numeric - len(df)

    before_invalid = len(df)
    df = df[(df["Time"] >= 0) & (df["Amount"] >= 0) & np.isfinite(df["Amount"])]
    if "Class" in df.columns:
        df = df[df["Class"].isin([0, 1])]
        df["Class"] = df["Class"].astype(int)
    invalid_removed = before_invalid - len(df)

    if df.empty:
        raise FraudDataError("No valid transactions remain after cleaning.")
    if require_label:
        if "Class" not in df.columns or df["Class"].nunique() < 2:
            raise FraudDataError("Training data must include both legitimate (0) and fraud (1) examples.")
        if len(df) < 500:
            raise FraudDataError("At least 500 labelled transactions are needed to train a model.")

    df = df.reset_index(drop=True)
    df["Hour"] = ((df["Time"] / 3600.0) % 24).round(2)
    df["AmountBand"] = pd.cut(
        df["Amount"],
        bins=[-0.01, 10, 50, 200, 500, 1_000, np.inf],
        labels=["0–10", "10–50", "50–200", "200–500", "500–1,000", "1,000+"],
    )
    report = {
        "original_rows": int(original_rows),
        "valid_rows": int(len(df)),
        "removed_missing": int(missing_removed),
        "removed_duplicates": int(duplicates_removed),
        "removed_invalid_numeric": int(numeric_removed),
        "removed_invalid_business": int(invalid_removed),
        "removed_total": int(original_rows - len(df)),
        "fraud_count": int(df["Class"].sum()) if "Class" in df.columns else None,
        "fraud_rate": float(df["Class"].mean()) if "Class" in df.columns else None,
        "time_min_hours": float(df["Time"].min() / 3600),
        "time_max_hours": float(df["Time"].max() / 3600),
    }
    return df, report


def read_transaction_csv(uploaded, require_label: bool = False) -> tuple[pd.DataFrame, dict]:
    if uploaded is None:
        raise FraudDataError("No transaction file was supplied.")
    if hasattr(uploaded, "size") and uploaded.size > 25 * 1024 * 1024:
        raise FraudDataError("The upload is larger than 25 MB. Use a smaller transaction extract.")
    try:
        raw = pd.read_csv(uploaded, encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            if hasattr(uploaded, "seek"):
                uploaded.seek(0)
            raw = pd.read_csv(uploaded, encoding="latin-1")
        except Exception as exc:
            raise FraudDataError("The file could not be decoded as CSV.") from exc
    except pd.errors.EmptyDataError as exc:
        raise FraudDataError("The uploaded CSV is empty.") from exc
    except Exception as exc:
        raise FraudDataError("The uploaded file could not be read as a CSV transaction table.") from exc
    return validate_transactions(raw, require_label=require_label)


@st.cache_data(show_spinner=False)
def load_default_transactions() -> tuple[pd.DataFrame, dict]:
    if not DEFAULT_DATA_PATH.exists():
        raise FraudDataError(
            "The bundled transaction sample is missing. Restore data/creditcard_sample.csv or upload a CSV."
        )
    raw = pd.read_csv(DEFAULT_DATA_PATH)
    return validate_transactions(raw, require_label=True)


@st.cache_data(show_spinner=False)
def load_default_labeled() -> pd.DataFrame:
    df, _ = load_default_transactions()
    return df


def risk_band(probability: float, threshold: float) -> str:
    """Convert a model probability into an operational review band."""
    if probability >= threshold:
        return "High predicted risk"
    if probability >= max(0.05, threshold * 0.50):
        return "Review recommended"
    return "Low predicted risk"


def risk_color(band: str) -> str:
    return {
        "High predicted risk": RED,
        "Review recommended": AMBER,
        "Low predicted risk": EMERALD,
    }.get(band, MUTED)


CALIBRATION_METHODS = ("raw", "sigmoid", "isotonic")
# Methods eligible to be selected. Isotonic regression is still fitted and reported,
# but it is not selectable: its step function ties many transactions into one score and
# so reduces ROC-AUC and PR-AUC, and with 57 validation positives it overfits anyway.
SELECTABLE_CALIBRATION_METHODS = ("raw", "sigmoid")


def logit(values) -> np.ndarray:
    """Log-odds of probabilities, clipped away from 0 and 1."""
    clipped = np.clip(np.asarray(values, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def apply_calibration(scores, calibration: dict[str, Any] | None) -> np.ndarray:
    """Map raw model scores to calibrated probabilities.

    ``sigmoid`` fits a linear model on the log-odds (Platt scaling), which behaves well
    for tree and linear outputs that saturate near 0 and 1. ``isotonic`` stores its fitted
    step function as plain arrays so the artifact does not depend on a scikit-learn version.
    """
    values = np.asarray(scores, dtype=float)
    if not calibration:
        return np.clip(values, 0.0, 1.0)
    method = calibration.get("method", "raw")
    if method == "sigmoid":
        z = calibration["coef"] * logit(values) + calibration["intercept"]
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    if method == "isotonic":
        return np.clip(np.interp(values, calibration["thresholds"], calibration["values"]), 0.0, 1.0)
    return np.clip(values, 0.0, 1.0)


def probability_metrics(y_true, probabilities) -> dict[str, float]:
    """Brier score, log loss and expected calibration error for probability outputs."""
    from sklearn.metrics import log_loss

    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    bins = reliability_bins(y, p)
    weighted_gap = sum(
        row["count"] * abs(row["observed_rate"] - row["mean_predicted"])
        for row in bins
        if row["count"] and row["mean_predicted"] is not None
    )
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": float(weighted_gap / len(y)) if len(y) else 0.0,
        "mean_probability": float(np.mean(p)),
        "max_probability": float(np.max(p)),
    }


def reliability_bins(y_true, probabilities, bins: int = 10) -> list[dict[str, float | int]]:
    """Equal-width reliability table: mean predicted risk against observed fraud rate."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, float | int]] = []
    for index in range(bins):
        low, high = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        count = int(mask.sum())
        rows.append(
            {
                "bin_lower": round(low, 2),
                "bin_upper": round(high, 2),
                "count": count,
                "mean_predicted": float(p[mask].mean()) if count else None,
                "observed_rate": float(y[mask].mean()) if count else None,
            }
        )
    return rows


def score_probabilities(artifact: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    """Return calibrated fraud probabilities for validated transactions."""
    if df.empty:
        return np.array([])
    X = artifact["preprocessor"].transform(df)
    raw = artifact["model"].predict_proba(X)[:, 1]
    return np.clip(apply_calibration(raw, artifact.get("calibration")), 0.0, 1.0)


def apply_risk_bands(scored: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Apply the current operating threshold without rescoring the model."""
    out = scored.copy()
    out["RiskBand"] = [risk_band(p, threshold) for p in out["RiskProbability"]]
    out["ReviewAction"] = np.select(
        [
            out["RiskBand"].eq("High predicted risk"),
            out["RiskBand"].eq("Review recommended"),
        ],
        [
            "Hold for manual review; do not block automatically",
            "Secondary review or step-up authentication",
        ],
        default="No immediate review required",
    )
    return out


def score_transactions(artifact: dict[str, Any], df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Score a validated transaction table and add review-oriented fields."""
    if df.empty:
        raise FraudDataError("There are no transactions to score.")
    use_threshold = float(artifact["threshold"] if threshold is None else threshold)
    probabilities = score_probabilities(artifact, df)
    scored = df.copy()
    scored["RiskProbability"] = probabilities
    return apply_risk_bands(scored, use_threshold)


def signed_feature_contributions(
    artifact: dict[str, Any],
    transaction: pd.DataFrame,
    top_n: int = 8,
) -> tuple[pd.DataFrame, str]:
    """Return the strongest per-transaction drivers.

    SHAP is used when the package and model are compatible. If it is unavailable,
    the app falls back to an explicit occlusion explanation, never a simulated one.
    """
    preprocessor = artifact["preprocessor"]
    model = artifact["model"]
    X = preprocessor.transform(transaction)
    feature_names = preprocessor.feature_columns
    try:
        import shap  # type: ignore

        if hasattr(model, "get_booster"):
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(X)
            if isinstance(values, list):
                values = values[-1]
            values = np.asarray(values).reshape(len(feature_names))
            method = "SHAP TreeExplainer"
        else:
            reference = np.asarray(preprocessor.reference_row).reshape(1, -1)
            explainer = shap.LinearExplainer(model, reference)
            values = np.asarray(explainer.shap_values(X)).reshape(len(feature_names))
            method = "SHAP LinearExplainer"
        frame = pd.DataFrame({"Feature": feature_names, "Contribution": values.astype(float)})
    except Exception:
        reference = np.asarray(preprocessor.reference_row, dtype=float).reshape(1, -1)
        original = float(model.predict_proba(X)[0, 1])
        values = []
        for idx in range(X.shape[1]):
            perturbed = X.copy()
            perturbed[0, idx] = reference[0, idx]
            changed = float(model.predict_proba(perturbed)[0, 1])
            values.append(original - changed)
        frame = pd.DataFrame({"Feature": feature_names, "Contribution": values})
        method = "Occlusion fallback (SHAP unavailable)"

    frame["Driver"] = frame["Feature"].map(lambda f: FEATURE_LABELS.get(f, f))
    frame["Magnitude"] = frame["Contribution"].abs()
    frame = frame.sort_values("Magnitude", ascending=False).head(top_n).sort_values("Contribution")
    return frame[["Driver", "Feature", "Contribution", "Magnitude"]], method


def classification_metrics(y_true, probabilities, threshold: float = 0.5) -> dict[str, float | int]:
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else 0.0,
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
        "flagged": int(tp + fp),
        "support": int(len(y_true)),
    }


def threshold_curve(y_true, probabilities) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support

    rows = []
    for threshold in np.round(np.arange(0.05, 0.96, 0.025), 3):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, (probabilities >= threshold).astype(int), average="binary", zero_division=0
        )
        rows.append({"threshold": threshold, "precision": p, "recall": r, "f1": f})
    return pd.DataFrame(rows)


def pr_curve(y_true, probabilities) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_curve

    p, r, _ = precision_recall_curve(y_true, probabilities)
    return pd.DataFrame({"precision": p, "recall": r})


def roc_curve_frame(y_true, probabilities) -> pd.DataFrame:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr})


def suspicious_patterns(scored: pd.DataFrame, threshold: float) -> dict[str, Any]:
    """Summarize operational signals from actual model scores."""
    if scored.empty:
        return {}
    high = scored[scored["RiskProbability"] >= threshold]
    outside_hours = ((scored["Hour"] < 6) | (scored["Hour"] >= 22)).mean() * 100
    high_outside = ((high["Hour"] < 6) | (high["Hour"] >= 22)).mean() * 100 if len(high) else 0.0
    amount_bands = (
        scored.assign(HighRisk=scored["RiskProbability"] >= threshold)
        .groupby("AmountBand", observed=True)
        .agg(Transactions=("Amount", "size"), HighRisk=("HighRisk", "sum"), AverageAmount=("Amount", "mean"))
        .reset_index()
    )
    amount_bands["HighRiskRate"] = amount_bands["HighRisk"] / amount_bands["Transactions"].clip(lower=1) * 100
    hourly = (
        scored.assign(HighRisk=scored["RiskProbability"] >= threshold)
        .groupby("Hour", observed=True)
        .agg(Transactions=("Amount", "size"), HighRisk=("HighRisk", "sum"), Exposure=("Amount", "sum"))
        .reset_index()
    )
    feature_cols = V_COLUMNS
    means_high = high[feature_cols].mean() if len(high) else pd.Series(dtype=float)
    means_low = scored.loc[scored["RiskProbability"] < threshold, feature_cols].mean()
    pooled = scored[feature_cols].std(ddof=0).replace(0, np.nan)
    shift = ((means_high - means_low) / pooled).replace([np.inf, -np.inf], np.nan).dropna()
    top_shift = shift.abs().sort_values(ascending=False).head(3).index.tolist()
    return {
        "high_count": int(len(high)),
        "high_rate": float(len(high) / len(scored) * 100),
        "high_exposure": float(high["Amount"].sum()),
        "average_high_amount": float(high["Amount"].mean()) if len(high) else 0.0,
        "outside_hours_share": float(outside_hours),
        "high_outside_hours_share": float(high_outside),
        "amount_bands": amount_bands,
        "hourly": hourly,
        "feature_shift": shift,
        "shifted_features": top_shift,
    }


def chart_style(fig: go.Figure, height: int = 340, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=26, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="'IBM Plex Sans', sans-serif", color=TEXT, size=11.5),
        colorway=[EMERALD, CYAN, AMBER, RED, "#818CF8", "#2DD4BF"],
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=10)),
        hoverlabel=dict(bgcolor=SURFACE_2, font_color=TEXT, bordercolor=CYAN),
        transition=dict(duration=260),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=BORDER,
        tickfont=dict(size=10, color=MUTED),
        title_font=dict(size=10, color=MUTED),
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,.10)",
        zeroline=False,
        linecolor=BORDER,
        tickfont=dict(size=10, color=MUTED),
        title_font=dict(size=10, color=MUTED),
    )
    return fig


def kpi_card(label: str, value: str, note: str = "", color: str = EMERALD) -> str:
    note_html = f'<div class="aegis-kpi-note">{escape(note)}</div>' if note else ""
    return (
        f'<div class="aegis-kpi" style="--signal:{color}">'
        f'<div class="aegis-kpi-label">{escape(label)}</div>'
        f'<div class="aegis-kpi-value">{escape(value)}</div>'
        f"{note_html}</div>"
    )


def page_intro(code: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="aegis-page-intro"><div class="aegis-code">{escape(code)}</div>'
        f"<h1>{escape(title)}</h1><p>{escape(description)}</p></div>",
        unsafe_allow_html=True,
    )


def section_title(title: str, description: str = "") -> None:
    desc = f"<span>{escape(description)}</span>" if description else ""
    st.markdown(
        f'<div class="aegis-section"><h3>{escape(title)}</h3>{desc}</div>',
        unsafe_allow_html=True,
    )


@functools.lru_cache(maxsize=4)
def _font_data_uri(filename: str) -> str:
    path = ASSETS_DIR / "fonts" / filename
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:font/woff2;base64,{encoded}"


def load_css() -> str:
    grotesk = _font_data_uri("SpaceGrotesk.woff2")
    plex = _font_data_uri("IBMPlexSans.woff2")
    return f"""
<style>
@font-face {{
  font-family: 'Space Grotesk';
  src: url('{grotesk}') format('woff2');
  font-weight: 300 700;
  font-style: normal;
  font-display: swap;
}}
@font-face {{
  font-family: 'IBM Plex Sans';
  src: url('{plex}') format('woff2');
  font-weight: 100 700;
  font-style: normal;
  font-display: swap;
}}
html, body, [class*="css"], .stApp {{ font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }}
.stApp {{
  background:
    radial-gradient(1000px 480px at 80% -10%, rgba(16,185,129,.07), transparent 55%),
    radial-gradient(800px 400px at 0% 30%, rgba(34,211,238,.045), transparent 60%),
    {MIDNIGHT};
  color: {TEXT};
}}
h1, h2, h3, h4, h5, h6 {{ font-family:'Space Grotesk','Segoe UI',sans-serif !important; color:{TEXT}; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ display:none; }}
header[data-testid="stHeader"] {{ background:rgba(8,17,31,.96); border-bottom:1px solid rgba(36,52,77,.7); }}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display:none !important; }}
.block-container {{ max-width: 1480px; padding: 3.05rem 2.4rem 4rem; }}
p, .stMarkdown p, label, span {{ color:{TEXT}; }}
[data-testid="stCaptionContainer"] p {{ color:{MUTED} !important; }}
hr {{ border-color:{BORDER}; }}
.aegis-commandbar {{
  display:flex; align-items:center; justify-content:space-between; gap:1rem;
  border-bottom:1px solid {BORDER}; padding:.2rem 0 1rem; margin-bottom:.8rem;
}}
.aegis-logo {{ display:flex; align-items:center; gap:12px; }}
.aegis-mark {{
  width:38px; height:38px; border:1px solid rgba(16,185,129,.55); border-radius:2px;
  display:flex; align-items:center; justify-content:center; position:relative;
  background:linear-gradient(145deg, rgba(16,185,129,.18), rgba(34,211,238,.05));
}}
.aegis-mark:before {{ content:''; width:12px; height:12px; border:2px solid {EMERALD}; transform:rotate(45deg); }}
.aegis-name {{ font-family:'Space Grotesk'; font-size:22px; font-weight:700; letter-spacing:.22em; color:{TEXT} !important; }}
.aegis-sub {{ color:{MUTED}; font-size:9px; letter-spacing:.16em; text-transform:uppercase; margin-top:1px; }}
.aegis-status {{ display:flex; align-items:center; gap:7px; color:{MUTED}; font-size:10px; letter-spacing:.1em; text-transform:uppercase; }}
.aegis-dot {{ width:7px; height:7px; border-radius:50%; background:{EMERALD}; box-shadow:0 0 0 3px rgba(16,185,129,.12); animation:pulse 2.4s infinite; }}
@keyframes pulse {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:.45; }} }}
div[role="radiogroup"] {{ gap:.25rem; flex-wrap:wrap; }}
div[role="radiogroup"] label {{
  background:{SURFACE}; border:1px solid {BORDER}; border-radius:2px; padding:.42rem .72rem;
  margin:0 .18rem .15rem 0; font-family:'Space Grotesk'; font-size:11px; letter-spacing:.03em;
  transition:border-color .15s ease, background .15s ease;
}}
div[role="radiogroup"] label:hover {{ border-color:{CYAN}; background:{SURFACE_2}; }}
div[role="radiogroup"] label:has(input:checked) {{
  border-color:{EMERALD}; background:rgba(16,185,129,.11); box-shadow:inset 0 -2px 0 {EMERALD};
}}
div[role="radiogroup"] label > div:first-child {{ display:none; }}
div[role="radiogroup"] label p {{ font-size:11px; color:{TEXT} !important; font-family:'Space Grotesk'; }}
.aegis-hero {{
  border:1px solid {BORDER}; border-radius:3px; padding:1.65rem 1.8rem; margin:.8rem 0 1.3rem;
  background:
    linear-gradient(rgba(34,211,238,.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(34,211,238,.035) 1px, transparent 1px),
    linear-gradient(135deg, rgba(17,28,46,.98), rgba(9,22,38,.95));
  background-size: 28px 28px, 28px 28px, auto;
  position:relative; overflow:hidden;
}}
.aegis-hero:before {{
  content:''; position:absolute; width:280px; height:280px; right:-80px; top:-100px; border-radius:50%;
  border:1px solid rgba(34,211,238,.18); box-shadow:0 0 0 38px rgba(34,211,238,.025), 0 0 0 78px rgba(16,185,129,.02);
}}
.aegis-hero .code {{ color:{CYAN}; font-size:9px; letter-spacing:.18em; text-transform:uppercase; font-weight:600; }}
.aegis-hero h1 {{ font-size:2rem; line-height:1.18; letter-spacing:-.02em; margin:.55rem 0 .5rem; max-width:830px; }}
.aegis-hero p {{ color:#A9BCD1; font-size:.9rem; max-width:780px; margin:0; line-height:1.65; }}
.aegis-hero-meta {{ margin-top:1rem; display:flex; gap:1.4rem; flex-wrap:wrap; color:{MUTED}; font-size:10px; text-transform:uppercase; letter-spacing:.07em; }}
.aegis-hero-meta strong {{ color:{TEXT}; font-family:'Space Grotesk'; }}
.aegis-kpi {{
  background:linear-gradient(145deg, {SURFACE}, #0E1928); border:1px solid {BORDER};
  border-left:2px solid var(--signal); border-radius:2px; padding:.92rem 1rem .9rem; min-height:104px; overflow:hidden;
  position:relative; animation:aegisIn .3s ease both;
}}
.aegis-kpi:after {{ content:''; position:absolute; top:0; right:0; width:26px; height:1px; background:var(--signal); opacity:.55; }}
.aegis-kpi-label {{ color:{MUTED}; font-size:9px; letter-spacing:.11em; text-transform:uppercase; font-weight:600; }}
.aegis-kpi-value {{ font-family:'Space Grotesk'; color:var(--signal); font-size:clamp(1.2rem,1.5vw,1.62rem); line-height:1.2; margin-top:.35rem; font-weight:700; letter-spacing:-.02em; overflow-wrap:break-word; }}
.aegis-kpi-note {{ color:{MUTED}; font-size:.68rem; margin-top:.4rem; }}
@keyframes aegisIn {{ from {{ opacity:0; transform:translateY(5px); }} to {{ opacity:1; transform:none; }} }}
.aegis-page-intro {{ border-left:2px solid {EMERALD}; padding:.1rem 0 .2rem 1rem; margin:1rem 0 1.15rem; }}
.aegis-page-intro h1 {{ margin:.16rem 0 .35rem; font-size:1.85rem; letter-spacing:-.02em; }}
.aegis-page-intro p {{ margin:0; color:{MUTED}; max-width:920px; font-size:.85rem; line-height:1.55; }}
.aegis-code {{ color:{EMERALD}; font-size:9px; letter-spacing:.18em; text-transform:uppercase; font-weight:600; }}
.aegis-section {{ margin:1.3rem 0 .55rem; display:flex; align-items:baseline; gap:.8rem; }}
.aegis-section h3 {{ margin:0; font-size:.92rem; letter-spacing:.02em; text-transform:uppercase; color:{TEXT}; }}
.aegis-section span {{ color:{MUTED}; font-size:.76rem; }}
.aegis-disclaimer {{
  background:rgba(245,158,11,.07); border:1px solid rgba(245,158,11,.32); border-left:3px solid {AMBER};
  padding:.7rem .9rem; color:#F5D7A3; font-size:.76rem; line-height:1.55; border-radius:2px;
}}
.aegis-info {{
  background:rgba(34,211,238,.06); border:1px solid rgba(34,211,238,.24); border-left:3px solid {CYAN};
  padding:.7rem .9rem; color:#BDEFF8; font-size:.78rem; border-radius:2px;
}}
.aegis-risk-strip {{ display:flex; gap:.4rem; align-items:center; flex-wrap:wrap; }}
.aegis-badge {{ display:inline-block; padding:2px 7px; border:1px solid currentColor; border-radius:2px; font-size:9px; letter-spacing:.06em; text-transform:uppercase; font-weight:600; }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  border-radius:2px; border:1px solid {EMERALD}; background:rgba(16,185,129,.13); color:#D1FAE5;
  font-family:'Space Grotesk'; font-weight:600; font-size:.76rem; letter-spacing:.03em; padding:.42rem .8rem;
  transition:background .15s ease, border-color .15s ease, color .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
  background:{EMERALD}; color:#04130D; border-color:{EMERALD};
}}
.stDownloadButton > button {{ border-color:{CYAN}; color:#CFFAFE; background:rgba(34,211,238,.09); }}
.stDownloadButton > button:hover {{ background:{CYAN}; color:#06232B; border-color:{CYAN}; }}
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stDateInput input, .stNumberInput input, .stTextInput input {{
  background:{SURFACE} !important; border-color:{BORDER} !important; color:{TEXT} !important; border-radius:2px !important;
}}
[data-baseweb="popover"] * {{ background-color:{SURFACE}; color:{TEXT}; }}
[data-testid="stFileUploader"] {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:2px; padding:.4rem; }}
[data-testid="stFileUploaderDropzone"] {{ background:rgba(8,17,31,.5) !important; border:1px dashed {BORDER} !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background:rgba(16,185,129,.12) !important; color:#D1FAE5 !important; border:1px solid {EMERALD} !important; }}
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span {{ color:{MUTED} !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.3rem; border-bottom:1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ background:transparent; color:{MUTED}; font-family:'Space Grotesk'; font-size:11px; padding:.45rem .7rem; }}
.stTabs [aria-selected="true"] {{ color:{EMERALD}; border-bottom:2px solid {EMERALD}; }}
[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:2px; }}
[data-testid="stAlert"] {{ border-radius:2px; }}
[data-testid="stExpander"] {{ border:1px solid {BORDER}; border-radius:2px; background:{SURFACE}; }}
[data-testid="stExpander"] summary p {{ color:{TEXT} !important; }}
[data-testid="stMetricValue"] {{ color:{TEXT}; font-family:'Space Grotesk'; }}
[data-testid="stSlider"] [role="slider"] {{ background:{EMERALD}; }}
.stProgress > div > div > div {{ background:{EMERALD}; }}
.js-plotly-plot .plotly .modebar {{ opacity:.15; }}
.js-plotly-plot .plotly .modebar:hover {{ opacity:1; }}
.aegis-evidence {{ border:1px solid {BORDER}; background:{SURFACE}; padding:1rem; border-radius:2px; }}
.aegis-divider {{ height:1px; background:linear-gradient(90deg, {BORDER}, transparent); margin:1rem 0; }}
@media (max-width:900px) {{ .block-container {{ padding:3rem .9rem 3rem; }} .aegis-hero h1 {{ font-size:1.5rem; }} }}
</style>
"""


def _pdf_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "AegisTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=25,
            textColor=colors.HexColor("#E6EEF8"),
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "code": ParagraphStyle(
            "AegisCode",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#22D3EE"),
            spaceAfter=6,
        ),
        "sub": ParagraphStyle(
            "AegisSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=12,
            textColor=colors.HexColor("#A9BCD1"),
        ),
        "h2": ParagraphStyle(
            "AegisH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#08111F"),
            spaceBefore=12,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "AegisBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=12,
            textColor=colors.HexColor("#17243A"),
        ),
        "small": ParagraphStyle(
            "AegisSmall",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7,
            leading=9.5,
            textColor=colors.HexColor("#56687D"),
        ),
    }


def build_pdf_report(
    metrics: dict,
    patterns: dict,
    top_transactions: pd.DataFrame,
    threshold: float,
    model_name: str,
    row_count: int,
) -> bytes:
    """Generate a real PDF risk report from evaluated scores and current threshold."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=15 * mm,
        bottomMargin=14 * mm,
        title="AEGIS Financial Risk Analysis",
        author="AEGIS Risk Analytics",
    )
    styles = _pdf_styles()
    story = [
        Table(
            [
                [
                    Paragraph("AEGIS / FINANCIAL RISK INTELLIGENCE", styles["code"]),
                    Paragraph("CONFIDENTIAL ANALYTICS", ParagraphStyle("R", parent=styles["code"], alignment=2, textColor=colors.HexColor("#10B981"))),
                ],
                [
                    Paragraph("Transaction Risk Analysis Report", styles["title"]),
                    Paragraph("", styles["title"]),
                ],
                [
                    Paragraph(
                        f"Model: {escape(model_name)} &nbsp;|&nbsp; Decision threshold: {threshold:.2%} "
                        f"&nbsp;|&nbsp; Scored records: {row_count:,}",
                        styles["sub"],
                    ),
                    Paragraph("", styles["sub"]),
                ],
            ],
            colWidths=[130 * mm, 45 * mm],
        )
    ]
    header = story[0]
    header.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#08111F")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.extend(
        [
            Spacer(1, 10),
            Paragraph("Evaluation summary", styles["h2"]),
            Paragraph(
                "Metrics below are calculated on a chronological holdout set that was not used for training "
                "or threshold selection. The predicted risk is not confirmation of fraud.",
                styles["body"],
            ),
            Spacer(1, 4),
        ]
    )
    metric_rows = [
        ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        [
            f"{metrics.get('precision', 0):.3f}",
            f"{metrics.get('recall', 0):.3f}",
            f"{metrics.get('f1', 0):.3f}",
            f"{metrics.get('roc_auc', 0):.3f}",
            f"{metrics.get('pr_auc', 0):.3f}",
        ],
    ]
    mtable = Table(metric_rows, colWidths=[35 * mm] * 5)
    mtable.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#10B981")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#ECFDF5")),
                ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#065F46")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#A7F3D0")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend(
        [
            mtable,
            Spacer(1, 5),
            Paragraph(
                f"Confusion matrix at the operating threshold: {metrics.get('true_positive', 0)} true positives, "
                f"{metrics.get('false_positive', 0)} false positives, {metrics.get('false_negative', 0)} false negatives, "
                f"{metrics.get('true_negative', 0)} true negatives.",
                styles["sub"],
            ),
            Paragraph("Operational signal", styles["h2"]),
            Paragraph(
                f"{patterns.get('high_count', 0):,} records ({patterns.get('high_rate', 0):.2f}%) are above the high-risk "
                f"threshold. Their aggregate transaction amount is {patterns.get('high_exposure', 0):,.2f} dataset units. "
                f"{patterns.get('high_outside_hours_share', 0):.1f}% of high-risk records occur between 22:00 and 06:00.",
                styles["body"],
            ),
            Paragraph("Highest predicted-risk transactions", styles["h2"]),
        ]
    )
    rows = [["Time (h)", "Amount", "Probability", "Review band", "Reported label"]]
    for _, row in top_transactions.head(12).iterrows():
        rows.append(
            [
                f"{row.get('Hour', 0):.1f}",
                f"{row.get('Amount', 0):,.2f}",
                f"{row.get('RiskProbability', 0):.3%}",
                str(row.get("RiskBand", "")),
                str(int(row["Class"])) if "Class" in row and pd.notna(row["Class"]) else "not supplied",
            ]
        )
    table = Table(rows, colWidths=[24 * mm, 27 * mm, 28 * mm, 48 * mm, 34 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111C2E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.3),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D5DEE8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#17243A")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend(
        [
            table,
            Spacer(1, 11),
            Paragraph("Important interpretation", styles["h2"]),
            Paragraph(
                "This report ranks statistical risk. A high model probability means the record resembles patterns "
                "learned from historical fraud labels; it does not establish that fraud occurred. Every flagged "
                "transaction requires human investigation and appropriate customer safeguards. Dataset labels are "
                "historical and may contain reporting bias. The bundled sample retains all fraud cases and a "
                "deterministic subset of legitimate transactions, so operating prevalence differs from the source "
                "population.",
                styles["small"],
            ),
            Paragraph(
                "Source: ULB Machine Learning Group / Worldline credit-card fraud dataset (September 2013), "
                "distributed via OpenML dataset 1597. V1–V28 are anonymized PCA components; no merchant or "
                "cardholder identifiers are present.",
                styles["small"],
            ),
        ]
    )
    doc.build(story)
    return buffer.getvalue()


def csv_report(scored: pd.DataFrame) -> bytes:
    cols = ["Time", "Amount", "RiskProbability", "RiskBand", "ReviewAction", "Hour"] + V_COLUMNS
    if "Class" in scored.columns:
        cols.insert(2, "Class")
    out = scored[cols].copy()
    out["RiskProbability"] = out["RiskProbability"].round(6)
    return out.to_csv(index=False).encode("utf-8-sig")
