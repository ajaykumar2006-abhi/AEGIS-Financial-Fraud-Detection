"""AEGIS — Financial Fraud Detection & Risk Analytics."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import load_artifact
from utils import (
    AMBER,
    BORDER,
    CYAN,
    EMERALD,
    FEATURE_LABELS,
    MUTED,
    RED,
    SURFACE_2,
    TEXT,
    V_COLUMNS,
    FraudDataError,
    apply_risk_bands,
    build_pdf_report,
    chart_style,
    classification_metrics,
    csv_report,
    kpi_card,
    load_css,
    load_default_transactions,
    page_intro,
    pr_curve,
    read_transaction_csv,
    risk_band,
    risk_color,
    roc_curve_frame,
    score_probabilities,
    score_transactions,
    section_title,
    signed_feature_contributions,
    suspicious_patterns,
    threshold_curve,
)

st.set_page_config(
    page_title="AEGIS | Financial Risk Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PAGES = [
    "Risk Command Center",
    "Transaction Inspector",
    "Batch Investigation",
    "Model Intelligence",
    "Risk Reports",
]

st.markdown(load_css(), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_artifact():
    return load_artifact()


@st.cache_data(show_spinner=False)
def get_demo_data():
    return load_default_transactions()


@st.cache_data(show_spinner=False)
def score_held_out():
    artifact = get_artifact()
    data, _ = get_demo_data()
    ordered = data.sort_values("Time").reset_index(drop=True)
    test = ordered.iloc[int(len(ordered) * 0.80) :].copy()
    return score_transactions(artifact, test, threshold=artifact["threshold"])


try:
    artifact = get_artifact()
except FraudDataError as exc:
    st.markdown(
        '<div class="aegis-commandbar"><div class="aegis-logo"><div class="aegis-mark"></div>'
        '<div><div class="aegis-name">AEGIS</div><div class="aegis-sub">Financial risk intelligence</div></div></div></div>',
        unsafe_allow_html=True,
    )
    st.error(str(exc))
    st.info("From the AEGIS project folder, run `python model.py` to rebuild the model and evaluation artifacts.")
    st.stop()

try:
    demo_data, source_report = get_demo_data()
except FraudDataError as exc:
    st.error(str(exc))
    st.stop()

if "aegis_threshold" not in st.session_state:
    # Keep the starting operating point at or just below the fitted threshold so
    # the initial queue is not accidentally emptied by widget rounding.
    initial_threshold = round(float(np.clip(artifact["threshold"], 0.05, 0.95)), 6)
    st.session_state["aegis_threshold"] = initial_threshold

st.markdown(
    '<div class="aegis-commandbar">'
    '<div class="aegis-logo"><div class="aegis-mark"></div>'
    '<div><div class="aegis-name">AEGIS</div><div class="aegis-sub">Financial risk intelligence / local command center</div></div></div>'
    f'<div class="aegis-status"><span class="aegis-dot"></span> Detection engine online · {artifact["model_name"]}</div>'
    "</div>",
    unsafe_allow_html=True,
)

page = st.radio("Command modules", PAGES, horizontal=True, label_visibility="collapsed", key="aegis_nav")

control_left, control_mid, control_right = st.columns([1.05, 1.05, 2.3])
with control_left:
    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        step=0.000001,
        format="%.6f",
        key="aegis_threshold",
        help="Records at or above this calibrated probability are placed in the high-risk review queue.",
    )
with control_mid:
    st.markdown(
        f'<div style="padding-top:1.55rem;color:{MUTED};font-size:.72rem;letter-spacing:.04em">'
        f"Operating point · <span style='color:{EMERALD};font-weight:600'>{threshold:.1%}</span></div>",
        unsafe_allow_html=True,
    )
with control_right:
    st.markdown(
        '<div class="aegis-disclaimer" style="margin-top:.65rem;padding:.48rem .7rem">Predicted risk is not '
        "confirmed fraud. Every flagged record requires human investigation.</div>",
        unsafe_allow_html=True,
    )


def metric_cards(metrics: dict, patterns: dict, comparison_name: str = "held-out evaluation") -> None:
    cols = st.columns(5)
    cards = [
        ("Records assessed", f"{metrics['support']:,}", comparison_name, CYAN),
        ("High-risk queue", f"{patterns.get('high_count', 0):,}", f"{patterns.get('high_rate', 0):.2f}% of records", RED),
        ("Flagged amount", f"{patterns.get('high_exposure', 0):,.0f}", "Dataset amount units", AMBER),
        ("Precision", f"{metrics['precision']:.3f}", f"Recall {metrics['recall']:.3f}", EMERALD),
        ("PR-AUC", f"{metrics['pr_auc']:.3f}", f"ROC-AUC {metrics['roc_auc']:.3f}", CYAN),
    ]
    for col, (label, value, note, color) in zip(cols, cards, strict=False):
        with col:
            st.markdown(kpi_card(label, value, note, color), unsafe_allow_html=True)


def render_command_center() -> None:
    st.markdown(
        '<div class="aegis-hero">'
        '<div class="code">Risk operations / portfolio overview</div>'
        "<h1>See the transactions that need human attention — before they disappear into the queue.</h1>"
        "<p>Calibrated model risk, operational exposure and review signals from a chronological holdout of the "
        "bundled transaction sample. No predicted case is presented as confirmed fraud.</p>"
        f'<div class="aegis-hero-meta"><span>Evaluation slice <strong>{len(demo_data):,} → held-out test</strong></span>'
        f'<span>Selected model <strong>{artifact["model_name"]}</strong></span>'
        f'<span>Test rows <strong>{artifact["split"]["test_rows"]:,}</strong></span>'
        f'<span>Calibration <strong>Platt / validation</strong></span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    scored = apply_risk_bands(score_held_out(), threshold)
    evaluation = artifact["evaluation"]
    metrics = classification_metrics(evaluation["y_test"], evaluation["selected_test_scores"], threshold)
    patterns = suspicious_patterns(scored, threshold)
    metric_cards(metrics, patterns, f"held-out test · {len(scored):,} rows")

    st.markdown(
        f'<div class="aegis-info"><strong>Threshold {threshold:.1%}.</strong> '
        f"{metrics['flagged']:,} records enter the high-risk queue. Precision {metrics['precision']:.1%}, "
        f"recall {metrics['recall']:.1%}, F1 {metrics['f1']:.1%}. Metrics are from the untouched chronological "
        "test partition, not from scored training records.</div>",
        unsafe_allow_html=True,
    )

    section_title("Risk distribution", "Calibrated probabilities on the held-out slice; the long right tail is the review workload.")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(
            go.Histogram(
                x=scored["RiskProbability"],
                nbinsx=50,
                marker=dict(color=EMERALD, line=dict(width=0)),
                opacity=0.82,
                hovertemplate="Probability bin %{x:.3f}<br>%{y} transactions<extra></extra>",
            )
        )
        fig.add_vline(
            x=threshold,
            line=dict(color=RED, width=1.4, dash="dot"),
            annotation_text="threshold",
            annotation_font=dict(color=RED, size=9),
        )
        fig = chart_style(fig, 320)
        fig.update_layout(xaxis_title="Calibrated fraud probability", yaxis_title="Transactions", bargap=0.04)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        hourly = patterns["hourly"].copy()
        hourly["HighRiskRate"] = hourly["HighRisk"] / hourly["Transactions"].clip(lower=1) * 100
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=hourly["Hour"],
                y=hourly["HighRisk"],
                name="High-risk records",
                marker_color=RED,
                opacity=0.82,
                hovertemplate="%{x}:00<br>%{y} high-risk<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=hourly["Hour"],
                y=hourly["HighRiskRate"],
                name="High-risk rate %",
                mode="lines+markers",
                yaxis="y2",
                line=dict(color=CYAN, width=2),
                marker=dict(size=4),
                hovertemplate="%{x}:00<br>%{y:.2f}%<extra></extra>",
            )
        )
        fig = chart_style(fig, 320, legend=True)
        fig.update_layout(
            xaxis_title="Hour of day",
            yaxis_title="High-risk records",
            yaxis2=dict(overlaying="y", side="right", showgrid=False, tickfont=dict(color=CYAN, size=9)),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    left, right = st.columns([1.55, 1])
    with left:
        section_title("Priority review queue", "The highest calibrated probabilities, with historical labels kept separate from predictions.")
        alerts = (
            scored.sort_values("RiskProbability", ascending=False)
            .head(20)[["Time", "Amount", "RiskProbability", "RiskBand", "Class"]]
            .copy()
        )
        alerts["Hour"] = (alerts["Time"] / 3600 % 24).round(2)
        alerts = alerts[["Time", "Hour", "Amount", "RiskProbability", "RiskBand", "Class"]]
        st.dataframe(
            alerts,
            hide_index=True,
            use_container_width=True,
            height=365,
            column_config={
                "Time": st.column_config.NumberColumn("Elapsed (s)", format="%d"),
                "Hour": st.column_config.NumberColumn("Hour", format="%.2f"),
                "Amount": st.column_config.NumberColumn("Amount (units)", format="%.2f"),
                "RiskProbability": st.column_config.ProgressColumn(
                    "Predicted risk", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "Class": st.column_config.NumberColumn("Recorded label (eval only)", format="%d"),
            },
        )
        st.caption("Recorded labels are historical dataset labels shown only for evaluation. They are not generated by the model.")
    with right:
        section_title("Amount-band concentration", "Where high-risk predictions cluster by transaction size.")
        bands = patterns["amount_bands"].copy()
        fig = go.Figure(
            go.Bar(
                x=bands["HighRiskRate"],
                y=bands["AmountBand"].astype(str),
                orientation="h",
                marker=dict(color=bands["HighRiskRate"], colorscale=[[0, "#164E3A"], [1, RED]]),
                hovertemplate="%{y}<br>%{x:.1f}% high risk<extra></extra>",
            )
        )
        fig = chart_style(fig, 340)
        fig.update_layout(xaxis_title="High-risk rate (%)", yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    section_title("Pattern signals", "Descriptive differences in the held-out slice; these are not causal findings.")
    signal_cols = st.columns(3)
    with signal_cols[0]:
        st.markdown(
            kpi_card(
                "Outside-hours share",
                f"{patterns['high_outside_hours_share']:.1f}%",
                f"All records: {patterns['outside_hours_share']:.1f}%",
                AMBER,
            ),
            unsafe_allow_html=True,
        )
    with signal_cols[1]:
        top_features = ", ".join(FEATURE_LABELS.get(f, f) for f in patterns["shifted_features"])
        st.markdown(kpi_card("Largest profile shifts", top_features or "—", "Standardized difference, high vs low risk", CYAN), unsafe_allow_html=True)
    with signal_cols[2]:
        st.markdown(
            kpi_card(
                "Flagged value",
                f"{patterns['high_exposure']:,.0f}",
                f"Mean flagged amount {patterns['average_high_amount']:,.2f}",
                RED,
            ),
            unsafe_allow_html=True,
        )
    st.caption(
        "V1–V28 are anonymized PCA components from the source dataset. Their shifts can highlight model behaviour but "
        "cannot be translated into real-world customer attributes."
    )


def render_inspector() -> None:
    page_intro(
        "CASE WORKBENCH",
        "Transaction Inspector",
        "Examine one transaction against the trained model, adjust its fields and inspect the drivers behind the "
        "calibrated risk score.",
    )
    scored = apply_risk_bands(score_held_out(), threshold)
    top = scored.sort_values("RiskProbability", ascending=False).head(5)
    normal = scored[scored["Class"] == 0].sample(5, random_state=7)
    examples = pd.concat([top, normal]).drop_duplicates(subset=["Time", "Amount"]).reset_index(drop=True)
    example_labels = {
        f"Transaction {idx + 1:02d} · amount {row.Amount:,.2f} · hour {row.Hour:05.2f} · historical label {int(row.Class)}": idx
        for idx, row in examples.iterrows()
    }
    choice = st.selectbox(
        "Start from a held-out example",
        list(example_labels.keys()),
        help="Examples come from the held-out evaluation partition. Values can be edited before analysis.",
    )
    selected_idx = example_labels[choice]
    row = examples.iloc[selected_idx]

    st.caption(
        "Historical labels are shown only to help you explore the labelled public dataset. The model prediction below is "
        "generated from the edited transaction, not copied from a stored result."
    )

    with st.form("aegis_inspector_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            amount = st.number_input("Transaction amount", min_value=0.0, value=float(row["Amount"]), step=1.0, format="%.4f")
        with c2:
            elapsed = st.number_input("Elapsed seconds from first transaction", min_value=0.0, value=float(row["Time"]), step=60.0)
        with c3:
            st.markdown(
                f'<div style="padding-top:1.9rem;color:{MUTED};font-size:.75rem">Hour of day: '
                f"<strong style='color:{CYAN}'>{elapsed / 3600 % 24:05.2f}</strong></div>",
                unsafe_allow_html=True,
            )
        with st.expander("PCA transaction features · V1–V28", expanded=False):
            st.caption("These anonymized components are the source dataset's protected transaction representation.")
            input_values: dict[str, float] = {}
            groups = [V_COLUMNS[i : i + 4] for i in range(0, len(V_COLUMNS), 4)]
            for group in groups:
                cols = st.columns(4)
                for col, feature in zip(cols, group, strict=False):
                    with col:
                        input_values[feature] = st.number_input(
                            feature,
                            value=float(row[feature]),
                            step=0.01,
                            format="%.5f",
                            key=f"inspector_{selected_idx}_{feature}",
                        )
        submitted = st.form_submit_button("Analyse transaction", use_container_width=False)

    if submitted:
        try:
            payload = {"Time": elapsed, "Amount": amount, **input_values}
            transaction = pd.DataFrame([payload])[["Time", *V_COLUMNS, "Amount"]]
            probability = float(score_probabilities(artifact, transaction)[0])
            band = risk_band(probability, threshold)
            with st.spinner("Calculating feature attribution..."):
                contributions, method = signed_feature_contributions(artifact, transaction)
            st.session_state["aegis_inspection"] = {
                "sample_id": selected_idx,
                "probability": probability,
                "band": band,
                "method": method,
                "contributions": contributions,
                "amount": amount,
                "elapsed": elapsed,
                "threshold": threshold,
            }
        except FraudDataError as exc:
            st.error(str(exc))
        except Exception:
            st.error("The transaction could not be analysed. Check the numeric inputs and try again.")

    result = st.session_state.get("aegis_inspection")
    if result and result.get("sample_id") == selected_idx:
        probability = result["probability"]
        band = result["band"]
        color = risk_color(band)
        st.markdown('<div class="aegis-divider"></div>', unsafe_allow_html=True)
        left, right = st.columns([1, 1.7])
        with left:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={"suffix": "%", "font": {"color": color, "size": 36, "family": "Space Grotesk"}},
                    title={"text": "Calibrated fraud probability", "font": {"color": MUTED, "size": 10}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED, "size": 8}},
                        "bar": {"color": color, "thickness": 0.18},
                        "bgcolor": SURFACE_2,
                        "bordercolor": BORDER,
                        "steps": [
                            {"range": [0, max(0.05, threshold * 0.5) * 100], "color": "rgba(16,185,129,.12)"},
                            {"range": [max(0.05, threshold * 0.5) * 100, threshold * 100], "color": "rgba(245,158,11,.12)"},
                            {"range": [threshold * 100, 100], "color": "rgba(239,68,68,.14)"},
                        ],
                        "threshold": {
                            "line": {"color": RED, "width": 3},
                            "thickness": 0.8,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            fig.update_layout(
                height=260,
                margin=dict(l=30, r=42, t=40, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Sans", color=TEXT),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown(
                f'<div style="border:1px solid {color};padding:.8rem;border-radius:2px">'
                f'<div class="aegis-code" style="color:{color}">{band}</div>'
                f"<div style='color:{TEXT};font-size:.82rem;line-height:1.5'>Model probability {probability:.2%} "
                f"at a {threshold:.1%} operating threshold. This is a prediction from statistical patterns, "
                "not confirmation of fraud.</div></div>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Amount {result['amount']:,.2f} · elapsed {result['elapsed'] / 3600:.2f} h. "
                "Risk bands are operational review categories, not legal determinations."
            )
        with right:
            section_title("Why this score?", f"Attribution method: {result['method']}")
            contribution = result["contributions"].copy()
            contribution = contribution.sort_values("Contribution")
            colors = [RED if value > 0 else EMERALD for value in contribution["Contribution"]]
            fig = go.Figure(
                go.Bar(
                    x=contribution["Contribution"],
                    y=contribution["Driver"],
                    orientation="h",
                    marker_color=colors,
                    hovertemplate="%{y}<br>Contribution %{x:.3f}<extra></extra>",
                )
            )
            fig = chart_style(fig, 350)
            fig.update_layout(xaxis_title="Signed contribution to model risk", yaxis_title=None)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "Red bars push the score higher; green bars pull it lower. Values are SHAP model attributions "
                "unless the interface identifies the occlusion fallback. Attribution explains model behaviour, "
                "not causality."
            )
    else:
        st.info("Choose an example or edit the fields, then select Analyse transaction to generate a live prediction and explanation.")


def render_batch() -> None:
    page_intro(
        "INVESTIGATION DESK",
        "Batch Investigation",
        "Score a transaction extract without labels, review the high-risk queue and export a traceable result set.",
    )
    left, right = st.columns([1.15, 1])
    with left:
        section_title("Transaction intake", "CSV with Time, V1–V28 and Amount. Class is optional and not required for scoring.")
        uploaded = st.file_uploader(
            "Upload transaction CSV",
            type=["csv"],
            key="aegis_batch_upload",
            help="Maximum 25 MB / 100,000 rows. Labels are optional for scoring.",
        )
        if uploaded is not None:
            st.caption(f"{uploaded.name} · {getattr(uploaded, 'size', 0) / 1024:.1f} KB")
            if st.button("Validate and score upload", use_container_width=False):
                try:
                    with st.spinner("Validating and scoring transactions..."):
                        batch, batch_report = read_transaction_csv(uploaded, require_label=False)
                        scored_batch = score_transactions(artifact, batch, threshold=threshold)
                    st.session_state["aegis_batch"] = {
                        "data": scored_batch,
                        "report": batch_report,
                        "source": uploaded.name,
                    }
                except FraudDataError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("The batch could not be scored. Confirm the column names and numeric values, then retry.")
    with right:
        section_title("Held-out demonstration", "Score the untouched evaluation slice to explore a realistic workload.")
        st.markdown(
            f'<div class="aegis-info">The demonstration slice contains {artifact["split"]["test_rows"]:,} transactions '
            "from the final 20% of the time-ordered sample. These records were not used for training or threshold "
            "selection.</div>",
            unsafe_allow_html=True,
        )
        if st.button("Load held-out evaluation batch", use_container_width=False):
            st.session_state["aegis_batch"] = {
                "data": score_held_out().copy(),
                "report": source_report,
                "source": "Held-out evaluation slice",
            }
    batch_state = st.session_state.get("aegis_batch")
    if not batch_state:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="aegis-disclaimer">Nothing is scored until you submit an extract or load the demonstration '
            "batch. Files remain in this local session.</div>",
            unsafe_allow_html=True,
        )
        return

    scored_batch = apply_risk_bands(batch_state["data"], threshold)
    patterns = suspicious_patterns(scored_batch, threshold)
    st.markdown('<div class="aegis-divider"></div>', unsafe_allow_html=True)
    st.caption(f"Scored source: {batch_state['source']} · threshold {threshold:.1%}")
    cards = st.columns(4)
    card_values = [
        ("Transactions scored", f"{len(scored_batch):,}", batch_state["source"], CYAN),
        ("High predicted risk", f"{patterns['high_count']:,}", f"{patterns['high_rate']:.2f}% of batch", RED),
        ("Review recommended", f"{int((scored_batch['RiskBand'] == 'Review recommended').sum()):,}", "Secondary review band", AMBER),
        ("Flagged amount", f"{patterns['high_exposure']:,.0f}", "Dataset amount units", EMERALD),
    ]
    for col, data in zip(cards, card_values, strict=False):
        with col:
            st.markdown(kpi_card(*data), unsafe_allow_html=True)
    if "Class" in scored_batch.columns:
        st.caption("This batch includes historical labels, but they are not used to produce or display the score below.")

    section_title("Batch results", "Highest probability first. Download includes every scored row with review guidance.")
    view_cols = ["Time", "Amount", "RiskProbability", "RiskBand", "ReviewAction"]
    if "Class" in scored_batch.columns:
        view_cols.append("Class")
    display = scored_batch.sort_values("RiskProbability", ascending=False)[view_cols].head(1000).copy()
    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
        height=380,
        column_config={
            "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            "RiskProbability": st.column_config.ProgressColumn("Predicted risk", min_value=0.0, max_value=1.0, format="%.3f"),
            "Class": st.column_config.NumberColumn("Recorded label", format="%d"),
        },
    )
    source_slug = batch_state["source"].replace(" ", "_").lower()
    if source_slug.endswith(".csv"):
        source_slug = source_slug[:-4]
    st.download_button(
        "Download scored batch (CSV)",
        data=csv_report(scored_batch.sort_values("RiskProbability", ascending=False)),
        file_name=f"aegis_scored_{source_slug}.csv",
        mime="text/csv",
    )
    st.caption(
        "The score is a prioritization signal. High-risk rows require investigation; do not block a transaction or "
        "label a customer on the model output alone."
    )


def render_model_intelligence() -> None:
    page_intro(
        "MODEL GOVERNANCE",
        "Model Intelligence",
        "Inspect honest holdout performance, compare candidates, review calibration and understand where the model "
        "is reliable — and where it is not.",
    )
    evaluation = artifact["evaluation"]
    y_test = evaluation["y_test"]
    scores = evaluation["selected_test_scores"]
    metrics = classification_metrics(y_test, scores, threshold)
    comparison = artifact["comparison"]
    section_title("Selected model", "The winner is chosen on validation PR-AUC before the test partition is evaluated.")
    cards = st.columns(5)
    card_data = [
        ("Selected algorithm", artifact["model_name"], "Compared against XGBoost", EMERALD),
        ("Test PR-AUC", f"{metrics['pr_auc']:.3f}", "Average precision", CYAN),
        ("Test ROC-AUC", f"{metrics['roc_auc']:.3f}", "Ranking quality", CYAN),
        ("Precision", f"{metrics['precision']:.3f}", f"At {threshold:.1%} threshold", AMBER),
        ("Recall", f"{metrics['recall']:.3f}", f"{metrics['false_negative']} missed in test", RED),
    ]
    for col, data in zip(cards, card_data, strict=False):
        with col:
            st.markdown(kpi_card(*data), unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        section_title("Confusion matrix", f"Chronological test set · {len(y_test):,} records at the current threshold.")
        cm = np.array(
            [
                [metrics["true_negative"], metrics["false_positive"]],
                [metrics["false_negative"], metrics["true_positive"]],
            ]
        )
        fig = go.Figure(
            go.Heatmap(
                z=cm,
                x=["Predicted legitimate", "Predicted high risk"],
                y=["Actually legitimate", "Actually fraud"],
                text=cm,
                texttemplate="%{text:,}",
                textfont=dict(size=15),
                colorscale=[[0, "#0E1928"], [0.5, "#115E59"], [1, EMERALD]],
                showscale=False,
                hovertemplate="%{y}<br>%{x}: %{z:,}<extra></extra>",
            )
        )
        fig = chart_style(fig, 330)
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            f"{metrics['true_positive']} frauds flagged, {metrics['false_positive']} legitimate records flagged, "
            f"{metrics['false_negative']} frauds missed."
        )
    with right:
        section_title("Candidate comparison", "Validation selection followed by a single held-out test evaluation.")
        rows = []
        for name, result in comparison.items():
            rows.append(
                {
                    "Candidate": name,
                    "Validation PR-AUC": f"{result['validation']['pr_auc']:.4f}",
                    "Validation F1": f"{result['validation']['f1']:.4f}",
                    "Test PR-AUC": f"{result['test_pr_auc']:.4f}",
                    "Test recall @ threshold": f"{result['test_at_selected_threshold']['recall']:.4f}",
                    "Status": "Selected" if name == artifact["model_name"] else "Compared",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.markdown(
            f'<div class="aegis-info">Class imbalance handling: balanced class weights for Logistic Regression and '
            f"scale_pos_weight for XGBoost. Probabilities are Platt-calibrated on validation. "
            f"Operating prevalence in this sample is {source_report['fraud_rate']:.2%}; the source population is "
            "far more imbalanced, so absolute flag volumes would not transfer directly.</div>",
            unsafe_allow_html=True,
        )

    section_title("Precision–recall performance", "PR curves are more informative than ROC curves when fraud is rare.")
    left, right = st.columns(2)
    with left:
        pr = pr_curve(y_test, scores)
        pr_xgb = pr_curve(y_test, evaluation["xgb_test_scores"])
        pr_log = pr_curve(y_test, evaluation["logistic_test_scores"])
        fig = go.Figure()
        for frame, name, color, width in [
            (pr_log, "Logistic Regression", CYAN, 1.6),
            (pr_xgb, "XGBoost", AMBER, 1.6),
            (pr, f"Selected · {artifact['model_name']}", EMERALD, 2.7),
        ]:
            fig.add_trace(
                go.Scatter(
                    x=frame["recall"],
                    y=frame["precision"],
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=width),
                    hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[metrics["recall"]],
                y=[metrics["precision"]],
                mode="markers",
                name="Operating point",
                marker=dict(color=RED, size=9, symbol="x"),
                hovertemplate="Operating<br>Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>",
            )
        )
        fig = chart_style(fig, 350, legend=True)
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1.02], yaxis_range=[0, 1.03])
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        roc = roc_curve_frame(y_test, scores)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=artifact["model_name"],
                line=dict(color=CYAN, width=2.4),
                fill="tozeroy",
                fillcolor="rgba(34,211,238,.06)",
                hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random",
                line=dict(color=MUTED, width=1, dash="dot"),
                hoverinfo="skip",
            )
        )
        fig = chart_style(fig, 350, legend=True)
        fig.update_layout(xaxis_title="False-positive rate", yaxis_title="True-positive rate")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    section_title("Threshold trade-off", "Moving the operating threshold changes the precision/recall balance.")
    curve = threshold_curve(y_test, scores)
    fig = go.Figure()
    for col, color, name in [
        ("precision", EMERALD, "Precision"),
        ("recall", CYAN, "Recall"),
        ("f1", AMBER, "F1"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=curve["threshold"],
                y=curve[col],
                mode="lines",
                name=name,
                line=dict(color=color, width=2),
                hovertemplate=f"Threshold %{{x:.3f}}<br>{name} %{{y:.3f}}<extra></extra>",
            )
        )
    fig.add_vline(x=threshold, line=dict(color=RED, width=1.2, dash="dot"))
    fig = chart_style(fig, 320, legend=True)
    fig.update_layout(xaxis_title="Decision threshold", yaxis_title="Score")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    left, right = st.columns([1, 1])
    with left:
        section_title("Model drivers", artifact["importance_method"])
        importance = artifact["feature_importance"].head(12).sort_values("Importance")
        importance["Driver"] = importance["Feature"].map(lambda f: FEATURE_LABELS.get(f, f))
        fig = go.Figure(
            go.Bar(
                x=importance["Importance"],
                y=importance["Driver"],
                orientation="h",
                marker_color=EMERALD,
                hovertemplate="%{y}<br>%{x:.4f}<extra></extra>",
            )
        )
        fig = chart_style(fig, 330)
        fig.update_layout(xaxis_title="Relative importance", yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        section_title("Validation design", "Time-ordered splits prevent future transactions from leaking into training.")
        split = artifact["split"]
        split_frame = pd.DataFrame(
            [
                ("Training", f"{split['train_rows']:,}", split["train_fraud"], "Model fitting and preprocessing"),
                ("Validation", f"{split['validation_rows']:,}", split["validation_fraud"], "Threshold and model selection"),
                ("Test", f"{split['test_rows']:,}", split["test_fraud"], "Final evaluation once"),
            ],
            columns=["Partition", "Rows", "Fraud examples", "Purpose"],
        )
        st.dataframe(split_frame, hide_index=True, use_container_width=True)
        st.caption(
            "Preprocessing parameters are fit on training data only. The bundled sample keeps all 492 frauds and a "
            "deterministic 50,000-row legitimate sample, so the displayed base rate is not the source population rate."
        )
        st.markdown(
            f'<div class="aegis-info"><strong>Explanation support.</strong> The selected {artifact["model_name"]} model '
            "uses SHAP attributions in the inspector. If SHAP is unavailable or incompatible, the application falls "
            "back to an explicitly labelled occlusion test. Anonymized PCA features limit real-world interpretation."
            "</div>",
            unsafe_allow_html=True,
        )


def render_reports() -> None:
    page_intro(
        "EVIDENCE & EXPORT",
        "Risk Reports",
        "Package the current threshold, held-out evaluation, review queue and methodology into a traceable PDF or "
        "CSV extract.",
    )
    batch_state = st.session_state.get("aegis_batch")
    if batch_state:
        scored = apply_risk_bands(batch_state["data"], threshold)
        source_label = batch_state["source"]
    else:
        scored = apply_risk_bands(score_held_out(), threshold)
        source_label = "Held-out evaluation slice"
    patterns = suspicious_patterns(scored, threshold)
    evaluation = artifact["evaluation"]
    metrics = classification_metrics(evaluation["y_test"], evaluation["selected_test_scores"], threshold)
    top_transactions = scored.sort_values("RiskProbability", ascending=False).head(20)

    left, right = st.columns([1.1, 1])
    with left:
        section_title("Report specification", "The PDF is generated from the data currently being reviewed.")
        spec = pd.DataFrame(
            [
                ("Records in report", f"{len(scored):,}"),
                ("Source", source_label),
                ("Model", artifact["model_name"]),
                ("Threshold", f"{threshold:.2%}"),
                ("High-risk queue", f"{patterns['high_count']:,}"),
                ("Test PR-AUC", f"{metrics['pr_auc']:.4f}"),
                ("Calibration", artifact.get("calibration_note", "—")),
            ],
            columns=["Attribute", "Value"],
        )
        st.dataframe(spec, hide_index=True, use_container_width=True)
        if st.button("Generate risk report (PDF)", use_container_width=False):
            try:
                with st.spinner("Assembling the risk report..."):
                    pdf = build_pdf_report(
                        metrics=metrics,
                        patterns=patterns,
                        top_transactions=top_transactions,
                        threshold=threshold,
                        model_name=artifact["model_name"],
                        row_count=len(scored),
                    )
                signature = hashlib.sha1(
                    f"{source_label}|{threshold}|{len(scored)}|{scored['RiskProbability'].sum():.6f}".encode()
                ).hexdigest()
                st.session_state["aegis_pdf"] = pdf
                st.session_state["aegis_pdf_signature"] = signature
            except Exception:
                st.error("The PDF could not be generated. Refresh the batch and try again.")
        current_signature = hashlib.sha1(
            f"{source_label}|{threshold}|{len(scored)}|{scored['RiskProbability'].sum():.6f}".encode()
        ).hexdigest()
        if st.session_state.get("aegis_pdf") and st.session_state.get("aegis_pdf_signature") == current_signature:
            st.download_button(
                "Download risk report (PDF)",
                data=st.session_state["aegis_pdf"],
                file_name="aegis_risk_report.pdf",
                mime="application/pdf",
                use_container_width=False,
            )
        elif st.session_state.get("aegis_pdf"):
            st.info("The threshold or reviewed batch changed. Generate the PDF again to match the current view.")
    with right:
        section_title("Machine-readable extract", "Every scored row, review band and action guidance.")
        st.download_button(
            "Download scored data (CSV)",
            data=csv_report(scored.sort_values("RiskProbability", ascending=False)),
            file_name="aegis_scored_transactions.csv",
            mime="text/csv",
            use_container_width=False,
        )
        st.markdown(
            '<div class="aegis-disclaimer"><strong>Interpretation guardrail.</strong> A high predicted risk is not a '
            "confirmed fraud finding. This report supports prioritization and must be followed by human review, "
            "customer verification and appropriate regulatory process. Historical labels may contain reporting bias."
            "</div>",
            unsafe_allow_html=True,
        )

    section_title("Report preview", "The same headline figures included in the exported document.")
    preview_cols = st.columns(4)
    values = [
        ("Precision", f"{metrics['precision']:.3f}", EMERALD),
        ("Recall", f"{metrics['recall']:.3f}", CYAN),
        ("F1 score", f"{metrics['f1']:.3f}", AMBER),
        ("PR-AUC", f"{metrics['pr_auc']:.3f}", CYAN),
    ]
    for col, (label, value, color) in zip(preview_cols, values, strict=False):
        with col:
            st.markdown(kpi_card(label, value, "Held-out evaluation", color), unsafe_allow_html=True)
    st.dataframe(
        top_transactions[["Time", "Amount", "RiskProbability", "RiskBand"]].head(12),
        hide_index=True,
        use_container_width=True,
        column_config={
            "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            "RiskProbability": st.column_config.ProgressColumn("Predicted risk", min_value=0.0, max_value=1.0, format="%.3f"),
        },
    )
    st.caption(
        "Data source: ULB Machine Learning Group / Worldline credit-card fraud dataset (2013), distributed via OpenML "
        "dataset 1597. V1–V28 are anonymized PCA components."
    )


try:
    if page == "Risk Command Center":
        render_command_center()
    elif page == "Transaction Inspector":
        render_inspector()
    elif page == "Batch Investigation":
        render_batch()
    elif page == "Model Intelligence":
        render_model_intelligence()
    elif page == "Risk Reports":
        render_reports()
except FraudDataError as exc:
    st.error(str(exc))
except Exception:
    if os.getenv("AEGIS_DEBUG"):
        raise
    st.error("This module could not be completed. The command center is still running; retry the action or reload the page.")
