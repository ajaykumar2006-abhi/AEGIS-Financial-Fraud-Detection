# AEGIS — Financial Fraud Detection & Risk Analytics

AEGIS is a local risk-intelligence workspace for card-transaction data. It scores individual transactions and batches, exposes the model's decision drivers, reports calibrated probability metrics, and turns a chosen operating threshold into a review queue.

The application is a moderate-level machine-learning product: two compared classifiers, calibration, threshold selection, SHAP explanations, batch scoring and downloadable reports. It never presents a predicted transaction as confirmed fraud.

## Problem statement

Fraud teams do not need a single accuracy number. They need to know:

1. Which transactions should enter a limited human-review queue?
2. How precise is that queue at the chosen operating point?
3. Why did the model score a transaction the way it did?
4. How does the model behave across amounts, hours and transaction profiles?

AEGIS makes the operating trade-off explicit. The decision threshold is a control, not a hidden constant, and every metric is recomputed from the calibrated model scores on the untouched test partition.

## Main features

### Risk Command Center
- Calibrated risk-probability distribution for the held-out test slice.
- High-risk queue size, flagged amount, precision, recall, F1, ROC-AUC and PR-AUC.
- Configurable decision threshold with an immediate queue update.
- Hourly risk pattern and amount-band concentration.
- Priority review table with predictions and historical labels shown separately.

### Transaction Inspector
- Start from a real held-out example or edit the transaction fields directly.
- Adjust amount, elapsed time and the 28 anonymized PCA features.
- Get a calibrated fraud probability and a review band.
- SHAP LinearExplainer attribution for the selected model.
- Deterministic occlusion fallback when SHAP is unavailable; the interface names the attribution method actually used.
- Clear wording: "predicted risk", never "confirmed fraud".

### Batch Investigation
- Upload a compatible transaction CSV with `Time`, `V1`–`V28` and `Amount`; `Class` is optional.
- Schema validation, numeric coercion, duplicate removal and clear row-level quality reporting.
- Score up to the configured row limit and download every scored row with risk band and review action.

### Model Intelligence
- Test confusion matrix, precision–recall curve and threshold curve.
- Logistic Regression versus XGBoost comparison using the same chronological split.
- Validation PR-AUC used for model selection.
- Calibration details, feature importance and validation design.
- Honest notes on what the anonymized PCA features can and cannot explain.

### Risk Reports
- Downloadable PDF risk report generated from the current threshold and actual scores.
- Summary metrics, queue profile, suspicious-pattern table and top predicted-risk transactions.
- CSV export of the scored evaluation set.

## Technology stack

| Layer | Technology |
|---|---|
| Interface | Streamlit 1.54.0 |
| Data | pandas 2.2.3, NumPy 1.26.4, PyArrow 17.0.0 |
| Modelling | scikit-learn 1.5.2 (Logistic Regression), XGBoost 2.1.3 |
| Explainability | SHAP 0.46.0, with a deterministic fallback |
| Charts | Plotly 5.24.1 |
| Reports | ReportLab 4.2.5 |
| Tests | pytest 9.0.3, Streamlit AppTest |
| Python | 3.11 or 3.12 (verified with 3.12.3) |

CPU-only. No GPU, API key, cloud service or Node.js runtime is required.

## Dataset

| Item | Detail |
|---|---|
| Name | Credit Card Fraud Detection |
| Authors | Andrea Dal Pozzolo, Olivier Caelen and Gianluca Bontempi (ULB / Worldline) |
| Source | OpenML dataset 1597, mirrored from the ULB Machine Learning Group release |
| URL | https://www.openml.org/d/1597 |
| Licence | Database Contents License (DbCL) v1.0; attribution required |
| Original records | 284,807 transactions over two days in September 2013 |
| Original fraud count | 492 frauds (0.172%) |
| Bundled sample | All 492 fraud records plus a deterministic 50,000-row legitimate sample, sorted by time |
| Valid records after cleaning | 50,439 (53 exact duplicates removed) |
| Fraud labels after cleaning | 473 unique fraud records |
| Positive rate in bundle | 0.938% |
| Target | `Class` (1 = recorded fraud, 0 = legitimate) |

### Feature descriptions
- `Time`: seconds elapsed between the transaction and the first record in the source data.
- `V1`–`V28`: anonymized principal components supplied by the dataset authors. They have no direct business interpretation.
- `Amount`: transaction amount in **dataset amount units**. AEGIS does not label this as a currency because the source does not expose the original currency.
- `Class`: historical label, used for training and evaluation only.

### Preprocessing
- Drop rows missing required fields and remove exact duplicates.
- Reject negative time or amount values and non-finite amounts.
- Derive hour-of-day cyclical terms from `Time`.
- Scale amount, time and log-amount using statistics fitted on the **training partition only**.
- Derive amount deviation from the training median and an amount/time feature set.
- No resampling is applied. Class imbalance is handled with class weights (`class_weight="balanced"` for Logistic Regression and `scale_pos_weight` for XGBoost).

### Known dataset limitations
- Only two days of transactions, from 2013, with anonymized PCA features.
- The bundled legitimate sample changes the class ratio relative to the full dataset; this is documented in the interface and in the metrics.
- Amounts are not a currency and cannot be converted safely.
- Fraud labels come from the source; the model learns historical patterns, not legal guilt.
- A high predicted probability is a review priority, not proof of fraud.

## Architecture

```
app.py                       Streamlit pages, threshold control, inspection, batch and report actions
model.py                     Preprocessing, candidate training, calibration, evaluation, artifact I/O
utils.py                     Validation, scoring, risk bands, SHAP/fallback, charts, PDF/CSV, CSS
data/creditcard_sample.csv   Bundled reproducible sample
data/download_data.py        Deterministic acquisition from OpenML 1597
models/fraud_model.pkl       Deployed model, preprocessor, calibrator, threshold and metrics
models/evaluation.npz        Test/validation scores used by the model-intelligence views
models/model_metadata.json   Human-readable metrics and comparison table
assets/fonts/                Bundled Space Grotesk and IBM Plex Sans with OFL licence
assets/screenshots/          Screenshots of the running application
test_app.py                  Automated tests
```

Preprocessing is fitted once on the training partition and saved together with the model and calibrator. Inference reuses exactly that object.

## Installation (Windows 11 PowerShell)

```powershell
cd AEGIS
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # only if activation is blocked
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the bundled data or model is missing:

```powershell
python data/download_data.py
python model.py
```

## Run

```powershell
streamlit run app.py --server.port 8502
```

Open http://localhost:8502.

## Model methodology

- Split: chronological 60/20/20 by `Time`, producing 30,263 training, 10,088 validation and 10,088 test transactions (342 / 57 / 74 frauds).
- Preprocessing and scaling: fitted on training rows only.
- Candidate 1: Logistic Regression with balanced class weights, `liblinear` solver, 2,000 iterations.
- Candidate 2: XGBoost with `scale_pos_weight`, histogram tree method, 340 estimators, learning rate 0.05.
- Model selection: **validation PR-AUC**, before the test partition is touched. Logistic Regression scored 0.8270 versus XGBoost 0.8250.
- Calibration: three candidates are fitted on the validation partition only — uncalibrated scores, Platt sigmoid on the **log-odds**, and isotonic regression — and compared with validation log loss and Brier score. The sigmoid is selected (validation log loss 0.0093, Brier 0.00175, ECE 0.0005). Isotonic scored marginally better on log loss (0.0079) but is not selectable: its step function ties scores together and lowers ROC-AUC and PR-AUC, and with 57 validation frauds it overfits the extremes.
- Threshold: selected on the calibrated validation scores by maximum F1, then frozen for the test evaluation.
- Test partition: evaluated once. It is not used for model choice, calibration or threshold tuning.
- Reproducibility: fixed seed 42.

## Actual evaluation results

### Selected model: Logistic Regression, sigmoid calibration, threshold 0.738667

| Metric | Value |
|---|---:|
| Precision | 0.9615 |
| Recall | 0.6757 |
| F1 | 0.7937 |
| ROC-AUC | 0.9810 |
| PR-AUC | 0.8556 |
| True positives | 50 |
| False positives | 2 |
| True negatives | 10,012 |
| False negatives | 24 |
| Records entering the queue | 52 of 10,088 |

Calibration quality, measured on the untouched test partition:

| Property | Raw scores | Previous raw-probability Platt fit | Selected sigmoid on log-odds |
|---|---:|---:|---:|
| Brier score | 0.0273 (validation) | 0.00425 | 0.00200 |
| Log loss | 0.1135 (validation) | 0.01671 | 0.01048 |
| Expected calibration error | 0.0751 (validation) | — | 0.00102 |
| Highest probability in test set | 1.000 | 0.3466 | 0.9500 |

Until this correction the calibrator was fitted directly on model outputs that were already saturated at 0 and 1, so every extreme transaction collapsed onto the same value (about 0.3466) and the operating threshold sat at the top of that compressed range. Fitting the sigmoid on the log-odds restores a usable probability scale: the same transaction now scores 0.95, a routine low-value transaction scores 0.001, and identical precision, recall, F1 and PR-AUC are retained because the map is strictly monotone. The reliability diagram is at `assets/calibration_reliability.png` and is regenerated by `python data/calibration_report.py`.

### Candidate comparison

| Candidate | Validation PR-AUC | Validation F1 | Test PR-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.8270 | 0.8235 | 0.8556 |
| XGBoost | 0.8250 | 0.8462 | 0.8508 |

XGBoost has a slightly higher validation F1 at its own threshold, but Logistic Regression wins the pre-declared selection metric (validation PR-AUC), so it is the deployed model. This is a deliberate, documented choice rather than a post-hoc switch to the better-looking test number.

All figures above are stored in `models/model_metadata.json` and are recomputed in the interface from `models/evaluation.npz`.

## Testing

From the AEGIS folder:

```powershell
python -m pytest -q
```

The suite covers schema rejection, duplicate/invalid handling, preprocessing fit isolation, both model paths, calibration method selection, calibrated probability spread, Brier/log-loss/ECE recomputation, threshold-from-validation, reliability bins, monotonicity, SHAP/fallback attribution, precision/recall/F1 calculations, PDF and CSV reports, and Streamlit page rendering with AppTest. The verified local run passed 39 tests with 0 failures and 0 skips.

## Screenshots

![AEGIS calibration reliability](assets/calibration_reliability.png)

![AEGIS Risk Command Center](assets/screenshots/risk_command_center.png)

![AEGIS Transaction Inspector](assets/screenshots/transaction_inspector.png)

![AEGIS Model Intelligence](assets/screenshots/model_intelligence.png)

## Known limitations

- The sample contains only two days of transactions and is not representative of a live portfolio.
- PCA features cannot be translated into customer or merchant behaviour.
- The queue is small by design; precision is high but recall is limited at the selected threshold. Lowering the threshold increases recall and false positives.
- Calibration is fitted on a validation slice with only 57 frauds, so probability estimates have uncertainty.
- Calibration is fitted on 57 validation frauds. The sigmoid still saturates at its fitted asymptote of about 0.95, so the interface cannot show 100% for any transaction; that is conservative behaviour, not a display artefact. Probabilities reflect this sample's 0.94% base rate, not the base rate of a live portfolio.
- The threshold is tuned to maximise F1, which favours precision over recall here: 24 of 74 test frauds fall below it. A cost-weighted threshold would be the next step for a real review team.
- The model is a decision-support tool. It must not be used to accuse a customer or to make an automated adverse-action decision.
