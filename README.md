# FreightIQ – Route-Aware Freight Rate Prediction & Intelligence

End-to-end supervised ML regression pipeline for predicting freight spot rates (`posted_rate`) using geographical, transportation, and stationary temporal intelligence.

---

## Project Architecture

```text
FreightIQ/
├── data/
│   ├── train-test.csv                      # 48,000 labelled loads (Jan–Oct 2025) [local, gitignored]
│   ├── validation.csv                      # 12,000 unlabelled loads (Nov–Dec 2025) [local, gitignored]
│   ├── validation-predictions-template.csv # Required 12,000-row ID template [local, gitignored]
│   └── december-chart-inputs.csv           # 31-row fixed-lane Dec 2025 inputs [local, gitignored]
├── src/
│   ├── __init__.py
│   ├── utils.py                            # Paths, geospatial math, metrics, JSON helpers
│   ├── data_loader.py                      # CSV loading & schema validation
│   ├── eda.py                              # Dataset audit & EDA figure generation
│   ├── preprocessing.py                    # Leakage-free FreightPreprocessor
│   ├── feature_engineering.py              # Geographical, transportation, market & temporal features
│   ├── train.py                            # 3-fold chronological CV, ablation & full retraining
│   ├── evaluate.py                         # Slice metrics, residual plots & SHAP explainability
│   ├── predict.py                          # Generates validation_predictions.csv & Dec predictions
│   └── report_generator.py                 # Builds reports/technical_report.pdf
├── notebooks/
│   └── exploratory_analysis.ipynb
├── models/                                 # Saved joblib model bundle [gitignored]
├── reports/
│   ├── figures/                            # Diagnostic & SHAP plots
│   ├── eda_summary.json
│   ├── feature_ablation.csv
│   ├── model_comparison.csv
│   ├── validation_metrics.json
│   └── technical_report.pdf
├── scorer_results/
│   └── candidate_december.png
├── tests/
│   ├── test_preprocessing.py
│   ├── test_features.py
│   └── test_predictions.py
├── score.py                                # Official assessment validation & chart script
├── pyproject.toml
├── requirements.txt
└── validation_predictions.csv              # Final 12,000-row submission
```

---

## Prerequisites & Installation

- Python 3.12+ (tested on Windows with Python 3.12.10)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

---

## Dataset Placement

Place the supplied assessment CSV files into `data/` and `score.py` in the repository root:
- `data/train-test.csv`
- `data/validation.csv`
- `data/validation-predictions-template.csv`
- `data/december-chart-inputs.csv`
- `score.py`

*(Raw input datasets in `data/` and trained `.joblib` binaries in `models/` are excluded via `.gitignore` to keep the repository lightweight, while `validation_predictions.csv` and `scorer_results/candidate_december.png` are included for submission verification.)*

---

## Reproducing the Pipeline

Run the steps below from the `FreightIQ/` root directory:

1. **Exploratory Data Analysis & Dataset Audit**
   ```powershell
   python -m src.eda
   ```
   Outputs: `reports/eda_summary.json` and EDA figures in `reports/figures/`.

2. **Chronological Validation, Feature Ablation & Model Training**
   ```powershell
   python -m src.train
   ```
   Outputs: `models/freightiq_model.joblib`, `reports/model_comparison.csv`, `reports/feature_ablation.csv`, `reports/validation_metrics.json`, and evaluation/SHAP figures in `reports/figures/`.

3. **Generate Final Predictions**
   ```powershell
   python -m src.predict
   ```
   Outputs: `validation_predictions.csv` (12,000 rows aligned to `validation-predictions-template.csv`) and fills `predicted_rate` in `data/december-chart-inputs.csv` (31 rows).

4. **Run the Official Scorer**
   ```powershell
   python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
   ```
   Outputs: `scorer_results/candidate_december.png` and format/positivity verification. *(Note: `score.py` validates file structure and generates the December chart; final validation metrics on `validation.csv` are calculated by Spotter after submission.)*

5. **Run Automated Tests**
   ```powershell
   pytest -v
   ```

6. **Generate Technical PDF Report**
   ```powershell
   python -m src.report_generator
   ```
   Outputs: `reports/technical_report.pdf`.
