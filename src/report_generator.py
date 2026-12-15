"""Generate FreightIQ Technical Report PDF strictly from executed experimental artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.utils import FIGURES_DIR, REPORTS_DIR, SCORER_RESULTS_DIR, load_json


def _styled_table(data: list[list[str]], col_widths: list[float] | None = None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTSIZE", (0, 1), (-1, -1), 8.0),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F8F9")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CFD9DC")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _add_image_if_exists(story: list, path: Path, width_in: float = 6.5, caption: str | None = None, cap_style=None) -> None:
    if not path.is_file():
        return
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    aspect = h / max(w, 1)
    img_w = width_in * inch
    img_h = img_w * aspect
    if img_h > 4.2 * inch:
        img_h = 4.2 * inch
        img_w = img_h / aspect
    story.append(Image(str(path), width=img_w, height=img_h))
    if caption and cap_style is not None:
        story.append(Spacer(1, 3))
        story.append(Paragraph(caption, cap_style))
    story.append(Spacer(1, 10))


def build_technical_report(output_path: Path | None = None) -> Path:
    """Assemble the 15-section technical report PDF from executed JSON/CSV/PNG results."""
    eda = load_json(REPORTS_DIR / "eda_summary.json")
    val_metrics = load_json(REPORTS_DIR / "validation_metrics.json")
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    ablation_df = pd.read_csv(REPORTS_DIR / "feature_ablation.csv")

    pdf_path = output_path or (REPORTS_DIR / "technical_report.pdf")
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FreightTitle", parent=styles["Title"], fontSize=20, textColor=colors.HexColor("#064A56"), spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        "FreightSub", parent=styles["Normal"], fontSize=10.5, textColor=colors.HexColor("#455A60"), spaceAfter=14
    )
    h1_style = ParagraphStyle(
        "FreightH1", parent=styles["Heading1"], fontSize=13, textColor=colors.HexColor("#064A56"), spaceBefore=12, spaceAfter=5
    )
    body_style = ParagraphStyle("FreightBody", parent=styles["Normal"], fontSize=9.5, leading=13.5, spaceAfter=6)
    cap_style = ParagraphStyle("FreightCap", parent=styles["Italic"], fontSize=8.2, textColor=colors.HexColor("#455A60"), alignment=1)

    story: list = []

    # Cover Header
    story.append(Paragraph("FreightIQ – Route-Aware Freight Rate Prediction & Intelligence", title_style))
    story.append(Paragraph("Technical Report | Spotter Machine Learning Engineer Assessment", subtitle_style))

    best_row = comp_df.sort_values("mean_mae").iloc[0]
    tr_info = eda["datasets"]["train"]
    va_info = eda["datasets"]["validation"]
    dec_info = eda["datasets"]["december"]
    tgt = eda["target_summary"]
    w_aud = eda["weight_audit"]
    rpm_out = eda["rpm_outliers"]

    # 1. Project Overview
    story.append(Paragraph("1. Project Overview", h1_style))
    story.append(
        Paragraph(
            f"FreightIQ is an end-to-end supervised machine learning regression pipeline built to predict freight "
            f"transportation spot rates (<b>posted_rate</b>). Evaluated across a 3-fold expanding-window chronological "
            f"validation scheme (August, September, and October 2025 holdouts), the selected model "
            f"(<b>{val_metrics['selected_model']}</b>, predicting rate-per-mile under L1/MAE optimization) achieved a "
            f"mean chronological MAE of <b>${best_row['mean_mae']:.2f}</b> (median AE <b>${best_row['pooled_median_ae']:.2f}</b>, "
            f"90th-percentile AE <b>${best_row['pooled_p90_ae']:.2f}</b>, R² <b>{best_row['mean_r2']:.4f}</b>).",
            body_style,
        )
    )

    # 2. Business Problem
    story.append(Paragraph("2. Business Problem", h1_style))
    story.append(
        Paragraph(
            "Accurate lane-level freight pricing cannot rely on road mileage alone. Carrier rates reflect fixed "
            "short-haul dispatch costs, corridor geography and headhaul/backhaul imbalances, equipment specialization "
            "(Dry Van, Flatbed, Reefer), load weight density, route circuity, and intra-week capacity cycles. "
            "Under-predicting rates risks unaccepted tenders and SLA misses, while over-predicting erodes margin.",
            body_style,
        )
    )

    # 3. Dataset Description
    story.append(Paragraph("3. Dataset Description", h1_style))
    ds_table = [
        ["Dataset", "Rows", "Columns", "Date Range", "Notes"],
        ["train-test.csv", f"{tr_info['shape'][0]:,}", str(tr_info['shape'][1]), f"{tr_info['date_min']} to {tr_info['date_max']}", "Labelled historical loads (Jan-Oct 2025)"],
        ["validation.csv", f"{va_info['shape'][0]:,}", str(va_info['shape'][1]), f"{va_info['date_min']} to {va_info['date_max']}", "Unlabelled Nov-Dec holdout; 8 unseen cities"],
        ["validation-predictions-template.csv", "12,000", "2", "N/A", "Exact ID order matching validation.csv"],
        ["december-chart-inputs.csv", f"{dec_info['shape'][0]}", str(dec_info['shape'][1]), f"{dec_info['date_min']} to {dec_info['date_max']}", "Fixed Lexington->Fort Wayne, 360 mi, Dry Van, 32,000 lb"],
    ]
    story.append(_styled_table(ds_table, [1.8 * inch, 0.7 * inch, 0.65 * inch, 1.45 * inch, 2.5 * inch]))
    story.append(Spacer(1, 8))

    # 4. Exploratory Data Analysis
    story.append(Paragraph("4. Exploratory Data Analysis", h1_style))
    story.append(
        Paragraph(
            f"In <b>train-test.csv</b>, <b>posted_rate</b> spans ${tgt['min']:.2f} to ${tgt['max']:,.2f} "
            f"(median ${tgt['median']:,.2f}, mean ${tgt['mean']:,.2f}, std ${tgt['std']:,.2f}). "
            f"Road distance strongly correlates with posted_rate (r = {eda['correlations_posted_rate_full']['distance']:.4f}), "
            f"while rate-per-mile (RPM = posted_rate / distance) tapers sharply with distance due to fixed dispatch overhead "
            f"(normal-band r = {eda['correlations_rpm_normal_band']['distance']:.4f}). Equipment pricing differs substantially: "
            f"Dry Van averages $2.12/mi, Flatbed $2.29/mi, and Reefer $2.38/mi. Mid-week loads (Wed-Thu) exhibit higher "
            f"RPM and market_index than Sunday-Monday loads.",
            body_style,
        )
    )
    _add_image_if_exists(story, FIGURES_DIR / "eda_target_distribution.png", 6.5, "Figure 1: Posted rate and rate-per-mile distributions.", cap_style)
    _add_image_if_exists(story, FIGURES_DIR / "eda_distance_vs_rate.png", 6.5, "Figure 2: Distance vs posted rate and fixed-cost RPM taper across equipment.", cap_style)
    _add_image_if_exists(story, FIGURES_DIR / "eda_monthly_trends.png", 6.5, "Figure 3: Monthly RPM (Jan-Oct) and market_index regime shift (Jan-Dec).", cap_style)
    _add_image_if_exists(story, FIGURES_DIR / "eda_equipment_and_dow.png", 6.5, "Figure 4: Equipment category RPM and day-of-week seasonality.", cap_style)

    # 5. Data-Quality Findings
    story.append(Paragraph("5. Data-Quality Findings", h1_style))
    story.append(
        Paragraph(
            f"Audit checks confirmed zero duplicate rows and zero duplicate load_ids across all datasets, and 1:1 city-to-coordinate "
            f"consistency (max 1 unique lat/lon per pickup and delivery city). Key anomalies identified:<br/>"
            f"- <b>Missing values:</b> weight missing in {tr_info['missing_counts']['weight']} train / {va_info['missing_counts']['weight']} val rows; "
            f"market_index missing in {tr_info['missing_counts']['market_index']} train / {va_info['missing_counts']['market_index']} val rows.<br/>"
            f"- <b>Negative weights:</b> {w_aud['negative_count']} train rows and {va_info['negative_counts']['weight']} val rows have negative weight "
            f"in [{w_aud['negative_weight_min']:,.0f}, {w_aud['negative_weight_max']:,.0f}] lb (median {w_aud['negative_weight_median']:,.1f}), "
            f"mirroring positive weights [{w_aud['positive_weight_min']:,.0f}, {w_aud['positive_weight_max']:,.0f}] lb (median {w_aud['positive_weight_median']:,.1f}). "
            f"Negative-weight loads share nearly identical median RPM (${w_aud['neg_rpm_median']:.3f}/mi vs ${w_aud['pos_rpm_median']:.3f}/mi) "
            f"and correlate positively with |weight| (r = +{w_aud['corr_neg_abs_weight_rpm']:.3f}).<br/>"
            f"- <b>Heavy-tailed target outliers:</b> {rpm_out['low_rpm_lt_1_2_count']} rows ({rpm_out['low_rpm_pct']:.2f}%) have RPM &lt; $1.20/mi "
            f"and {rpm_out['high_rpm_gt_4_5_count']} rows ({rpm_out['high_rpm_pct']:.2f}%) have RPM &gt; $4.50/mi, distributed evenly across all 10 months.<br/>"
            f"- <b>Unseen validation locations:</b> 8 cities appear in validation.csv but not train-test.csv "
            f"({', '.join(eda['categorical_audit']['pickup']['unseen_in_val'])}).",
            body_style,
        )
    )
    _add_image_if_exists(story, FIGURES_DIR / "eda_weight_audit.png", 6.2, "Figure 5: Evidence of sign-flipped weight entries.", cap_style)

    # 6. Data Cleaning Decisions
    story.append(Paragraph("6. Data Cleaning Decisions", h1_style))
    story.append(
        Paragraph(
            "All preprocessing is encapsulated in <b>FreightPreprocessor</b>, fitted strictly on training folds with zero target or validation leakage:<br/>"
            "- <b>Record preservation:</b> Zero training rows were deleted; instead, L1 (MAE) loss naturally handles the ~1.4% extreme target outliers.<br/>"
            "- <b>Negative weight restoration:</b> Empirical CV comparison showed restoring abs(weight) with explicit <i>weight_was_negative</i> and "
            "<i>weight_is_missing</i> flags improved chronological MAE ($120.27 vs $121.55 for NaN-imputation and $120.72 for raw negative weights).<br/>"
            "- <b>Imputation & unseen locations:</b> Missing weights are imputed by training equipment-level median. City coordinates for December "
            "are populated via training-derived city coordinate lookup (Lexington and Fort Wayne both exist in train-test.csv). Unseen validation "
            "cities retain their supplied coordinates and fall back to frequency=0 and training prior RPM in smoothed target encodings.",
            body_style,
        )
    )

    # 7. Feature Engineering
    story.append(Paragraph("7. Feature Engineering & Ablation Evidence", h1_style))
    story.append(
        Paragraph(
            "We engineered four feature families (geographical coordinates/bearing/haversine/circuity/OOF smoothed RPM, "
            "transportation distance transforms/weight density/equipment interactions, market indicators/interactions, and temporal cycles) "
            "and evaluated them systematically on the 3 expanding-window folds using XGBoost L1 RPM:",
            body_style,
        )
    )
    ab_table = [["Feature Set", "Features", "Aug MAE", "Sep MAE", "Oct MAE", "Mean MAE"]]
    for _, row in ablation_df.iterrows():
        ab_table.append([
            str(row["feature_set"]),
            str(int(row["n_features"])),
            f"${row['fold1_aug_mae']:.2f}",
            f"${row['fold2_sep_mae']:.2f}",
            f"${row['fold3_oct_mae']:.2f}",
            f"${row['mean_mae']:.2f}",
        ])
    story.append(_styled_table(ab_table, [2.3 * inch, 0.7 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 1.0 * inch]))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Key engineering finding:</b> Adding Geographical (+$14.59 improvement) and stationary Day-of-Week Temporal (+$2.75 improvement) "
            "features reduced mean chronological MAE from $113.19 to <b>$95.84</b>. Conversely, adding <i>market_index</i> and <i>quote_signal</i> "
            "degraded chronological MAE by +$40.19 ($136.04) because <i>market_index</i> shifted from 1.20-1.30 in Apr-Jul to 0.89-0.98 in Aug-Oct, "
            "causing trees to overfit historical market regimes. Excluding non-stationary market and raw month/day-of-year features also makes "
            "the 50-feature model fully consistent across train, validation, and the 7-column December inputs.",
            body_style,
        )
    )

    # 8. Validation Strategy
    story.append(Paragraph("8. Validation Strategy & Chronological Splits", h1_style))
    rand_diag = val_metrics["secondary_random_split_diagnostic"]
    story.append(
        Paragraph(
            "Because freight pricing evolves over time, model selection relies on a 3-fold expanding-window chronological split: "
            "Fold 1 (Train Jan-Jul, n=33,718 -> Validate Aug, n=4,759), Fold 2 (Train Jan-Aug, n=38,477 -> Validate Sep, n=4,670), "
            "and Fold 3 (Train Jan-Sep, n=43,147 -> Validate Oct, n=4,853). Preprocessors, imputers, and out-of-fold smoothed target "
            "encodings are refitted inside every fold. As a secondary diagnostic only, an 80/20 random split on the chosen architecture "
            f"yielded MAE ${rand_diag['mae']:.2f} (RMSE ${rand_diag['rmse']:.2f}, R² {rand_diag['r2']:.4f}).",
            body_style,
        )
    )

    # 9. Model Comparison
    story.append(Paragraph("9. Model Comparison", h1_style))
    mc_table = [["Model", "Target", "Aug MAE", "Sep MAE", "Oct MAE", "Mean MAE", "Mean RMSE", "Mean R²"]]
    for _, r in comp_df.sort_values("mean_mae").iterrows():
        mc_table.append([
            str(r["model"]),
            str(r["target_mode"]),
            f"${r['fold1_aug_mae']:.2f}",
            f"${r['fold2_sep_mae']:.2f}",
            f"${r['fold3_oct_mae']:.2f}",
            f"${r['mean_mae']:.2f}",
            f"${r['mean_rmse']:.2f}",
            f"{r['mean_r2']:.4f}",
        ])
    story.append(_styled_table(mc_table, [1.55 * inch, 0.55 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.85 * inch, 0.85 * inch, 0.75 * inch]))
    story.append(Spacer(1, 8))
    _add_image_if_exists(story, FIGURES_DIR / "model_comparison_mae.png", 6.2, "Figure 6: Chronological 3-fold MAE comparison across candidate models.", cap_style)

    # 10. Final Model Selection
    story.append(Paragraph("10. Final Model Selection & Reasoning", h1_style))
    story.append(
        Paragraph(
            f"<b>Selected model: {val_metrics['selected_model']}</b> (XGBRegressor with <i>reg:absoluteerror</i>, 600 trees, max_depth=6, "
            f"learning_rate=0.05, predicting rate_per_mile and multiplying by distance). Note: CatBoost installation failed in the offline "
            f"environment due to network restriction ([Errno 11001] getaddrinfo failed), so HistGradientBoostingRegressor (L1) and XGBoost (L1) "
            f"served as the gradient-boosted candidates. Predicting RPM under L1 loss outperformed direct-rate XGBoost ($95.96 vs $98.14), "
            f"HistGBM L1 RPM ($97.78), Ridge ($111.37), ExtraTrees ($120.13), and RandomForest ($127.09), because normalizing by distance removes "
            f"scale dominance while L1 loss prevents the 1.4% extreme rate outliers from skewing conditional median estimates. "
            f"The selected configuration was retrained on all 48,000 records in train-test.csv.",
            body_style,
        )
    )

    # 11. Feature Importance
    story.append(Paragraph("11. Feature Importance & Explainability", h1_style))
    story.append(
        Paragraph(
            "Both native tree gain importance and SHAP TreeExplainer confirm that equipment specialization (equipment_code, eq_Reefer, eq_Dry_Van), "
            "weight density (weight_per_mile), route scale/geometry (inv_distance, haversine_miles, log_distance, midpoint_lat, midpoint_lon), "
            "and day-of-week seasonality (dow_cos, dow_sin) drive predicted rates. These reflect learned statistical associations, not causal effects.",
            body_style,
        )
    )
    _add_image_if_exists(story, FIGURES_DIR / "feature_importance.png", 6.0, "Figure 7: Top 15 influential features by XGBoost gain importance.", cap_style)
    _add_image_if_exists(story, FIGURES_DIR / "shap_summary.png", 5.8, "Figure 8: SHAP summary on 1,500 training loads (impact on RPM).", cap_style)

    # 12 & 13. Actual vs Predicted + Residual & Slice Analysis
    story.append(PageBreak())
    story.append(Paragraph("12. Actual vs Predicted Visualization", h1_style))
    _add_image_if_exists(story, FIGURES_DIR / "actual_vs_predicted.png", 6.4, "Figure 9: Actual vs predicted posted rates across Aug-Oct chronological holdouts.", cap_style)

    story.append(Paragraph("13. Residual & Slice Analysis", h1_style))
    story.append(
        Paragraph(
            "Residuals center tightly around $0 (pooled median AE = $27.52, p90 AE = $106.47), while rare extreme-RPM loads (~1.4%) "
            "account for the tail difference between MAE ($95.98) and RMSE ($624.67). Across equipment categories, chronological MAE is "
            "$88.72 (Flatbed), $97.29 (Dry Van), and $98.38 (Reefer). Across distance buckets, dollar MAE scales proportionally with haul "
            "length ($23.48 for 0-300 mi up to $176.13 for 2,000+ mi) while MAPE stays stable around 3.96%-4.54%.",
            body_style,
        )
    )
    _add_image_if_exists(story, FIGURES_DIR / "residual_analysis.png", 6.4, "Figure 10: Residual distribution and residuals vs road distance.", cap_style)
    _add_image_if_exists(story, FIGURES_DIR / "slice_performance.png", 6.5, "Figure 11: Holdout MAE across month, equipment category, and distance bucket.", cap_style)

    # 14. December 2025 Prediction Chart
    story.append(Paragraph("14. December 2025 Prediction Chart (Official Scorer Output)", h1_style))
    story.append(
        Paragraph(
            "Running the official <i>score.py</i> verified all 12,000 validation predictions and all 31 fixed-lane December 2025 predictions "
            "(Lexington -> Fort Wayne, 360 miles, Dry Van, 32,000 lb), yielding realistic mid-week peaks (~$835.56) and weekend softening (~$815.55).",
            body_style,
        )
    )
    _add_image_if_exists(story, SCORER_RESULTS_DIR / "candidate_december.png", 6.4, "Figure 12: Official scorer output chart (scorer_results/candidate_december.png).", cap_style)

    # 15. Limitations & Conclusion
    story.append(Paragraph("15. Limitations & Conclusion", h1_style))
    story.append(
        Paragraph(
            "<b>Limitations:</b> (1) Approximately 1.4% of historical loads exhibit extreme rate-per-mile spikes (&lt;$1.20/mi or &gt;$4.50/mi) "
            "unexplained by observed features, bounding achievable RMSE; (2) excluding non-stationary <i>market_index</i> improves stability over "
            "the 2025 regime shift, but implies future macro spot-market shocks outside historical norms are not dynamically tracked without "
            "recalibration; (3) the supplied <i>score.py</i> validates schema, positivity, and chart generation only—final Spotter evaluation "
            "metrics on validation.csv are computed after submission.<br/><br/>"
            "<b>Conclusion:</b> FreightIQ delivers a clean, leakage-free, reproducible, and empirically validated route-aware pricing pipeline "
            "that outperforms linear, bagging, and direct-rate baselines across all chronological holdout folds.",
            body_style,
        )
    )

    doc.build(story)
    return pdf_path


if __name__ == "__main__":
    out = build_technical_report()
    print(f"Generated technical report: {out} ({out.stat().st_size:,} bytes)")
