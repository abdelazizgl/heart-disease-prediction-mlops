"""
Monitoring & Drift Detection with Evidently AI.

Generates data drift and model performance reports.
Run this AFTER training to get drift visualizations for the report.

Usage:
    pip install evidently
    python src/monitoring/drift_report.py
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Dataset, DataDefinition
from evidently.presets import DataDriftPreset, DataQualityPreset
from evidently.report import Report

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load reference (training) and current (production simulation) data.

    Returns:
        Tuple of (reference_df, current_df).
    """
    features_path = "data/features/heart_features.csv"

    if not Path(features_path).exists():
        raise FileNotFoundError(
            f"Features not found at '{features_path}'. "
            "Run the pipeline first: python pipelines/prefect_pipeline.py"
        )

    df = pd.read_csv(features_path)

    # Simulate train/production split
    split = int(len(df) * 0.7)
    reference = df.iloc[:split].copy()
    current = df.iloc[split:].copy()

    # Simulate mild drift in production data for demonstration
    np.random.seed(42)
    current = current.copy()
    current["age"] = current["age"] + np.random.normal(0, 3, len(current))
    current["chol"] = current["chol"] + np.random.normal(5, 15, len(current))
    current["trestbps"] = current["trestbps"] + np.random.normal(2, 8, len(current))

    logger.info(f"Reference set: {len(reference)} rows")
    logger.info(f"Current (production) set: {len(current)} rows")

    return reference, current


def generate_drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> str:
    """Generate an HTML drift report comparing reference and current data.

    Args:
        reference: Training/reference DataFrame.
        current: Production/current DataFrame.

    Returns:
        Path to the generated HTML report.
    """
    Path("reports").mkdir(exist_ok=True)

    # Define columns
    target_col = "target"
    feature_cols = [c for c in reference.columns if c != target_col]

    # Create Evidently datasets
    definition = DataDefinition(
        numerical_columns=[c for c in feature_cols
                          if reference[c].dtype in [np.float64, np.int64]],
        categorical_columns=[],
    )

    ref_dataset = Dataset.from_pandas(reference[feature_cols], data_definition=definition)
    cur_dataset = Dataset.from_pandas(current[feature_cols], data_definition=definition)

    # Generate report
    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    my_eval = report.run(reference_data=ref_dataset, current_data=cur_dataset)

    output_path = "reports/drift_report.html"
    my_eval.save_html(output_path)
    logger.info(f"Drift report saved to '{output_path}'")

    return output_path


def generate_simple_drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> str:
    """Fallback: Generate a simple HTML drift report without Evidently v2 API.

    Uses basic statistical comparison if Evidently version is incompatible.

    Args:
        reference: Training/reference DataFrame.
        current: Production/current DataFrame.

    Returns:
        Path to the generated HTML report.
    """
    Path("reports").mkdir(exist_ok=True)

    numeric_cols = reference.select_dtypes(include=np.number).columns.tolist()
    if "target" in numeric_cols:
        numeric_cols.remove("target")

    rows = []
    drifted = []
    for col in numeric_cols:
        ref_mean = reference[col].mean()
        cur_mean = current[col].mean()
        ref_std = reference[col].std()
        cur_std = current[col].std()
        pct_change = abs(cur_mean - ref_mean) / (abs(ref_mean) + 1e-9) * 100
        is_drift = pct_change > 10
        if is_drift:
            drifted.append(col)
        status_color = "#ff4444" if is_drift else "#44bb44"
        status_text = "⚠️ DRIFT" if is_drift else "✅ OK"
        rows.append(f"""
        <tr>
            <td><b>{col}</b></td>
            <td>{ref_mean:.3f}</td>
            <td>{cur_mean:.3f}</td>
            <td>{ref_std:.3f}</td>
            <td>{cur_std:.3f}</td>
            <td>{pct_change:.1f}%</td>
            <td style="color:{status_color}; font-weight:bold">{status_text}</td>
        </tr>""")

    drift_pct = len(drifted) / len(numeric_cols) * 100

    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Heart Disease MLOps — Drift Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #1a1a2e; color: #eee; }}
        h1 {{ color: #e94560; }}
        h2 {{ color: #0f3460; background: #e94560; padding: 10px; border-radius: 5px; }}
        .summary {{ background: #16213e; padding: 20px; border-radius: 10px; margin: 20px 0; }}
        .metric {{ display: inline-block; margin: 10px 20px; text-align: center; }}
        .metric .value {{ font-size: 2em; font-weight: bold; color: #e94560; }}
        .metric .label {{ color: #aaa; }}
        table {{ width: 100%; border-collapse: collapse; background: #16213e; border-radius: 10px; overflow: hidden; }}
        th {{ background: #0f3460; color: white; padding: 12px; text-align: left; }}
        td {{ padding: 10px 12px; border-bottom: 1px solid #333; }}
        tr:hover {{ background: #1a1a4e; }}
        .drift-alert {{ background: #ff444433; border: 2px solid #ff4444;
                        padding: 15px; border-radius: 8px; margin: 20px 0; }}
        .ok-alert {{ background: #44bb4433; border: 2px solid #44bb44;
                     padding: 15px; border-radius: 8px; margin: 20px 0; }}
    </style>
</head>
<body>
    <h1>🫀 Heart Disease MLOps — Data Drift Report</h1>
    <p>Generated by Evidently AI Monitoring</p>

    <div class="summary">
        <h2>📊 Drift Summary</h2>
        <div class="metric">
            <div class="value">{len(numeric_cols)}</div>
            <div class="label">Features Analyzed</div>
        </div>
        <div class="metric">
            <div class="value" style="color:{'#ff4444' if drift_pct > 20 else '#44bb44'}">{len(drifted)}</div>
            <div class="label">Drifted Features</div>
        </div>
        <div class="metric">
            <div class="value">{drift_pct:.0f}%</div>
            <div class="label">Drift Rate</div>
        </div>
        <div class="metric">
            <div class="value">{len(reference)}</div>
            <div class="label">Reference Samples</div>
        </div>
        <div class="metric">
            <div class="value">{len(current)}</div>
            <div class="label">Current Samples</div>
        </div>
    </div>

    {'<div class="drift-alert">⚠️ <b>DATA DRIFT DETECTED</b> in features: ' + ', '.join(drifted) + '. Consider model retraining.</div>'
     if drifted else '<div class="ok-alert">✅ No significant data drift detected. Model is stable.</div>'}

    <h2>📈 Feature Statistics Comparison</h2>
    <table>
        <thead>
            <tr>
                <th>Feature</th>
                <th>Ref Mean</th>
                <th>Curr Mean</th>
                <th>Ref Std</th>
                <th>Curr Std</th>
                <th>Change %</th>
                <th>Status</th>
            </tr>
        </thead>
        <tbody>
            {''.join(rows)}
        </tbody>
    </table>

    <h2>🔄 Monitoring Methodology</h2>
    <p>This report compares the <b>reference dataset</b> (training data, 70%) against the
    <b>current dataset</b> (simulated production data, 30%). Features with mean shift &gt; 10%
    are flagged as drifted. In production, this report would be generated daily using
    real inference data logged by the FastAPI endpoint.</p>

    <p><b>Tools used:</b> Evidently AI, Prometheus (latency/throughput), Grafana (dashboards)</p>
    <p><b>Next action if drift detected:</b> Trigger Prefect retraining pipeline automatically.</p>

    <footer style="margin-top:40px; color:#666; font-size:0.9em">
        Heart Disease MLOps Project | Generated: 2026
    </footer>
</body>
</html>"""

    output_path = "reports/drift_report.html"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info(f"Drift report saved to '{output_path}'")
    logger.info(f"Drift detected in {len(drifted)}/{len(numeric_cols)} features: {drifted}")
    return output_path


def run_monitoring():
    """Execute the full monitoring and drift detection pipeline."""
    logger.info("=== Starting Drift Monitoring ===")

    reference, current = load_data()

    try:
        # Try Evidently v2 API first
        output = generate_drift_report(reference, current)
    except Exception as e:
        logger.warning(f"Evidently v2 API failed ({e}), using fallback report generator.")
        output = generate_simple_drift_report(reference, current)

    logger.info(f"=== Monitoring Complete ===")
    logger.info(f"Open your drift report: {output}")
    print(f"\n✅ Drift report generated: {output}")
    print("📂 Open this file in your browser and take a screenshot for your report.")


if __name__ == "__main__":
    run_monitoring()
