"""Train a baseline + three regressors on California Housing Prices and report metrics.

Run: python3 run_predictor.py
Writes results/metrics.csv and results/predictor_report.md with every number
printed below.
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

from housing_predictor.data import build_features, load_housing_data
from housing_predictor.models import MODELS, baseline_predict, evaluate, fit_and_scale

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

LINEAR_MODELS = {"linear_regression", "ridge"}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = load_housing_data()
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns from data/housing.csv")
    print(f"Missing values before cleaning:\n{df.isna().sum()[df.isna().sum() > 0]}")

    X, y = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\nTrain: {len(X_train)} rows · Test: {len(X_test)} rows · {X.shape[1]} features")

    X_train_scaled, X_test_scaled = fit_and_scale(X_train, X_test)

    rows = []

    baseline_pred = baseline_predict(y_train, len(y_test))
    baseline_metrics = evaluate(y_test, baseline_pred)
    rows.append({"model": "baseline_mean", **baseline_metrics})
    print(f"\nbaseline_mean  MAE={baseline_metrics['mae']:.0f}  RMSE={baseline_metrics['rmse']:.0f}  R2={baseline_metrics['r2']:.3f}")

    fitted = {}
    for name, make_model in MODELS.items():
        model = make_model()
        if name in LINEAR_MODELS:
            model.fit(X_train_scaled, y_train)
            pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
        fitted[name] = model
        metrics = evaluate(y_test, pred)
        rows.append({"model": name, **metrics})
        print(f"{name:18s} MAE={metrics['mae']:.0f}  RMSE={metrics['rmse']:.0f}  R2={metrics['r2']:.3f}")

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"), index=False)

    rf = fitted["random_forest"]
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    top5 = importances.head(5)
    print(f"\nTop 5 random-forest feature importances:\n{top5}")
    importances.to_csv(os.path.join(RESULTS_DIR, "feature_importances.csv"), header=["importance"])

    def to_md_table(df_in: pd.DataFrame) -> str:
        header = "| " + " | ".join(df_in.columns) + " |"
        sep = "|" + "|".join(["---"] * len(df_in.columns)) + "|"
        body = "\n".join(
            "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in df_in.itertuples(index=False)
        )
        return "\n".join([header, sep, body])

    with open(os.path.join(RESULTS_DIR, "predictor_report.md"), "w") as f:
        f.write("# Housing Price Predictor — results\n\n")
        f.write(f"Rows: {len(df)} · Train: {len(X_train)} · Test: {len(X_test)} · Features: {X.shape[1]}\n\n")
        f.write("## Metrics (test set)\n\n")
        f.write(to_md_table(metrics_df))
        f.write("\n\n## Top 5 random-forest feature importances\n\n")
        f.write(to_md_table(top5.rename("importance").reset_index().rename(columns={"index": "feature"})))
        f.write("\n")

    print(f"\nWrote results/metrics.csv, results/feature_importances.csv, results/predictor_report.md")


if __name__ == "__main__":
    main()
