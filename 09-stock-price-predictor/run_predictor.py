"""Train a naive baseline + three regressors to predict AAPL's next-day close.

Run: python3 run_predictor.py
Writes results/metrics.csv and results/predictor_report.md with every number
printed below.

This is not a trading tool. It predicts a number; it says nothing about
whether that number is tradeable after fees, slippage, or the fact that
markets price in information a backward-looking model never sees.
"""

import os

import pandas as pd

from stock_predictor.data import build_features, chronological_split, load_stock_data
from stock_predictor.models import MODELS, evaluate, fit_and_scale, naive_predict

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

LINEAR_MODELS = {"linear_regression", "ridge"}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = load_stock_data()
    print(f"Loaded {len(df)} rows from data/aapl.csv ({df['date'].min().date()} to {df['date'].max().date()})")

    X, y, dates = build_features(df)
    print(f"After lag/rolling features: {len(X)} rows, {X.shape[1]} features")

    X_train, X_test, y_train, y_test, dates_train, dates_test = chronological_split(X, y, dates, test_size=0.2)
    print(f"Train: {len(X_train)} rows ({dates_train.min().date()} to {dates_train.max().date()})")
    print(f"Test:  {len(X_test)} rows ({dates_test.min().date()} to {dates_test.max().date()})")

    X_train_scaled, X_test_scaled = fit_and_scale(X_train, X_test)

    rows = []

    naive_pred = naive_predict(X_test)
    naive_metrics = evaluate(y_test, naive_pred)
    rows.append({"model": "naive_tomorrow_is_today", **naive_metrics})
    print(f"\nnaive_tomorrow_is_today  MAE={naive_metrics['mae']:.4f}  RMSE={naive_metrics['rmse']:.4f}  R2={naive_metrics['r2']:.4f}")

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
        print(f"{name:24s} MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  R2={metrics['r2']:.4f}")

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"), index=False)

    rf = fitted["random_forest"]
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print(f"\nRandom-forest feature importances:\n{importances}")
    importances.to_csv(os.path.join(RESULTS_DIR, "feature_importances.csv"), header=["importance"])

    def to_md_table(df_in: pd.DataFrame) -> str:
        header = "| " + " | ".join(df_in.columns) + " |"
        sep = "|" + "|".join(["---"] * len(df_in.columns)) + "|"
        body = "\n".join(
            "| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in df_in.itertuples(index=False)
        )
        return "\n".join([header, sep, body])

    with open(os.path.join(RESULTS_DIR, "predictor_report.md"), "w") as f:
        f.write("# Stock Price Predictor — results\n\n")
        f.write(
            f"Rows: {len(df)} · After features: {len(X)} · Train: {len(X_train)} · "
            f"Test: {len(X_test)} · Features: {X.shape[1]}\n\n"
        )
        f.write(f"Test period: {dates_test.min().date()} to {dates_test.max().date()}\n\n")
        f.write("## Metrics (test set, next-day AAPL close, USD)\n\n")
        f.write(to_md_table(metrics_df))
        f.write("\n\n## Random-forest feature importances\n\n")
        f.write(to_md_table(importances.rename("importance").reset_index().rename(columns={"index": "feature"})))
        f.write("\n")

    print("\nWrote results/metrics.csv, results/feature_importances.csv, results/predictor_report.md")


if __name__ == "__main__":
    main()
