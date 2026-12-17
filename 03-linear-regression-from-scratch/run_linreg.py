"""Trains three linear regressors on the diabetes dataset and compares them.

    1. LinearRegressionScratch(method="normal_equation")  — closed form
    2. LinearRegressionScratch(method="gradient_descent")  — batch GD
    3. sklearn.linear_model.LinearRegression               — reference

Prints a comparison table and writes it to results/, together with the
gradient-descent loss curve and the per-feature coefficients of all three
models side by side.
"""
from __future__ import annotations

import os
import time

import numpy as np
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from linreg.data import load_diabetes_split
from linreg.model import LinearRegressionScratch, mean_squared_error

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def run():
    os.makedirs(RESULTS, exist_ok=True)
    X_train, X_test, y_train, y_test, feature_names = load_diabetes_split(test_size=0.2, seed=0)

    models = {}

    t0 = time.perf_counter()
    normal_eq = LinearRegressionScratch(method="normal_equation").fit(X_train, y_train)
    models["scratch (normal equation)"] = (normal_eq, time.perf_counter() - t0)

    t0 = time.perf_counter()
    grad_desc = LinearRegressionScratch(method="gradient_descent", lr=0.1, n_iter=5000).fit(X_train, y_train)
    models["scratch (gradient descent)"] = (grad_desc, time.perf_counter() - t0)

    t0 = time.perf_counter()
    sk = SklearnLinearRegression().fit(X_train, y_train)
    models["sklearn LinearRegression"] = (sk, time.perf_counter() - t0)

    rows = []
    for name, (model, fit_seconds) in models.items():
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        rows.append(
            {
                "model": name,
                "fit_seconds": fit_seconds,
                "train_mse": mean_squared_error(y_train, train_pred),
                "test_mse": mean_squared_error(y_test, test_pred),
                "train_r2": model.score(X_train, y_train) if hasattr(model, "score") else r2(y_train, train_pred),
                "test_r2": model.score(X_test, y_test) if hasattr(model, "score") else r2(y_test, test_pred),
            }
        )

    print(f"diabetes dataset: {X_train.shape[0]} train rows, {X_test.shape[0]} test rows, "
          f"{X_train.shape[1]} features\n")
    print(f"{'model':<28} {'fit (s)':>9} {'train MSE':>11} {'test MSE':>10} {'train R2':>10} {'test R2':>9}")
    for r in rows:
        print(f"{r['model']:<28} {r['fit_seconds']:>9.4f} {r['train_mse']:>11.2f} {r['test_mse']:>10.2f} "
              f"{r['train_r2']:>10.4f} {r['test_r2']:>9.4f}")

    # Coefficient agreement between the from-scratch normal equation and sklearn —
    # both solve the same closed-form problem, so they should match almost exactly.
    coef_diff = np.abs(normal_eq.coef_ - sk.coef_)
    intercept_diff = abs(normal_eq.intercept_ - sk.intercept_)
    max_coef_diff = float(coef_diff.max())
    print(f"\nnormal equation vs sklearn: max |coef diff| = {max_coef_diff:.2e}, "
          f"intercept diff = {intercept_diff:.2e}")

    # Gradient descent vs the closed-form solution it's approximating.
    gd_vs_normal_coef_diff = float(np.abs(grad_desc.coef_ - normal_eq.coef_).max())
    print(f"gradient descent vs normal equation: max |coef diff| = {gd_vs_normal_coef_diff:.4f} "
          f"(after {grad_desc.n_iter} iterations, lr={grad_desc.lr})")

    write_report(rows, feature_names, normal_eq, grad_desc, sk, max_coef_diff, intercept_diff,
                  gd_vs_normal_coef_diff)
    write_loss_curve(grad_desc.loss_history_)
    return rows


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def write_report(rows, feature_names, normal_eq, grad_desc, sk, max_coef_diff, intercept_diff,
                  gd_vs_normal_coef_diff):
    lines = ["# Linear regression from scratch vs. sklearn — diabetes dataset\n"]
    lines.append("| model | fit (s) | train MSE | test MSE | train R² | test R² |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['fit_seconds']:.4f} | {r['train_mse']:.2f} | {r['test_mse']:.2f} | "
            f"{r['train_r2']:.4f} | {r['test_r2']:.4f} |"
        )
    lines.append("")
    lines.append(f"Normal equation vs. sklearn: max |coefficient diff| = {max_coef_diff:.2e}, "
                  f"intercept diff = {intercept_diff:.2e}.")
    lines.append(f"Gradient descent vs. normal equation (same data, {grad_desc.n_iter} iterations, "
                  f"lr={grad_desc.lr}): max |coefficient diff| = {gd_vs_normal_coef_diff:.4f}.")
    lines.append("")
    lines.append("## Coefficients (standardized features)\n")
    lines.append("| feature | normal equation | gradient descent | sklearn |")
    lines.append("|---|---|---|---|")
    for i, name in enumerate(feature_names):
        lines.append(
            f"| {name} | {normal_eq.coef_[i]:.3f} | {grad_desc.coef_[i]:.3f} | {sk.coef_[i]:.3f} |"
        )
    lines.append(f"| **intercept** | {normal_eq.intercept_:.3f} | {grad_desc.intercept_:.3f} | {sk.intercept_:.3f} |")

    with open(os.path.join(RESULTS, "linreg_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    with open(os.path.join(RESULTS, "comparison.csv"), "w") as f:
        f.write("model,fit_seconds,train_mse,test_mse,train_r2,test_r2\n")
        for r in rows:
            f.write(f"{r['model']},{r['fit_seconds']:.6f},{r['train_mse']:.4f},{r['test_mse']:.4f},"
                    f"{r['train_r2']:.6f},{r['test_r2']:.6f}\n")


def write_loss_curve(loss_history):
    with open(os.path.join(RESULTS, "gd_loss_curve.csv"), "w") as f:
        f.write("iteration,mse\n")
        for i, loss in enumerate(loss_history):
            if i % 50 == 0 or i == len(loss_history) - 1:
                f.write(f"{i},{loss:.6f}\n")


if __name__ == "__main__":
    run()
