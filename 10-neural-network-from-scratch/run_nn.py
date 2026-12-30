"""Trains the from-scratch network on breast-cancer and XOR, checks its
backprop gradient numerically, compares against sklearn's MLPClassifier, and
writes every number in this script's stdout to results/.

Run: python3 run_nn.py
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from nn.data import load_breast_cancer_split, xor_dataset
from nn.model import NeuralNetworkScratch, binary_cross_entropy, numerical_gradient_flat

RESULTS_DIR = Path(__file__).parent / "results"


def gradient_check() -> float:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(8, 5))
    y = rng.integers(0, 2, size=8).astype(float)
    model = NeuralNetworkScratch(n_features=5, hidden_size=4, random_state=2)
    analytic = model.analytic_gradient_flat(X, y)
    numeric = numerical_gradient_flat(model, X, y)
    rel_error = float(
        np.linalg.norm(analytic - numeric) / (np.linalg.norm(analytic) + np.linalg.norm(numeric) + 1e-12)
    )
    print(f"Gradient check (8 samples, 5 features, hidden=4): relative error = {rel_error:.2e}")
    return rel_error


def run_xor() -> dict:
    X, y = xor_dataset()
    model = NeuralNetworkScratch(n_features=2, hidden_size=4, lr=0.5, n_iter=3000, random_state=0)
    model.fit(X, y)
    acc = model.score(X, y)

    base_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    base_y = np.array([0.0, 1.0, 1.0, 0.0])
    preds = model.predict(base_X)

    linear = LogisticRegression()
    linear.fit(X, y)
    linear_acc = linear.score(X, y)

    print(f"\nXOR: scratch NN (hidden=4, ReLU) train accuracy = {acc:.4f}")
    print(f"XOR: predictions on the 4 base points = {preds.tolist()} (target {base_y.tolist()})")
    print(f"XOR: plain logistic regression accuracy = {linear_acc:.4f} (no hidden layer, can't separate XOR)")

    with open(RESULTS_DIR / "xor_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x1", "x2", "target", "scratch_nn_pred"])
        for (x1, x2), target, pred in zip(base_X, base_y, preds):
            writer.writerow([x1, x2, target, pred])

    return {"scratch_nn_acc": acc, "logreg_acc": linear_acc}


def run_breast_cancer() -> dict:
    X_train, X_test, y_train, y_test, _ = load_breast_cancer_split()

    t0 = time.perf_counter()
    scratch = NeuralNetworkScratch(n_features=X_train.shape[1], hidden_size=16, lr=0.1, n_iter=3000, random_state=0)
    scratch.fit(X_train, y_train)
    scratch_fit_s = time.perf_counter() - t0
    scratch_train_acc = scratch.score(X_train, y_train)
    scratch_test_acc = scratch.score(X_test, y_test)
    scratch_train_loss = scratch.loss_history_[-1]
    scratch_test_loss = binary_cross_entropy(y_test, scratch.predict_proba(X_test))

    t0 = time.perf_counter()
    sk = MLPClassifier(
        hidden_layer_sizes=(16,),
        activation="relu",
        solver="sgd",
        learning_rate_init=0.1,
        max_iter=3000,
        alpha=0.0,
        random_state=0,
    )
    sk.fit(X_train, y_train)
    sk_fit_s = time.perf_counter() - t0
    sk_train_acc = sk.score(X_train, y_train)
    sk_test_acc = sk.score(X_test, y_test)

    rows = [
        {
            "model": "scratch (NumPy, hand-written backprop)",
            "fit_s": round(scratch_fit_s, 4),
            "train_acc": round(scratch_train_acc, 4),
            "test_acc": round(scratch_test_acc, 4),
            "train_loss": round(scratch_train_loss, 4),
            "test_loss": round(scratch_test_loss, 4),
        },
        {
            "model": "sklearn MLPClassifier",
            "fit_s": round(sk_fit_s, 4),
            "train_acc": round(sk_train_acc, 4),
            "test_acc": round(sk_test_acc, 4),
            "train_loss": "-",
            "test_loss": "-",
        },
    ]

    print(f"\nBreast cancer: {X_train.shape[0]} train rows, {X_test.shape[0]} test rows, "
          f"{X_train.shape[1]} features (standardized on train mean/std).")
    for row in rows:
        print(row)

    with open(RESULTS_DIR / "breast_cancer_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(RESULTS_DIR / "loss_curve.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "train_bce_loss"])
        for i, loss in enumerate(scratch.loss_history_):
            if i % 100 == 0:
                writer.writerow([i, round(loss, 6)])

    return {
        "scratch_test_acc": scratch_test_acc,
        "sk_test_acc": sk_test_acc,
        "scratch_fit_s": scratch_fit_s,
        "sk_fit_s": sk_fit_s,
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rel_error = gradient_check()
    xor_results = run_xor()
    bc_results = run_breast_cancer()

    report_lines = [
        "# Neural network from scratch — run report",
        "",
        f"- Gradient check relative error: {rel_error:.2e}",
        f"- XOR train accuracy (scratch NN): {xor_results['scratch_nn_acc']:.4f}",
        f"- XOR train accuracy (plain logistic regression): {xor_results['logreg_acc']:.4f}",
        f"- Breast cancer test accuracy (scratch NN): {bc_results['scratch_test_acc']:.4f}",
        f"- Breast cancer test accuracy (sklearn MLPClassifier): {bc_results['sk_test_acc']:.4f}",
        f"- Fit time, scratch vs sklearn: {bc_results['scratch_fit_s']:.4f}s vs {bc_results['sk_fit_s']:.4f}s",
    ]
    (RESULTS_DIR / "nn_report.md").write_text("\n".join(report_lines) + "\n")
    print("\nWrote results/breast_cancer_comparison.csv, results/xor_results.csv, "
          "results/loss_curve.csv, results/nn_report.md")


if __name__ == "__main__":
    main()
