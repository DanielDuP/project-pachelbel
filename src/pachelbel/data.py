"""Dataset split (scikit-learn 8x8 digits 0..6) and digital classifier baselines."""

from typing import NamedTuple
import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


class Split(NamedTuple):
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def load_digit_split(seed: int = 1, digits: int = 7, holdout: int = 270) -> Split:
    """Load stratified 8x8 digit split normalized to [0, 1] and filtered to 0..digits-1 (884 / 190 / 190)."""
    raw = load_digits()
    x = raw.data / 16.0
    y = raw.target
    x_rest, x_test, y_rest, y_test = train_test_split(x, y, test_size=holdout, stratify=y, random_state=seed)
    x_train, x_val, y_train, y_val = train_test_split(x_rest, y_rest, test_size=holdout, stratify=y_rest, random_state=seed + 1)
    m_tr, m_va, m_te = y_train < digits, y_val < digits, y_test < digits
    return Split(x_train[m_tr], y_train[m_tr], x_val[m_va], y_val[m_va], x_test[m_te], y_test[m_te])


def run_baselines(seed: int = 1) -> list[dict]:
    """Train and evaluate standard scikit-learn classifiers on the identical 7-digit split."""
    data = load_digit_split(seed=seed)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        models = [
            ("Tiny MLP (3 hidden units)", MLPClassifier(hidden_layer_sizes=(3,), max_iter=1000, random_state=seed)),
            ("Logistic regression", LogisticRegression(max_iter=1000, random_state=seed)),
            ("MLP (64 hidden units)", MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=seed)),
            ("RBF SVM", SVC(kernel="rbf", random_state=seed)),
        ]
        for label, clf in models:
            clf.fit(data.x_train, data.y_train)
            pred = clf.predict(data.x_test)
            right = int((pred == data.y_test).sum())
            total = len(data.y_test)
            if hasattr(clf, "coefs_"):
                params: int | None = int(sum(c.size for c in clf.coefs_) + sum(b.size for b in clf.intercepts_))
            elif hasattr(clf, "coef_"):
                params = int(clf.coef_.size + clf.intercept_.size)
            else:
                params = None
            rows.append({"model": label, "parameters": params, "test_right": right, "test_total": total, "test_accuracy": round(right / total, 4)})
            p_str = f"{params:>5d}" if params is not None else "    -"
            print(f"  {label:28s} | params={p_str} | test={right}/{total} ({100.0 * right / total:.1f}%)")
    return rows
