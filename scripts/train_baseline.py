"""Baseline classifiers on the Donate-a-Cry cleaned subset.

Evaluation uses GroupKFold by app-instance id (the UUID in the filename),
so recordings from the same installed app never appear in both train and test.
Metrics are balanced accuracy and macro-F1, compared against a majority-class baseline.
"""
import csv
import os
import re

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "results", "features.csv")
OUT = os.path.join(ROOT, "results", "baseline_report.txt")

LABEL_FROM_DIR = re.compile(r"data/cleaned/([^/]+)/")
INSTANCE = re.compile(r"^([0-9A-Fa-f-]{36})")


def load(task):
    X, y, groups = [], [], []
    with open(FEAT) as f:
        for row in csv.DictReader(f):
            label = LABEL_FROM_DIR.search(row["path"]).group(1)
            if task == "binary":
                if label not in ("hungry", "tired"):
                    continue
            feats = [float(v) for k, v in row.items() if k != "path"]
            X.append(feats)
            y.append(label)
            groups.append(INSTANCE.match(os.path.basename(row["path"])).group(1))
    return np.array(X), np.array(y), np.array(groups)


def models():
    return {
        "majority (baseline)": DummyClassifier(strategy="most_frequent"),
        "logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
        "random forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", random_state=0, n_jobs=-1
        ),
    }


def evaluate(task, lines):
    X, y, groups = load(task)
    n_groups = len(set(groups))
    n_splits = min(5, n_groups)
    lines.append(f"\n=== task: {task} | samples={len(y)} | instances={n_groups} | classes={dict(zip(*np.unique(y, return_counts=True)))}")
    gkf = GroupKFold(n_splits=n_splits)
    for name, model in models().items():
        preds = np.empty_like(y)
        for tr, te in gkf.split(X, y, groups):
            m = models()[name]
            m.fit(X[tr], y[tr])
            preds[te] = m.predict(X[te])
        bal = balanced_accuracy_score(y, preds)
        f1 = f1_score(y, preds, average="macro", zero_division=0)
        lines.append(f"{name:22s} balanced_acc={bal:.3f}  macro_f1={f1:.3f}")
    # Detailed report for the strongest candidate.
    m_name = "random forest"
    preds = np.empty_like(y)
    for tr, te in gkf.split(X, y, groups):
        m = models()[m_name]
        m.fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
    lines.append(f"\nPer-class report ({m_name}, out-of-fold):")
    lines.append(classification_report(y, preds, zero_division=0))


def main():
    lines = ["Baseline results (GroupKFold by app instance)."]
    evaluate("binary", lines)
    evaluate("multiclass", lines)
    text = "\n".join(lines)
    with open(OUT, "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
