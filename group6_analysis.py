"""
ENHANCE Summer School in Data Literacy -- Assignment 1
Group 6 "The Outliers"  ->  classifiers: SVM (kernel="linear") and NN (MLP)
=========================================================================
Two datasets analysed with our two classifiers:
    breast-cancer.csv      (header row; class column = 'class')
    agaricus-lepiota.data  (NO header; class column = column 0, e/p)

For every (dataset, classifier) pair we report the five required results:
    confusion matrix, accuracy, error, sensitivity, specificity
plus 5-fold cross-validation (accuracy & recall), as in the course nbtest example.

Saved figures:
    figs/cm_grid.png        confusion matrices (datasets x our 2 classifiers)
    figs/metrics_compare.png  SVM-linear vs NN, both datasets

Encoding note
-------------
Every column is label-encoded (classifiers cannot use string data) -- exactly
the loop from nbtest. After alphabetical encoding, class label 1 = the class we
want to detect:
    breast-cancer -> recurrence-events   (positive)
    mushroom      -> 'p' = poisonous      (positive)
so  sensitivity = share of true positives caught (recurrence / poisonous)
    specificity = share of true negatives caught (no-recurrence / edible)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sklearn.preprocessing
import sklearn.model_selection
import sklearn.metrics
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

RANDOM_STATE = 42      # fixed -> reproducible numbers to quote on the slides
TEST_SIZE = 0.2
CV_FOLDS = 5

# --------------------------------------------------------------------------
# Datasets: the two files differ in whether they carry a header row.
# --------------------------------------------------------------------------
DATASETS = {
    "breast-cancer": {
        "path": "breast-cancer.csv",
        "header": "infer",            # has a header row
        "neg_label": "no-recurrence", # encoded 0
        "pos_label": "recurrence",    # encoded 1
    },
    "mushroom": {
        "path": "agaricus-lepiota.data",
        "header": None,               # NO header row
        "neg_label": "edible",        # encoded 0  ('e')
        "pos_label": "poisonous",     # encoded 1  ('p')
    },
}

# --------------------------------------------------------------------------
# Group 6's two classifiers (exact configs from the brief)
# --------------------------------------------------------------------------
def make_classifiers():
    return {
        "SVM (linear)": SVC(kernel="linear", C=0.02),
        "NN":           MLPClassifier(alpha=1, max_iter=1000, random_state=RANDOM_STATE),
    }

# --------------------------------------------------------------------------
# Load + label-encode every column (kept in the nbtest style)
# --------------------------------------------------------------------------
def load_encoded(path, header):
    df = pd.read_csv(path, header=header)
    encoders = {}
    data = np.zeros(df.shape, dtype=int)
    for col in df.columns:
        encoders[col] = sklearn.preprocessing.LabelEncoder()
        idx = df.columns.get_loc(col)
        data[:, idx] = encoders[col].fit_transform(df[col].astype(str))
    y = data[:, 0]    # first column  = class
    X = data[:, 1:]   # remaining columns = features
    return X, y, df

# --------------------------------------------------------------------------
# The five required results from a single train/test split
# --------------------------------------------------------------------------
def evaluate(clf, X_train, X_test, y_train, y_test):
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    cm = sklearn.metrics.confusion_matrix(y_test, y_pred, labels=[0, 1])
    TN, FP, FN, TP = cm.ravel()
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    return {
        "cm": cm,
        "accuracy": accuracy,
        "error": 1 - accuracy,
        "sensitivity": TP / (TP + FN) if (TP + FN) else float("nan"),
        "specificity": TN / (TN + FP) if (TN + FP) else float("nan"),
    }

# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_cm_grid(results, outpath):
    datasets = list(results.keys())
    clfs = list(next(iter(results.values())).keys())
    fig, axes = plt.subplots(len(datasets), len(clfs), figsize=(3.6 * len(clfs), 3.4 * len(datasets)))
    axes = np.atleast_2d(axes)
    for r, ds in enumerate(datasets):
        labels = [results[ds][clfs[0]]["neg"], results[ds][clfs[0]]["pos"]]
        for c, clf in enumerate(clfs):
            ax = axes[r, c]
            res = results[ds][clf]
            cm = res["cm"]
            ax.imshow(cm, cmap="Blues")
            ax.set_title(f"{ds} -- {clf}\nacc={res['accuracy']:.3f}", fontsize=10)
            ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=8)
            ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=8, rotation=90, va="center")
            ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("actual", fontsize=8)
            vmax = cm.max()
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                            fontweight="bold", color="white" if cm[i, j] > vmax * 0.5 else "black")
    fig.suptitle("Group 6 -- Confusion matrices (SVM linear vs NN)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath, dpi=130, bbox_inches="tight")
    plt.close(fig)

def plot_metrics_compare(results, outpath):
    datasets = list(results.keys())
    clfs = list(next(iter(results.values())).keys())
    metrics = ["accuracy", "sensitivity", "specificity"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.6))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, datasets):
        x = np.arange(len(metrics)); w = 0.36
        for k, clf in enumerate(clfs):
            vals = [results[ds][clf][m] for m in metrics]
            bars = ax.bar(x + (k - 0.5) * w, vals, w, label=clf)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1.1); ax.set_title(ds, fontweight="bold")
        ax.grid(axis="y", alpha=0.3); ax.legend()
    fig.suptitle("Group 6 -- SVM (linear) vs NN", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(outpath, dpi=130, bbox_inches="tight")
    plt.close(fig)

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    import os
    os.makedirs("figs", exist_ok=True)
    all_results = {}

    for ds_name, cfg in DATASETS.items():
        print("=" * 74)
        print(f"DATASET: {ds_name}")
        print("=" * 74)
        X, y, df = load_encoded(cfg["path"], cfg["header"])
        print(f"shape: {df.shape[0]} rows x {df.shape[1]} cols "
              f"| encoded class balance: {dict(pd.Series(y).value_counts().sort_index())}")
        print(f"  0 = {cfg['neg_label']}   |   1 = {cfg['pos_label']}\n")

        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

        all_results[ds_name] = {}
        for clf_name, clf in make_classifiers().items():
            res = evaluate(clf, X_train, X_test, y_train, y_test)
            res["neg"], res["pos"] = cfg["neg_label"], cfg["pos_label"]

            # 5-fold cross-validation (same idea as the nbtest example)
            cv_acc = sklearn.model_selection.cross_val_score(
                make_classifiers()[clf_name], X, y, cv=CV_FOLDS, scoring="accuracy")
            cv_rec = sklearn.model_selection.cross_val_score(
                make_classifiers()[clf_name], X, y, cv=CV_FOLDS, scoring="recall")

            all_results[ds_name][clf_name] = res
            tn, fp, fn, tp = res["cm"].ravel()
            print(f"-- {clf_name}")
            print(f"   confusion matrix (rows=actual, cols=predicted):")
            print(f"        pred:{cfg['neg_label']:>14} {cfg['pos_label']:>12}")
            print(f"   {cfg['neg_label']:>12} {tn:>14} {fp:>12}")
            print(f"   {cfg['pos_label']:>12} {fn:>14} {tp:>12}")
            print(f"   accuracy={res['accuracy']:.3f}  error={res['error']:.3f}  "
                  f"sensitivity={res['sensitivity']:.3f}  specificity={res['specificity']:.3f}")
            print(f"   5-fold CV accuracy: {cv_acc.mean():.3f} +/- {cv_acc.std():.3f}  "
                  f"| CV recall: {cv_rec.mean():.3f} +/- {cv_rec.std():.3f}\n")

    plot_cm_grid(all_results, "figs/cm_grid.png")
    plot_metrics_compare(all_results, "figs/metrics_compare.png")
    print("saved: figs/cm_grid.png , figs/metrics_compare.png")

if __name__ == "__main__":
    main()
