from src.data_processing import train_test_split, add_features
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    recall_score,
    precision_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
)
import matplotlib.pyplot as plt
import pandas as pd


FEATURES = [
    "avg_hr",
    "avg_sbp",
    "avg_dbp",
    "avg_temp",
    "std_hr",
    "std_sbp",
    "std_dbp",
    "std_temp",
    "high_bp",
    "recent_high_bp",
    "high_MAP",
    "low_MAP",
]
TARGET = "will_readmit"


def cv_score(clf, X, y, groups):
    kf = GroupKFold(n_splits=5, shuffle=True, random_state=2025)
    scores = []
    cv_splits = kf.split(X, y, groups=groups)
    for train_idx, vld_idx in cv_splits:
        clf.fit(X.values[train_idx], y.values[train_idx])
        scores.append(
            roc_auc_score(
                y.values[vld_idx], clf.predict_proba(X.values[vld_idx])[:, -1]
            )
        )
    return sum(scores) / len(scores)


def determine_threshold(y_true, y_scores):
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    recall += 1e-10
    precision += 1e-10

    f1 = 2 * precision * recall / (precision + recall)
    f1 = f1[:-1]
    # Plot the Precision-Recall Curve
    plt.figure()
    plt.plot(thresholds, f1)
    plt.xlabel("threshold")
    plt.ylabel("f1")
    plt.title("threshold-f1 curve")
    plt.show()
    return thresholds[f1.argmax()]


def main():
    visits = pd.read_csv("data/visits.csv").drop(columns=["first_name", "last_name"])

    # prepare training/validation/test set
    train, test = train_test_split(visits)
    train, validation = train_test_split(train)
    train, validation, test = (
        add_features(train),
        add_features(validation),
        add_features(test),
    )
    train, validation, test = (
        train.dropna().reset_index(drop=True),
        validation.dropna().reset_index(drop=True),
        test.dropna().reset_index(drop=True),
    )
    X_train, y_train = train[FEATURES], train[TARGET]
    X_vld, y_vld = validation[FEATURES], validation[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    clf = LogisticRegression(
        penalty="l1", solver="liblinear", max_iter=1000, random_state=2025
    )

    # cross validation to get initial idea on model performance
    print(
        f"CV scores: {cv_score(clf, X_train, y_train, groups=train['patient_id']):.2f}"
    )

    # train the model
    clf.fit(X_train, y_train)
    print(
        f"selected features: {[X_train.columns[_] for _, coef in enumerate(clf.coef_[0]) if coef != 0]}"
    )

    # determine probability threshold
    vld_proba = clf.predict_proba(X_vld)[:, -1]
    threshold = determine_threshold(y_vld, vld_proba)
    print(f"predict_proba threshold: {threshold:.2f}")
    print(
        f"Validation Recall: {recall_score(y_vld, vld_proba > threshold):.2f} Precision: {precision_score(y_vld, vld_proba > threshold):.2f}"
    )

    # Evaluate on the test set
    test_proba = clf.predict_proba(X_test)[:, -1]
    print(
        f"Test Recall: {recall_score(y_test, test_proba > threshold):.2f}; Precision: {precision_score(y_test, test_proba > threshold):.2f}"
    )


if __name__ == "__main__":
    main()
