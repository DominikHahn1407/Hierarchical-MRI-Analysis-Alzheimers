import cupy as cp

from cuml.ensemble import ExtraTreesClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score


def train_late_fusion_classifier(
    X_train,
    y_train,
    classifier_name="extra_trees",
    pca_dim=32,
):
    """
    GPU-based late-fusion classifier.

    Uses:
    - cuML ExtraTreesClassifier for extra_trees
    - XGBoost GPU for gradient_boosting_1 and gradient_boosting_2
    """

    # Move data to GPU
    X_train_gpu = cp.asarray(X_train)
    y_train_gpu = cp.asarray(y_train)

    if classifier_name == "extra_trees":
        clf = ExtraTreesClassifier(
            n_estimators=800,
            max_depth=11,
            min_samples_leaf=1,
            min_samples_split=12,
            random_state=42,
        )

        clf.fit(X_train_gpu, y_train_gpu)

    elif classifier_name == "gradient_boosting_1":
        clf = XGBClassifier(
            n_estimators=500,
            learning_rate=0.15782889293598612,
            max_depth=5,
            min_child_weight=2,
            subsample=0.8508789556977362,
            tree_method="hist",
            device="cuda",
            random_state=42,
            eval_metric="logloss",
        )

        clf.fit(X_train_gpu, y_train_gpu)

    elif classifier_name == "gradient_boosting_2":
        clf = XGBClassifier(
            n_estimators=350,
            learning_rate=0.13005480977062037,
            max_depth=5,
            min_child_weight=7,
            subsample=0.9984866053715675,
            tree_method="hist",
            device="cuda",
            random_state=42,
            eval_metric="logloss",
        )

        clf.fit(X_train_gpu, y_train_gpu)

    else:
        raise ValueError(f"Unknown classifier_name: {classifier_name}")

    return clf


def evaluate_late_fusion_classifier(clf, X_val, y_val):
    """
    Evaluate GPU classifier.

    Predictions may come back as CuPy arrays, cuML arrays, or NumPy arrays,
    so we safely convert everything to NumPy before using sklearn metrics.
    """

    X_val_gpu = cp.asarray(X_val)

    y_pred = clf.predict(X_val_gpu)

    # Convert predictions to NumPy for sklearn metrics
    if hasattr(y_pred, "get"):
        y_pred = y_pred.get()
    else:
        y_pred = cp.asnumpy(y_pred)

    # Convert y_val to NumPy if needed
    if hasattr(y_val, "get"):
        y_val_cpu = y_val.get()
    else:
        y_val_cpu = cp.asnumpy(cp.asarray(y_val))

    acc = accuracy_score(y_val_cpu, y_pred) * 100.0
    bal_acc = balanced_accuracy_score(y_val_cpu, y_pred) * 100.0
    macro_f1 = f1_score(
        y_val_cpu,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return acc, bal_acc, macro_f1