from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier

def train_late_fusion_classifier(X_train, y_train, classifier_name="extra_trees"):
    if classifier_name == "extra_trees":
        clf = ExtraTreesClassifier(
            n_estimators=800,
            max_depth=11,
            min_samples_leaf=1,
            min_samples_split=12,
            # class_weight="balanced",
            random_state=42,
        )
    elif classifier_name == "gradient_boosting_1":
        clf = GradientBoostingClassifier(
            n_estimators=500,
            learning_rate=0.15782889293598612,
            max_depth=5,
            min_samples_leaf=2,
            subsample=0.8508789556977362,
            random_state=42,
        )
    elif classifier_name == "gradient_boosting_2":
        clf = GradientBoostingClassifier(
            n_estimators=350,
            learning_rate=0.13005480977062037,
            max_depth=5,
            min_samples_leaf=7,
            subsample=0.9984866053715675,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown classifier_name: {classifier_name}")
    clf.fit(X_train, y_train)
    return clf

def evaluate_late_fusion_classifier(clf, X_val, y_val):
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred) * 100.0
    bal_acc = balanced_accuracy_score(y_val, y_pred) * 100.0
    macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
    return acc, bal_acc, macro_f1