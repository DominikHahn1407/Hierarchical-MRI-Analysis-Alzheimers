from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


def train_late_fusion_classifier(X_train, y_train, classifier_name="logreg", pca_dim=32):
    if classifier_name == "logreg":
        clf = make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_dim, random_state=42),
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                C=0.3,
                solver="lbfgs",
            ),
        )
    elif classifier_name == "logreg_l1":
        clf = make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_dim, random_state=42),
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                C=0.1,
                penalty="l1",
                solver="liblinear",
            ),
        )
    elif classifier_name == "ridge":
        clf = make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_dim, random_state=42),
            RidgeClassifier(
                class_weight="balanced",
                alpha=1.0,
            ),
        )
    elif classifier_name == "svm_rbf":
        clf = make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_dim, random_state=42),
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
            ),
        )
    elif classifier_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        )
    elif classifier_name == "extra_trees":
        clf = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        )
    elif classifier_name == "gradient_boosting":
        clf = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=2,
            random_state=42,
        )
    elif classifier_name == "mlp":
        clf = make_pipeline(
            StandardScaler(),
            PCA(n_components=pca_dim, random_state=42),
            MLPClassifier(
                hidden_layer_sizes=(16,),
                activation="relu",
                alpha=0.01,
                learning_rate_init=1e-3,
                max_iter=1000,
                early_stopping=True,
                random_state=42,
            ),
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