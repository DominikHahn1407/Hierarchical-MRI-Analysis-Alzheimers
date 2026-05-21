from collections import Counter

from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN, KMeansSMOTE, SVMSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline



def make_oversampler(y_train, method="borderline_smote", seed=42):
    counts = Counter(y_train)
    min_class_count = min(counts.values())

    print("Before upsampling:", counts)

    if min_class_count < 2:
        print("Skipping SMOTE: at least one class has fewer than 2 samples.")
        return None

    k_neighbors = min(5, min_class_count - 1)

    if method == "smote":
        return SMOTE(
            sampling_strategy="not majority",
            k_neighbors=k_neighbors,
            random_state=seed,
        )

    elif method == "borderline_smote":
        return BorderlineSMOTE(
            sampling_strategy="not majority",
            k_neighbors=k_neighbors,
            random_state=seed,
        )

    elif method == "adasyn":
        return ADASYN(
            sampling_strategy="not majority",
            n_neighbors=k_neighbors,
            random_state=seed,
        )

    elif method == "svm_smote":
        return SVMSMOTE(
            sampling_strategy="not majority",
            k_neighbors=k_neighbors,
            random_state=seed,
        )

    elif method == "kmeans_smote":
        return KMeansSMOTE(
            sampling_strategy="not majority",
            k_neighbors=k_neighbors,
            random_state=seed,
        )

    else:
        raise ValueError(f"Unknown upsampling method: {method}")