import os
import gc
import random
import torch
import numpy as np
import torch.nn as nn
import pandas as pd
from pathlib import Path
from helper import get_transforms, compute_class_weights_from_indices, compute_class_weights_from_dataset, make_weighted_sampler, TissueMapDataset, make_stratified_group_shuffle_splits, get_patient_id_from_path, check_fold_overlap, evaluate_acc_f1, BinaryAlzheimerDataset, compute_clinical_stats, ClinicalNormalizeDataset, extract_late_fusion_features, extract_embedding_late_fusion_features, filter_indices_by_age
from torch.utils.data import DataLoader, random_split, Subset
from utils.callbacks import EarlyStopping
from utils.TransferLearningFlat import TransferLearningModel
from utils.final_evaluation import AgeFilteredDataset, TransformSubset
from utils.FusionModel_optimized import train_late_fusion_classifier, evaluate_late_fusion_classifier
from utils.helper_resampling import make_oversampler
from sklearn.preprocessing import StandardScaler
from collections import Counter

import warnings

warnings.filterwarnings(
    "ignore",
    message="y_pred contains classes not in y_true",
    category=UserWarning,
    module="sklearn.metrics._classification",
)

if __name__ == "__main__":
    augmentation_list = [
        "no", 
        "baseline", 
        "strong"
    ]

    model_list = [
        "resnet",
        "densenet",
        "efficientnet3",
        # "vit",
        "swin_b",
        # "custom_2d_cnn",
    ]
    upsampling_method = "borderline_smote"
    
    n_splits = 3
    epochs = 30
    val_size = 0.3
    min_age = 0
    max_age = 100
    num_workers = 8
    
    BASE_DIR = "../../../VOL_D/dominik.h/paper_alzheimers"
    DATA_DIR = os.path.join(BASE_DIR, "data")
    IMAGE_DIR = os.path.join(BASE_DIR, "data_processed")
    seed = 42
    batch_size = 8
    classes = ["non-alzheimer", "very mild", "mild", "moderate"]
    binary_classes = ["non-demented", "demented"]
    continuous_clinical_features = ["Educ", "eTIV", "nWBV", "ASF"] # "Educ", "eTIV", "nWBV", "ASF"
    categorical_clinical_features = ["M/F"] #"M/F"
    clinical_feature_names = continuous_clinical_features + categorical_clinical_features
    
    continuous_indices = [clinical_feature_names.index(name) for name in continuous_clinical_features]
    
    clinical_indices_for_fusion = [
        clinical_feature_names.index(name)
        for name in clinical_feature_names
    ]
    
    binary = False
    use_t1 = True
    use_gm = False
    use_wm = False
    use_csf = False
    
    in_channels = (int(use_t1) + int(use_gm) + int(use_wm) + int(use_csf)) * 3
    
    dropout = 0.3
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    scenario = "c3"
    data_augmentation = "baseline"
    mode = "2.5d"
    volume_size = (128, 128, 128)
    
    use_probabilities = False
    add_confidence_features = False
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    sample_df = pd.read_csv("helper_files/tissue_mapping.csv")
    dataset_clinical = TissueMapDataset(
        base_dir=BASE_DIR,
        sample_df=sample_df,
        transform=None,
        use_t1=use_t1,
        use_gm=use_gm,
        use_wm=use_wm,
        use_csf=use_csf,
        binary=binary,
        clinical_feature_names=clinical_feature_names,
        return_clinical=True,
        normalize_clinical=False,
        min_age=min_age,
        max_age=max_age,
        mode=mode,
        slice_strategy="quarters",
    )
    print(f"Total images loaded: {len(dataset_clinical)}")
    # dataset_clinical.visualize_images()
    if binary:
        labels_4class, labels_binary, groups = [], [], []
        
        for i in range(len(dataset_clinical)):
            image, clinical, label, path = dataset_clinical[i]
            labels_4class.append(int(label))
            groups.append(sample_df.iloc[i]["patient_id"])
            labels_binary.append(0 if label == 0 else 1)
        labels_4class = np.array(labels_4class)
        labels_binary = np.array(labels_binary)
        groups = np.array(groups)
        
        splits = make_stratified_group_shuffle_splits(
            labels=labels_binary,
            groups=groups,
            n_splits=n_splits,
            val_size=val_size,
            seed=seed,
        )
        
        for train_indices, val_indices in splits:
            check_fold_overlap(train_indices, val_indices, groups, labels_binary)
    else:
        labels, groups = [], []
        for i in range(len(dataset_clinical)):
            image, clinical, label, path = dataset_clinical[i]
            labels.append(int(label))
            groups.append(sample_df.iloc[i]["patient_id"])
        labels = np.asarray(labels)
        groups = np.asarray(groups)
        splits = make_stratified_group_shuffle_splits(
            labels=labels,
            groups=groups,
            n_splits=n_splits,
            val_size=val_size,
            seed=seed,
        )
        for train_indices, val_indices in splits:
            check_fold_overlap(train_indices, val_indices, groups, labels)
    
    results_late_fusion, results_late_fusion_all = [], []
    
    for data_augmentation in augmentation_list:
        train_transforms, test_transforms = get_transforms(
            data_augmentation=data_augmentation,
            mode=mode,
            volume_size=volume_size,
        )
        for model_name in model_list:
            split_accs, split_bal_accs, split_f1s = [], [], []
            for split_id, (train_idx, val_idx) in enumerate(splits, start=1):
                best_acc, best_bal_acc, best_macro_f1 = -1, -1, -1
                val_idx = filter_indices_by_age(
                    dataset_clinical,
                    val_idx,
                    min_age=min_age,
                    max_age=max_age,
                )
                print("=" * 100)
                print(
                    f"LATE FUSION | {model_name} | "
                    f"Aug={data_augmentation} | Split {split_id}/{len(splits)}"
                )
                print("=" * 100)
                mean, std = compute_clinical_stats(
                    dataset_clinical,
                    train_idx,
                    continuous_indices,
                )
                train_subset = Subset(dataset_clinical, train_idx)
                val_subset = Subset(dataset_clinical, val_idx)
                train_dataset = ClinicalNormalizeDataset(
                    train_subset,
                    mean=mean,
                    std=std,
                    continuous_indices=continuous_indices,
                    transform=train_transforms,
                    binary=binary,
                )
                val_dataset = ClinicalNormalizeDataset(
                    val_subset,
                    mean=mean,
                    std=std,
                    continuous_indices=continuous_indices,
                    transform=test_transforms,
                    binary=binary,
                )
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=4,
                    pin_memory=True,
                    persistent_workers=True,
                )
                val_loader = DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=4,
                    pin_memory=True,
                    persistent_workers=True,
                )
                if binary:
                    class_weights = compute_class_weights_from_indices(
                        labels=labels_binary,
                        train_idx=train_idx,
                        num_classes=len(binary_classes),
                        device=device,
                    )
                else:
                    class_weights = compute_class_weights_from_indices(
                        labels=labels,
                        train_idx=train_idx,
                        num_classes=len(classes),
                        device=device,
                    )
                # MRI-only Training Stage
                if binary:
                    model_c3 = TransferLearningModel(
                        classes=binary_classes,
                        model_name=model_name,
                        device=device,
                        learning_rate=1e-3,
                        data_augmentation=data_augmentation,
                        scenario=f"binary_mri_latefusion_{model_name}_{data_augmentation}",
                        final_evaluation=False,
                        dropout=dropout,
                        class_weights=class_weights,
                        in_channels=in_channels,
                    ).to(device)
                else:
                    model_c3 = TransferLearningModel(
                        classes=classes,
                        model_name=model_name,
                        device=device,
                        learning_rate=1e-3,
                        data_augmentation=data_augmentation,
                        scenario=f"binary_mri_latefusion_{model_name}_{data_augmentation}",
                        final_evaluation=False,
                        dropout=dropout,
                        class_weights=class_weights,
                        in_channels=in_channels,
                    ).to(device)
    
                if torch.cuda.device_count() > 1:
                    print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
                    model_c3 = torch.nn.DataParallel(model_c3)
    
                if isinstance(model_c3, torch.nn.DataParallel):
                    model_c3.module.set_trainable_parameters(
                        mode="all",
                        backbone_lr=1e-6,
                        head_lr=1e-3,
                        weight_decay=1e-3,
                    )
                else:
                    model_c3.set_trainable_parameters(
                        mode="all",
                        backbone_lr=1e-6,
                        head_lr=1e-3,
                        weight_decay=1e-3,
                    )
    
                early_stopping = EarlyStopping(
                    patience=10,
                    min_delta=1e-3,
                )
    
                if isinstance(model_c3, torch.nn.DataParallel):
                    model_c3.module.train_model(
                        train_loader,
                        val_loader,
                        early_stopping,
                        epochs=epochs,
                    )
                else:
                    model_c3.train_model(
                        train_loader,
                        val_loader,
                        early_stopping,
                        epochs=epochs,
                    )
                train_feature_loader = DataLoader(
                    train_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=True,
                    persistent_workers=True,
                )
                val_feature_loader = DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=True,
                    persistent_workers=True,
                )
                X_train, y_train, _ = extract_embedding_late_fusion_features(
                    model_wrapper=model_c3.module if isinstance(model_c3, torch.nn.DataParallel) else model_c3,
                    loader=train_feature_loader,
                    device=device,
                    # clinical_indices=clinical_indices_for_fusion,
                    use_probabilities=use_probabilities,
                    add_confidence_features=add_confidence_features,
                )
                X_val, y_val, _ = extract_embedding_late_fusion_features(
                    model_wrapper=model_c3.module if isinstance(model_c3, torch.nn.DataParallel) else model_c3,
                    loader=val_feature_loader,
                    device=device,
                    # clinical_indices=clinical_indices_for_fusion,
                    use_probabilities=use_probabilities,
                    add_confidence_features=add_confidence_features,
                )
                late_fusion_classifiers = [
                    "extra_trees",
                    "gradient_boosting_1",
                    "gradient_boosting_2",
                ]
                for clf_name in late_fusion_classifiers:
                    late_clf = train_late_fusion_classifier(
                        X_train,
                        y_train,
                        clf_name,
                    )
        
                    acc, bal_acc, macro_f1 = evaluate_late_fusion_classifier(
                        late_clf,
                        X_val,
                        y_val,
                    )
                    model_ref = model_c3.module if isinstance(model_c3, torch.nn.DataParallel) else model_c3
                    results_late_fusion_all.append({
                        "task": "late_fusion_embeddings_plus_clinical",
                        "split": split_id,
                        "data_augmentation": data_augmentation,
                        "model_name": model_name,
                        "classifier": clf_name,
                        "accuracy": acc,
                        "balanced_accuracy": bal_acc,
                        "macro_f1": macro_f1,
                        "cnn_best_epoch": getattr(model_ref, "best_epoch", None),
                        "cnn_best_val_loss": getattr(model_ref, "best_val_loss", None),
                        "cnn_best_val_acc": getattr(model_ref, "best_val_acc", None),
                        "cnn_best_val_bal_acc": getattr(model_ref, "best_val_bal_acc", None),
                        "cnn_best_val_macro_f1": getattr(model_ref, "best_val_macro_f1", None),
                        "clinical_features": ",".join(clinical_feature_names),
                    })
                    if bal_acc > best_bal_acc:
                        best_acc = acc
                        best_bal_acc = bal_acc
                        best_macro_f1 = macro_f1
        
                    print(
                        f"Late fusion split {split_id}: "
                        f"Classifier: {clf_name} | "
                        f"Acc={acc:.2f}% | "
                        f"Balanced Acc={bal_acc:.2f}% | "
                        f"Macro-F1={macro_f1:.4f}"
                    )
                    print("Best late fusion:", best_acc, best_bal_acc, best_macro_f1)
    
                split_accs.append(acc)
                split_bal_accs.append(bal_acc)
                split_f1s.append(macro_f1)
    
                results_late_fusion.append({
                    "task": "binary_late_fusion_embeddings_plus_clinical",
                    "split": split_id,
                    "data_augmentation": data_augmentation,
                    "model_name": model_name,
                    "accuracy": best_acc,
                    "balanced_accuracy": best_bal_acc,
                    "macro_f1": best_macro_f1,
                    "cnn_best_epoch": getattr(model_ref, "best_epoch", None),
                    "cnn_best_val_loss": getattr(model_ref, "best_val_loss", None),
                    "cnn_best_val_acc": getattr(model_ref, "best_val_acc", None),
                    "cnn_best_val_bal_acc": getattr(model_ref, "best_val_bal_acc", None),
                    "cnn_best_val_macro_f1": getattr(model_ref, "best_val_macro_f1", None),
                    "clinical_features": ",".join(clinical_feature_names),
                })
    
                del model_ref
                del model_c3
                torch.cuda.empty_cache()
                gc.collect()
    
            print("\nLate fusion summary:")
            print(f"Model: {model_name}")
            print(f"Augmentation: {data_augmentation}")
            print(f"Accuracy: {np.mean(split_accs):.2f} ± {np.std(split_accs, ddof=1):.2f}")
            print(f"Balanced Accuracy: {np.mean(split_bal_accs):.2f} ± {np.std(split_bal_accs, ddof=1):.2f}")
            print(f"Macro-F1: {np.mean(split_f1s):.4f} ± {np.std(split_f1s, ddof=1):.4f}")

    results_late_fusion_all = pd.DataFrame(results_late_fusion_all)
    summary_by_setup = (
        results_late_fusion_all
        .groupby(["model_name", "data_augmentation", "classifier"])
        .agg(
            n_splits=("split", "nunique"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            bal_acc_mean=("balanced_accuracy", "mean"),
            bal_acc_std=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
        )
        .reset_index()
        .sort_values("bal_acc_mean", ascending=False)
    )
    summary_by_setup.to_csv("c4_rest_2d_new_summary.csv", index=False)
    
    print(summary_by_setup)