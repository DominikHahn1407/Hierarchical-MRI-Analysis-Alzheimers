import os
import re
import random
import umap
import torch
import torch.nn as nn
import torchvision
import numpy as np
import pandas as pd
import hdbscan
import matplotlib.pyplot as plt
import seaborn as sns
import nibabel as nib
import nibabel.loadsave as nibs
import torch.nn.functional as F
from torchvision import transforms
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from torch.utils.data import Dataset, WeightedRandomSampler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.utils.class_weight import compute_class_weight
from hdbscan.validity import validity_index
from PIL import Image
from typing import Any
from collections import Counter
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score


def age_from_path(path: str) -> int:
    m = re.search(r"_(\d+)_anon(?:_preprocessed)?(?:\.hdr|\.nii\.gz)$", path)
    if not m:
        raise ValueError(f"Could not parse age from path: {path}")
    return int(m.group(1))

# def age_from_path(path: str) -> int:
#     m = re.search(r"_(\d+)_anon\.hdr$", path)
#     if not m:
#         raise ValueError(f"Could not parse age from path: {path}")
#     return int(m.group(1))

class AgeFilteredDataset(Dataset):
    def __init__(self, base_dataset, min_age=62, max_age=None):
        self.base_dataset = base_dataset
        self.indices = []

        for i in range(len(base_dataset)):
            item = base_dataset[i]

            # assume structure: (image, label, path)
            path = item[-1]
            age = age_from_path(path)

            if age >= min_age and (max_age is None or age <= max_age):
                self.indices.append(i)

        print(f"Kept {len(self.indices)} / {len(base_dataset)} samples after age filtering.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.base_dataset[self.indices[idx]]

class MedicalNetFeatureExtractor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.backbone.fc = nn.Identity() # remove classifer

    def forward(self, x):
        with torch.no_grad():
            z = self.backbone(x)
        return z

class ResNet50Embedder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
    
    def forward(self, x):
        z = self.backbone(x)
        z = z.flatten(1)
        return z

def extract_embeddings(model, dataloader, device):
    model.eval()
    feats = []
    with torch.no_grad():
        for x in dataloader:
            x = x.to(device)
            z = model(x)
            feats.append(z.cpu().numpy())
    return np.concatenate(feats, axis=0)

def build_age_aware_features(embeddings, ages, pca_dim=64, age_weight=2.0, random_state=42, scenario=1):
    emb_scaler = StandardScaler()
    E = emb_scaler.fit_transform(embeddings)
    if pca_dim and pca_dim < E.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=random_state)
        Z = pca.fit_transform(E)
    else:
        pca = None
        Z = E
    age_scaler = StandardScaler()
    a = age_scaler.fit_transform(ages.reshape(-1, 1)).astype(np.float32)
    a = a * float(age_weight)
    if scenario == 1:
        X = np.concatenate([Z.astype(np.float32), a], axis=1)
    elif scenario == 2:
        X = a
    elif scenario == 3:
        X = Z.astype(np.float32)
    return X, {"emb_scaler": emb_scaler, "pca": pca, "age_scaler": age_scaler}

def run_hdbscan(X, min_cluster_size=15, min_samples=None):
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(X)
    return labels, clusterer

def run_kmeans(X, k, n_init):
    km = KMeans(n_clusters=k, random_state=42, n_init=n_init)
    labels = km.fit_predict(X)
    return labels, km

def evaluate_kmeans(X, labels, ages):
    n_clusters = len(np.unique(labels))
    if n_clusters >= 2:
        sil = float(silhouette_score(X, labels))
        ch = float(calinski_harabasz_score(X, labels))
        db = float(davies_bouldin_score(X, labels))
    else:
        sil, ch, db = np.nan, np.nan, np.nan
    df = pd.DataFrame({"cluster": labels, "age": ages})
    age_stats = (
        df.groupby("cluster")
          .agg(
              n=("age", "count"),
              age_mean=("age", "mean"),
              age_std=("age", "std"),
              age_min=("age", "min"),
              age_max=("age", "max"),
          )
          .reset_index()
          .sort_values("cluster")
    )
    age_stats["age_range"] = (
        age_stats["age_min"].round(1).astype(str) + "–" + age_stats["age_max"].round(1).astype(str)
    )
    metrics = {
        "n_clusters": int(n_clusters),
        "silhouette": sil,
        "calinski_harabasz": ch,
        "davies_bouldin": db,
        "mean_cluster_age_std": float(age_stats["age_std"].mean()) if not age_stats.empty else np.nan,
    }
    return metrics, age_stats
    
def kmeans_k_sweep(X, k_min=2, k_max=10, n_init=20):
    ks = list(range(k_min, k_max + 1))
    inertias, silhouettes = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=n_init)
        labels = km.fit_predict(X)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X, labels)) if k >= 2 else np.nan)
    x = np.array(ks, dtype=np.float32)
    y = np.array(inertias, dtype=np.float32)
    x0, y0 = x[0], y[0]
    x1, y1 = x[-1], y[-1]
    denom = np.sqrt((y1 - y0) ** 2 + (x1 - x0) ** 2) + 1e-12
    dist = np.abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / denom
    best_k_elbow = int(x[np.argmax(dist)])
    best_k_sil = int(ks[int(np.nanargmax(silhouettes))])
    return {
        "ks": ks,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "best_k_elbow": best_k_elbow,
        "best_k_silhouette": best_k_sil,
    }

def plot_kmeans_elbow(sweep_result, show_silhouette=True, save_path=None):
    ks = sweep_result["ks"]
    inertias = sweep_result["inertias"]
    silhouettes = sweep_result["silhouettes"]
    best_elbow = sweep_result["best_k_elbow"]
    best_sil = sweep_result["best_k_silhouette"]
    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(ks, inertias, marker="o", label="Inertia")
    # ax1.set_xlabel("Number of clusters")
    # ax1.set_ylabel("Inertia", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    # ax1.axvline(best_elbow, linestyle="--", linewidth=1.5,
    #             label=f"Elbow K={best_elbow}")
    if show_silhouette:
        ax2 = ax1.twinx()
        ax2.plot(ks, silhouettes, marker="s", linestyle=":",
                 label="Silhouette", color="tab:orange")
        # ax2.set_ylabel("Silhouette score", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")

        ax2.axvline(best_sil, linestyle="--", linewidth=1.5,
                    color="tab:orange")
    lines, labels = ax1.get_legend_handles_labels()
    if show_silhouette:
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines += lines2
        labels += labels2
    ax1.legend(lines, labels, loc="best")
    # plt.title("KMeans Elbow & Silhouette Analysis")
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.show()

def plot_age_boxplot(labels, ages, title="Age distribution per cluster"):
    df = pd.DataFrame({
        "cluster": labels.astype(int),
        "age": ages
    }).sort_values("cluster")
    quantiles = (
        df.groupby("cluster")["age"]
        .quantile([0.0, 0.25, 0.5, 0.75, 1.0])
        .unstack()
        .rename(columns={
            0.0: "min",
            0.25: "Q1",
            0.5: "median",
            0.75: "Q3",
            1.0: "max",
        })
    )
    print("\n=== Age quantiles per cluster ===")
    print(quantiles.round(2))
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="cluster", y="age", width=0.6, fliersize=0, boxprops=dict(alpha=0.8))
    sns.stripplot(data=df, x="cluster", y="age", color="black", alpha=0.35, size=3, jitter=0.25)
    plt.xlabel("Cluster")
    plt.ylabel("Age")
    plt.title(title)
    plt.tight_layout()
    plt.show()

def evaluate_hdbscan(X, labels, ages):
    mask = labels != -1
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_ratio = float(np.mean(labels == -1))
    # Silhouette only defined if >=2 clusters and enough points
    if mask.sum() >= 2 and len(set(labels[mask])) >= 2:
        sil = float(silhouette_score(X[mask], labels[mask]))
    else:
        sil = np.nan
    # DBCV (best for density clustering)
    try:
        dbcv = float(validity_index(X, labels))
    except Exception:
        dbcv = np.nan
    # Age coherence per cluster
    df = pd.DataFrame({"cluster": labels, "age": ages})
    df_in = df[df.cluster != -1].copy()
    if df_in.empty:
        age_stats = pd.DataFrame(columns=["cluster","n","age_mean","age_std","age_min","age_max","age_range"])
    else:
        age_stats = (
            df_in.groupby("cluster")
                .agg(
                    n=("age","count"),
                    age_mean=("age","mean"),
                    age_std=("age","std"),
                    age_min=("age","min"),
                    age_max=("age","max"),
                )
                .reset_index()
                .sort_values("cluster")
        )
        age_stats["age_range"] = age_stats["age_min"].round(1).astype(str) + "–" + age_stats["age_max"].round(1).astype(str)

    metrics = {
        "n_clusters": n_clusters,
        "noise_ratio": noise_ratio,
        "silhouette": sil,
        "dbcv": dbcv,
        "mean_cluster_age_std": float(age_stats["age_std"].mean()) if not age_stats.empty else np.nan,
    }
    return metrics, age_stats

def run_umap(X, umap_dim=10):
    reducer = umap.UMAP(
        n_components=umap_dim,
        n_neighbors=15,
        min_dist=0.0,
        metric="euclidean",
        random_state=42,
    )
    return reducer.fit_transform(X), reducer

def extract_age_from_path(img_path):
    base = os.path.basename(img_path)
    m = re.search(r"_(\d+)_anon(?:_preprocessed)?(?:\.hdr|\.nii\.gz)$", base)
    if not m:
        raise ValueError(f"Cannot parse age from: {img_path}")
    return float(m.group(1))
# def extract_age_from_path(img_path):
#     base = os.path.basename(img_path)
#     stem = os.path.splitext(base)[0]
#     parts = stem.split("_")
#     if len(parts) < 2:
#         raise ValueError(f"Cannot parse age from: {img_path}")
#     age_token = parts[-2]
#     m = re.search(r"(\d+(\.\d+)?)", age_token)
#     if not m:
#         raise ValueError(f"Cannot parse numeric age from token '{age_token}' in {img_path}")
#     return float(m.group(1))

@torch.no_grad()
def extract_embeddings_and_ages(model, loader, device):
    model.eval()
    all_emb = []
    all_age = []
    all_y = []
    all_paths = []
    for x, y, paths in loader:
        x = x.to(device, non_blocking=True)
        z = model(x).detach().cpu().numpy()
        all_emb.append(z)
        ages = np.array([extract_age_from_path(p) for p in paths], dtype=np.float32)
        all_age.append(ages)
        all_y.append(y.numpy())
        all_paths.extend(list(paths))
    embeddings = np.concatenate(all_emb, axis=0)
    ages = np.concatenate(all_age, axis=0)
    labels = np.concatenate(all_y, axis=0)
    return embeddings, ages, labels, all_paths

def run_hdbscan_with_umap(X, umap_dim=10, min_cluster_size=5, min_samples=1):
    reducer = umap.UMAP(
        n_components=umap_dim,
        n_neighbors=15,
        min_dist=0.0,
        metric="euclidean",
    )
    X_umap = reducer.fit_transform(X)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(X_umap)
    return labels, clusterer, X_umap

def hdbscan_param_sweep(X, ages):
    configs = []
    for u_dim in [5, 10, 15, 20]:
        for mcs in [5, 10, 15]:
            for ms in [1, 5, None]:
                labels, clusterer, _ = run_hdbscan_with_umap(X, umap_dim=u_dim, min_cluster_size=mcs, min_samples=ms)
                metrics, age_stats = evaluate_hdbscan(X, labels, ages)
                configs.append((mcs, ms, metrics))
    return configs

class HDRIMGAlzheimersFinalDataset(Dataset):
    def __init__(self, data_dir, excel_dir, classes, transform=None, debugger=False, mode="2.5d", num_slices=3, volume_size=(128, 128, 128), resize_3d=False, normalize_method="percentile", percentile_clip=(1, 99), cache=False, min_age=None, max_age=None):
        '''
        Initializes the dataset for the Binary Level by selecting a specified number of HDR/IMG images per class
        and storing their file paths along with corresponding labels.

        "2d"   -> returns one middle slice as tensor [1, H, W]
        "2.5d" -> returns multiple neighboring slices as tensor [C, H, W]
        "3d"   -> returns full volume as tensor [1, D, H, W]
        '''
        random.seed(41)
        self.data_dir = data_dir
        self.excel_dir = excel_dir
        self.classes = classes
        self.transform = transform
        self.debugger = debugger

        self.mode = mode
        self.num_slices = num_slices
        self.volume_size = volume_size
        self.resize_3d = resize_3d
        self.normalize_method = normalize_method
        self.percentile_clip = percentile_clip
        self.cache = cache
        self._cache = {}
        self.min_age = min_age
        self.max_age = max_age

        if self.mode not in ["2d", "2.5d", "3d"]:
            raise ValueError("mode must be one of: '2d', '2.5d', '3d'")
        if self.mode == "2.5d" and self.num_slices % 2 == 0:
            raise ValueError("For 2.5 mode num_slices must be odd")
        self.image_paths = []
        self.labels = []

        patient_df = pd.read_excel(os.path.join(self.excel_dir, "patient_information.xlsx"))
        hdr_files = [f for f in os.listdir(self.data_dir) if f.endswith(".hdr") and "_MR2" not in f]

        for file_name in hdr_files:
            age = self._extract_age_from_filename(file_name)
            if age is None:
                continue
            if self.min_age is not None and age < self.min_age:
                continue
            if self.max_age is not None and age > self.max_age:
                continue
            patient_key = file_name.split("_mpr")[0]
            matched = patient_df.loc[patient_df["ID"] == patient_key, "CDR"]
            if len(matched) == 0:
                if self.debugger:
                    print(f"No patient info found for {file_name}")
                continue
            current_label = matched.values[0]
            # create a list for all the hdr image paths and for all the corresponding labels
            self.image_paths.append(os.path.join(self.data_dir, file_name))
            if current_label is None or current_label == 0 or pd.isna(current_label):
                self.labels.append(0)
            elif current_label == 0.5:
                self.labels.append(1)
            elif current_label == 1:
                self.labels.append(2)
            elif current_label == 2:
                self.labels.append(3)
            else:
                raise ValueError(f"Unexpected label: {current_label}")

    def __len__(self):
        # overwrite the length of the dataset with the amount of available image paths
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index] 
        label = self.labels[index]
        if self.cache and img_path in self._cache:
            image = self._cache[img_path]
        else:
            image = self._load_image(img_path)
            if self.cache:
                self._cache[img_path] = image     
        if self.transform:
            image = self.transform(image)
        return image, label, img_path

    def _extract_age_from_filename(self, file_name):
        m = re.search(r"_(\d+)_anon\.hdr$", file_name)
        if m is None:
            if self.debugger:
                print(f"Could not parse age from filename: {file_name}")
            return None
        return int(m.group(1))
    
    def _load_image(self, img_path):
        if self.debugger:
            print(f"Loading: {img_path}")
        nii_img = nibs.load(img_path)
        data = nii_img.dataobj
        shape = data.shape
        if len(shape) == 4:
            # Use first time/volume dimension
            volume = np.asarray(data[:, :, :, 0], dtype=np.float32)
        elif len(shape) == 3:
            volume = np.asarray(data[:, :, :], dtype=np.float32)
        elif len(shape) == 2:
            volume = np.asarray(data[:, :], dtype=np.float32)
            volume = volume[:, :, None]
        else:
            raise ValueError(f"Unexpected image shape: {shape}")
        volume = np.squeeze(volume).astype(np.float32)
        volume = self._normalize(volume)
        
        if self.mode == "2d":
            image = self._get_2d_slice(volume)
            image = torch.from_numpy(image).float().unsqueeze(0)
        
        elif self.mode == "2.5d":
            image = self._get_25d_slices(volume)
            image = torch.from_numpy(image).float()
        
        elif self.mode == "3d":
            image = np.transpose(volume, (2, 0, 1))
            image = torch.from_numpy(image).float().unsqueeze(0)
        
            if self.resize_3d:
                image = self._resize_3d_tensor(image, self.volume_size)
        if self.debugger:
            print(f"Final tensor shape: {image.shape}")
        return image
        
    def _get_2d_slice(self, volume):
        z = volume.shape[2] // 2
        image = volume[:, :, z]
        return image

    def _get_25d_slices(self, volume):
        """
        Returns multiple neighboring slices as channels.

        Example:
            num_slices=3 -> [middle-1, middle, middle+1]
            output shape -> [3, H, W]
        """
        h, w, d = volume.shape
        center = d // 2
        half = self.num_slices // 2
        slice_indices = []
        for offset in range(-half, half + 1):
            idx = center + offset
            idx = max(0, min(idx, d - 1))
            slice_indices.append(idx)
        slices = [volume[:, :, idx] for idx in slice_indices]
        image = np.stack(slices, axis=0)  # [C, H, W]
        return image
        
    def _normalize(self, image):
        image = image.astype(np.float32)
        if self.normalize_method == "percentile":
            low, high = np.percentile(image, self.percentile_clip)
            image = np.clip(image, low, high)
            min_val = image.min()
            max_val = image.max()
            if max_val > min_val:
                image = (image - min_val) / (max_val - min_val)
            else:
                image = np.zeros_like(image, dtype=np.float32)

        elif self.normalize_method == "zscore":
            mean = image.mean()
            std = image.std()
            if std > 0:
                image = (image - mean) / std
            else:
                image = np.zeros_like(image, dtype=np.float32)

        elif self.normalize_method == "minmax":
            min_val = image.min()
            max_val = image.max()
            if max_val > min_val:
                image = (image - min_val) / (max_val - min_val)
            else:
                image = np.zeros_like(image, dtype=np.float32)
        else:
            raise ValueError("normalize_method must be 'percentile', 'zscore', or 'minmax'")
        return image.astype(np.float32)

    def _resize_3d_tensor(self, image, target_size):
        """
        image shape: [1, D, H, W]
        target_size: (D, H, W)
        """
        image = image.unsqueeze(0)  # [1, 1, D, H, W]
        image = torch.nn.functional.interpolate(
            image,
            size=target_size,
            mode="trilinear",
            align_corners=False
        )

        image = image.squeeze(0)  # [1, D, H, W]
        return image

    def get_labels(self):
        # function to return all the labels of the dataset
        return self.labels

    def display_label_distribution(self):
        # function to visualize the label distribution in the dataset as a barchart
        label_counts = Counter(self.labels)
        if not label_counts:
            print("No labels found in dataset. Please check if data was loaded correctly.")
            return
        labels, counts = zip(*label_counts.items())
        plt.bar(labels, counts)
        plt.xlabel("Label")
        plt.ylabel("Count")
        plt.title("Label Distribution")
        plt.xticks(labels, [self.classes[label] for label in labels])
        plt.show()

    def visualize_images(self, num_images=5):
        
        parent_dir = Path(__file__).parent.parent
        patients_dir = parent_dir / "data" / "all_patients" 

        # Find all .hdr files (you can also include .nii with | operator)
        hdr_files = list(patients_dir.glob("*.hdr"))

        # print(f"Found {len(hdr_files)} patient files.")

        # Only take the first 5
        hdr_files = hdr_files[:num_images]

        # Plot them side by side
        plt.figure(figsize=(15, 5))

        for i, hdr_path in enumerate(hdr_files, start=1):
            img = nib.load(str(hdr_path))
            data = img.get_fdata()
            mid_slice = data.shape[2] // 2

            plt.subplot(1, 5, i)
            plt.imshow(data[:, :, mid_slice], cmap="gray")
            plt.title(hdr_path.stem, fontsize=8)
            plt.axis("off")

        plt.tight_layout()
        plt.show()

def get_patient_id_from_path(path):
    filename = Path(path).name
    parts = filename.split("_")
    return f"{parts[0]}_{parts[1]}"

def check_fold_overlap(train_idx, val_idx, groups, labels):
    train_patients = set(groups[train_idx])
    val_patients = set(groups[val_idx])
    overlap = train_patients & val_patients
    print("Patient Overlap:", len(overlap))
    if overlap:
        print("Overlapping patients:", sorted(overlap))
    print("Train labels:", Counter(labels[train_idx]))
    print("Val labels:", Counter(labels[val_idx]))

def compute_class_weights_from_subset(dataset, indices, num_classes, device):
    labels = []

    for idx in indices:
        _, label, _ = dataset[idx]
        labels.append(int(label))

    labels = np.array(labels)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=labels
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    return class_weights

def compute_class_weights_from_indices(labels, train_idx, num_classes, device):
    labels = np.asarray(labels)
    train_labels = labels[train_idx].astype(int)
    present_classes = np.unique(train_labels)
    all_classes = np.arange(num_classes)
    class_weights = np.ones(num_classes, dtype=np.float32)
    computed_weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=train_labels,
    )
    for cls, weight in zip(present_classes, computed_weights):
        class_weights[int(cls)] = float(weight)
    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )
    return class_weights

def compute_class_weights_from_dataset(train_dataset, num_classes, device):
    labels = []

    for i in range(len(train_dataset)):
        _, label, _ = train_dataset[i]
        labels.append(int(label))

    labels = np.array(labels)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=labels
    )
    return torch.tensor(class_weights, dtype=torch.float32).to(device)

def make_weighted_sampler(train_dataset):
    labels = []
    for i in range(len(train_dataset)):
        _, label, _ = train_dataset[i]
        labels.append(int(label))
    label_counts = Counter(labels)
    print("Sampler label counts:", label_counts)
    sample_weights = [1.0 / label_counts[label] for label in labels]
    sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights), num_samples=len(sample_weights), replacement=True)
    return sampler

class Compose3D:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x

class EnsureChannelFirst3D:
    """
    Ensures MRI volume has shape [C, D, H, W].
    Accepts [D, H, W] or [1, D, H, W].
    """
    def __call__(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(0)
        elif x.ndim == 4:
            pass
        else:
            raise ValueError(f"Expected [D,H,W] or [C,D,H,W], got shape {x.shape}")
        return x.float()

class Resize3D:
    """
    Resizes a 3D MRI volume to [C, target_D, target_H, target_W].
    """
    def __init__(self, size=(96, 128, 128)):
        self.size = size

    def __call__(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(0)

        x = x.unsqueeze(0)  # [1, C, D, H, W]

        x = F.interpolate(
            x,
            size=self.size,
            mode="trilinear",
            align_corners=False,
        )

        return x.squeeze(0)  # [C, D, H, W]

class RandomFlip3D:
    """
    Optional left-right flip.
    For MRI Alzheimer’s detection, use carefully.
    For [C, D, H, W]:
    dim=1 -> depth
    dim=2 -> height
    dim=3 -> width
    """
    def __init__(self, p=0.2, dims=(3,)):
        self.p = p
        self.dims = dims

    def __call__(self, x):
        for dim in self.dims:
            if torch.rand(1).item() < self.p:
                x = torch.flip(x, dims=(dim,))
        return x

class RandomIntensityScaleShift3D:
    """
    Mild intensity augmentation for MRI.
    MRI intensities are scanner-dependent, so small intensity changes are useful.
    """
    def __init__(
        self,
        scale_range=(0.95, 1.05),
        shift_range=(-0.03, 0.03),
        p=0.5,
    ):
        self.scale_range = scale_range
        self.shift_range = shift_range
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() < self.p:
            scale = torch.empty(1).uniform_(*self.scale_range).item()
            shift = torch.empty(1).uniform_(*self.shift_range).item()
            x = x * scale + shift
        return x


class RandomGaussianNoise3D:
    """
    Mild Gaussian noise for MRI robustness.
    Keep this small for Alzheimer’s detection.
    """
    def __init__(self, std_range=(0.0, 0.015), p=0.3):
        self.std_range = std_range
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() < self.p:
            std = torch.empty(1).uniform_(*self.std_range).item()
            x = x + torch.randn_like(x) * std
        return x


class RandomGamma3D:
    """
    Mild contrast-like augmentation.
    Useful for MRI because scanner contrast can vary.
    Assumes values are roughly non-negative before z-score normalization.
    """
    def __init__(self, gamma_range=(0.9, 1.1), p=0.3, eps=1e-6):
        self.gamma_range = gamma_range
        self.p = p
        self.eps = eps

    def __call__(self, x):
        if torch.rand(1).item() < self.p:
            x_min = x.min()
            x_max = x.max()

            if x_max > x_min:
                x_norm = (x - x_min) / (x_max - x_min + self.eps)
                gamma = torch.empty(1).uniform_(*self.gamma_range).item()
                x_norm = torch.pow(x_norm, gamma)
                x = x_norm * (x_max - x_min) + x_min

        return x


class ZScore3D:
    """
    Per-volume z-score normalization.
    For MRI this is usually more appropriate than ImageNet normalization.
    """
    def __init__(self, eps=1e-6):
        self.eps = eps

    def __call__(self, x):
        mean = x.mean()
        std = x.std()

        if std > self.eps:
            x = (x - mean) / (std + self.eps)

        return x

class ZScoreT1Only3D:
    def __init__(self, eps=1e-8):
        self.eps = eps

    def __call__(self, x):
        t1 = x[0]
        mask = t1 != 0
        if mask.sum() > 0:
            mean = t1[mask].mean()
            std = t1[mask].std()
            x[0] = (t1 - mean) / (std + self.eps)
        else:
            x[0] = torch.zeros_like(t1)
        return x

def get_transforms(data_augmentation="no", mode="2.5d", volume_size=(64, 96, 96)):
    # Define common whitening normalization
    if mode in ["2d", "2.5d"]:
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        to_3_channels = transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x)
        train_transforms = [
            transforms.Resize((224, 224), antialias=True), 
            to_3_channels,
            # normalize,
        ]
        if data_augmentation == "baseline":
            train_transforms += [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                # transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
            ]
        elif data_augmentation == "strong":
            train_transforms += [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(degrees=0, scale=(0.85, 1.15), shear=(-5.0, 5.0)),
            ]
        test_transforms = transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            to_3_channels,
            # normalize,
        ])
        train_transforms = transforms.Compose(train_transforms)
        return train_transforms, test_transforms
    elif mode == "3d":
        train_transforms = [
            EnsureChannelFirst3D(),
            # CenterCrop3D(crop_size),
            Resize3D(volume_size),
        ]
        if data_augmentation == "baseline":
            train_transforms += [
                RandomIntensityScaleShift3D(
                    scale_range=(0.97, 1.03),
                    shift_range=(-0.02, 0.02),
                    p=0.5,
                ),
                RandomGaussianNoise3D(
                    std_range=(0.0, 0.01),
                    p=0.25,
                ),
            ]
        elif data_augmentation == "strong":
            train_transforms += [
                # Optional. Start without this if validation is unstable.
                RandomFlip3D(
                    p=0.2,
                    dims=(3,),
                ),
                RandomIntensityScaleShift3D(
                    scale_range=(0.95, 1.05),
                    shift_range=(-0.03, 0.03),
                    p=0.5,
                ),
                RandomGaussianNoise3D(
                    std_range=(0.0, 0.015),
                    p=0.3,
                ),
                RandomGamma3D(
                    gamma_range=(0.9, 1.1),
                    p=0.3,
                ),
            ]
        train_transforms += [
            ZScoreT1Only3D(),
        ]
        test_transforms = Compose3D([
            EnsureChannelFirst3D(),
            # CenterCrop3D(crop_size),
            Resize3D(volume_size),
            ZScoreT1Only3D(),
        ])
        return Compose3D(train_transforms), test_transforms

    else:
        raise ValueError("mode must be one of: '2d', '2.5d', '3d'")

class TissueMapDataset(Dataset):
    def __init__(
        self,
        base_dir,
        sample_df,
        transform=None,
        use_t1=True,
        use_gm=True,
        use_wm=True,
        use_csf=True,
        binary=True,
        clinical_feature_names=None,
        return_clinical=False,
        normalize_clinical=False,
        min_age=None,
        max_age=None,
        mode="3d",                 # "3d", "2.5d", or "2d"
        slice_strategy="quarters", # "quarters" or "middle_neighbors"
        num_slices=3,
    ):
        self.transform = transform
        self.use_t1 = use_t1
        self.use_gm = use_gm
        self.use_wm = use_wm
        self.use_csf = use_csf
        self.binary = binary
        self.min_age = min_age
        self.max_age = max_age
        self.base_dir = base_dir
        self.return_clinical = return_clinical
        self.normalize_clinical = normalize_clinical

        self.mode = mode
        self.slice_strategy = slice_strategy
        self.num_slices = num_slices

        if self.mode not in ["2d", "2.5d", "3d"]:
            raise ValueError("mode must be one of: '2d', '2.5d', '3d'")

        if self.mode == "2.5d" and self.slice_strategy == "middle_neighbors":
            if self.num_slices % 2 == 0:
                raise ValueError("For middle_neighbors 2.5d, num_slices must be odd")

        self.sample_df = sample_df.copy()

        if self.min_age is not None or self.max_age is not None:
            self.sample_df["Age"] = pd.to_numeric(
                self.sample_df["Age"],
                errors="coerce",
            )
            self.sample_df = self.sample_df.dropna(subset=["Age"])

            if self.min_age is not None:
                self.sample_df = self.sample_df[self.sample_df["Age"] >= self.min_age]

            if self.max_age is not None:
                self.sample_df = self.sample_df[self.sample_df["Age"] <= self.max_age]

        self.sample_df = self.sample_df.reset_index(drop=True)

        if clinical_feature_names is None:
            clinical_feature_names = ["Educ", "eTIV", "nWBV", "ASF", "M/F"]

        self.clinical_feature_names = clinical_feature_names

        if self.return_clinical:
            missing = [
                name for name in self.clinical_feature_names
                if name not in self.sample_df.columns
            ]

            if missing:
                raise ValueError(f"Missing columns in sample_df: {missing}")

            clinical_values = self.sample_df[self.clinical_feature_names].copy()

            for col in self.clinical_feature_names:
                clinical_values[col] = clinical_values[col].fillna(0.0).astype(np.float32)

            clinical_array = clinical_values.values.astype(np.float32)

            if self.normalize_clinical:
                self.clinical_mean = clinical_array.mean(axis=0)
                self.clinical_std = clinical_array.std(axis=0)
                self.clinical_std[self.clinical_std == 0] = 1.0

                clinical_array = (
                    clinical_array - self.clinical_mean
                ) / self.clinical_std
            else:
                self.clinical_mean = None
                self.clinical_std = None

            self.clinical_features = clinical_array

    def __len__(self):
        return len(self.sample_df)

    def _resolve_path(self, subdir, path):
        path = str(path)

        if os.path.isabs(path):
            return path

        return os.path.join(self.base_dir, subdir, path)

    def _load_volume(self, path, is_probability_map=False):
        img = nib.load(str(path))
        data = img.get_fdata().astype(np.float32)

        if data.ndim == 4:
            data = data[:, :, :, 0]

        data = np.squeeze(data)

        if is_probability_map:
            data = np.clip(data, 0.0, 1.0)

        else:
            brain = data[data != 0]

            if brain.size > 0:
                low, high = np.percentile(brain, (1, 99))
                data = np.clip(data, low, high)

                nonzero = data[data != 0]

                if nonzero.size > 0:
                    min_val = nonzero.min()
                    max_val = nonzero.max()

                    if max_val > min_val:
                        data = (data - min_val) / (max_val - min_val)
                    else:
                        data = np.zeros_like(data, dtype=np.float32)
                else:
                    data = np.zeros_like(data, dtype=np.float32)
            else:
                data = np.zeros_like(data, dtype=np.float32)

        return data.astype(np.float32)  # [H, W, D]

    def _get_slice_indices(self, depth):
        if self.mode == "2d":
            return [depth // 2]

        if self.mode == "2.5d":
            if self.slice_strategy == "quarters":
                return [
                    depth // 4,
                    depth // 2,
                    (3 * depth) // 4,
                ]

            elif self.slice_strategy == "middle_neighbors":
                center = depth // 2
                half = self.num_slices // 2

                indices = []
                for offset in range(-half, half + 1):
                    idx = center + offset
                    idx = max(0, min(idx, depth - 1))
                    indices.append(idx)

                return indices

            else:
                raise ValueError(
                    "slice_strategy must be 'quarters' or 'middle_neighbors'"
                )

        raise ValueError("_get_slice_indices should only be used for 2d/2.5d")

    def _volume_to_tensor(self, volume):
        """
        volume input shape: [H, W, D]

        mode="3d":
            output [D, H, W]

        mode="2d":
            output [1, H, W]

        mode="2.5d":
            output [3, H, W] if using 3 selected slices
        """
        h, w, d = volume.shape

        if self.mode == "3d":
            volume = np.transpose(volume, (2, 0, 1))  # [D, H, W]
            return torch.from_numpy(volume).float()

        slice_indices = self._get_slice_indices(d)

        slices = [
            volume[:, :, idx]
            for idx in slice_indices
        ]

        image = np.stack(slices, axis=0)  # [num_slices, H, W]

        return torch.from_numpy(image).float()

    def _load_selected_slices(self, path, is_probability_map=False):
        img = nib.load(str(path))
        dataobj = img.dataobj
        shape = dataobj.shape
    
        if len(shape) == 4:
            h, w, d, _ = shape
        elif len(shape) == 3:
            h, w, d = shape
        else:
            raise ValueError(f"Unexpected image shape: {shape} for {path}")
    
        slice_indices = self._get_slice_indices(d)
    
        slices = []
    
        for z in slice_indices:
            if len(shape) == 4:
                sl = np.asarray(dataobj[:, :, z, 0], dtype=np.float32)
            else:
                sl = np.asarray(dataobj[:, :, z], dtype=np.float32)
    
            slices.append(sl)
    
        image = np.stack(slices, axis=0).astype(np.float32)  # [S, H, W]
    
        if is_probability_map:
            image = np.clip(image, 0.0, 1.0)
        else:
            brain = image[image != 0]
    
            if brain.size > 0:
                low, high = np.percentile(brain, (1, 99))
                image = np.clip(image, low, high)
    
                nonzero = image[image != 0]
                if nonzero.size > 0:
                    min_val = nonzero.min()
                    max_val = nonzero.max()
    
                    if max_val > min_val:
                        image = (image - min_val) / (max_val - min_val)
                    else:
                        image = np.zeros_like(image, dtype=np.float32)
                else:
                    image = np.zeros_like(image, dtype=np.float32)
            else:
                image = np.zeros_like(image, dtype=np.float32)
    
        return torch.from_numpy(image).float()

    def _load_modality_tensor(self, path, is_probability_map=False):
        if self.mode in ["2d", "2.5d"]:
            return self._load_selected_slices(
                path,
                is_probability_map=is_probability_map,
            )
    
        elif self.mode == "3d":
            volume = self._load_volume(
                path,
                is_probability_map=is_probability_map,
            )
            return self._volume_to_tensor(volume)
    
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

    def __getitem__(self, idx):
        row = self.sample_df.iloc[idx]

        modality_tensors = []

        if self.use_t1:
            t1_path = self._resolve_path("data_processed", row["t1_path"])
            modality_tensors.append(
                self._load_modality_tensor(t1_path, is_probability_map=False)
            )
    
        if self.use_gm:
            gm_path = self._resolve_path("data_tissue_maps", row["gm_path"])
            modality_tensors.append(
                self._load_modality_tensor(gm_path, is_probability_map=True)
            )
    
        if self.use_wm:
            wm_path = self._resolve_path("data_tissue_maps", row["wm_path"])
            modality_tensors.append(
                self._load_modality_tensor(wm_path, is_probability_map=True)
            )
    
        if self.use_csf:
            csf_path = self._resolve_path("data_tissue_maps", row["csf_path"])
            modality_tensors.append(
                self._load_modality_tensor(csf_path, is_probability_map=True)
            )

        if self.mode == "3d":
            # each modality tensor: [D, H, W]
            # final image: [C, D, H, W]
            image = torch.stack(modality_tensors, dim=0)

        else:
            # each modality tensor: [S, H, W]
            # final image: [C*S, H, W]
            image = torch.cat(modality_tensors, dim=0)

        label = int(row["label"])

        if self.binary:
            label = 0 if label == 0 else 1

        path = row["t1_path"]

        if self.transform is not None:
            image = self.transform(image)

        if self.return_clinical:
            clinical = torch.tensor(
                self.clinical_features[idx],
                dtype=torch.float32,
            )
            return image, clinical, label, path

        return image, label, path

    def get_labels(self):
        labels = self.sample_df["label"].astype(int).tolist()

        if self.binary:
            labels = [0 if label == 0 else 1 for label in labels]

        return labels          

def make_stratified_group_shuffle_splits(labels, groups, n_splits=3, val_size=0.40, seed=42):
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    group_labels = []
    for group in unique_groups:
        group_sample_labels = labels[groups == group]
        label_counts = Counter(group_sample_labels)
        majority_label = label_counts.most_common(1)[0][0]
        group_labels.append(majority_label)
    group_labels = np.asarray(group_labels)
    splitter = StratifiedShuffleSplit(
        n_splits=n_splits,
        test_size=val_size,
        random_state=seed,
    )
    splits = []
    for train_group_idx, val_group_idx in splitter.split(
        X=np.zeros(len(unique_groups)),
        y=group_labels,
    ):
        train_groups = unique_groups[train_group_idx]
        val_groups = unique_groups[val_group_idx]
        train_idx = np.where(np.isin(groups, train_groups))[0]
        val_idx = np.where(np.isin(groups, val_groups))[0]
        splits.append((train_idx, val_idx))
    return splits

@torch.no_grad()
def evaluate_acc_f1(model_wrapper, loader, device):
    model_wrapper.model.eval()
    y_true, y_pred = [], []
    for inputs, _, labels, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model_wrapper.model(inputs)
        preds = torch.argmax(outputs, dim=1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
    acc = accuracy_score(y_true, y_pred) * 100.0
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, f1

class BinaryAlzheimerDataset(Dataset):
    def __init__(self, base_dataset, transform=None):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, _, label, path = self.base_dataset[idx]
        binary_label = 0 if int(label) == 0 else 1
        if self.transform is not None:
            image = self.transform(image)
        return image, binary_label, path

class HDRIMGAlzheimersFinalDatasetPreprocessed(Dataset):
    def __init__(self, data_dir, excel_dir, classes, transform=None, debugger=False, mode="2.5d", num_slices=3, volume_size=(128, 128, 128), resize_3d=False, normalize_method="percentile", percentile_clip=(1, 99), cache=False, min_age=None, max_age=None, clinical_feature_names=None, return_clinical=False):
        '''
        Initializes the dataset for the Binary Level by selecting a specified number of HDR/IMG images per class
        and storing their file paths along with corresponding labels.

        "2d"   -> returns one middle slice as tensor [1, H, W]
        "2.5d" -> returns multiple neighboring slices as tensor [C, H, W]
        "3d"   -> returns full volume as tensor [1, D, H, W]
        '''
        random.seed(41)
        self.data_dir = data_dir
        self.excel_dir = excel_dir
        self.classes = classes
        self.transform = transform
        self.debugger = debugger

        self.mode = mode
        self.num_slices = num_slices
        self.volume_size = volume_size
        self.resize_3d = resize_3d
        self.normalize_method = normalize_method
        self.percentile_clip = percentile_clip
        self.cache = cache
        self._cache = {}
        self.min_age = min_age
        self.max_age = max_age
        
        self.return_clinical = return_clinical
        if clinical_feature_names is None:
            clinical_feature_names = ["Educ", "eTIV", "nWBV", "ASF", "M/F"] # "M/F", "Educ"
        self.clinical_features = []
        self.clinical_feature_names = clinical_feature_names
        
        if self.mode not in ["2d", "2.5d", "3d"]:
            raise ValueError("mode must be one of: '2d', '2.5d', '3d'")
        if self.mode == "2.5d" and self.num_slices % 2 == 0:
            raise ValueError("For 2.5 mode num_slices must be odd")
        self.image_paths = []
        self.labels = []

        patient_df = pd.read_excel(os.path.join(self.excel_dir, "patient_information.xlsx"))
        image_files = [
            f for f in os.listdir(self.data_dir)
            if (
                (f.endswith(".hdr") or f.endswith(".nii.gz"))
                and "_MR2" not in f
            )
        ]
        for file_name in image_files:
            age = self._extract_age_from_filename(file_name)
            if age is None:
                continue
            if self.min_age is not None and age < self.min_age:
                continue
            if self.max_age is not None and age > self.max_age:
                continue
            patient_key = file_name.split("_mpr")[0]
            matched = patient_df.loc[patient_df["ID"] == patient_key, "CDR"]
            if len(matched) == 0:
                if self.debugger:
                    print(f"No patient info found for {file_name}")
                continue
            current_label = matched.values[0]
            row = patient_df.loc[patient_df["ID"] == patient_key].iloc[0]

            features = []
            for feature_name in self.clinical_feature_names:
                if feature_name not in row.index:
                    raise ValueError(f"Clinical feature: {feature_name} not in Excel")
                value = row[feature_name]
                if feature_name == "M/F":
                    if pd.isna(value):
                        encoded_value = 0.0
                    elif str(value).strip().upper() == "M":
                        encoded_value = 1.0
                    elif str(value).strip().upper() == "F":
                        encoded_value = 0.0
                    else:
                        raise ValueError(f"Unexpected M/F value: {value}")
                    features.append(encoded_value)
                else:
                    if pd.isna(value):
                        value = 0.0
                    features.append(float(value))
            self.clinical_features.append(features)
            # create a list for all the hdr image paths and for all the corresponding labels
            self.image_paths.append(os.path.join(self.data_dir, file_name))
            if current_label is None or current_label == 0 or pd.isna(current_label):
                self.labels.append(0)
            elif current_label == 0.5:
                self.labels.append(1)
            elif current_label == 1:
                self.labels.append(2)
            elif current_label == 2:
                self.labels.append(3)
            else:
                raise ValueError(f"Unexpected label: {current_label}")

    def __len__(self):
        # overwrite the length of the dataset with the amount of available image paths
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index] 
        label = self.labels[index]
        if self.cache and img_path in self._cache:
            image = self._cache[img_path]
        else:
            image = self._load_image(img_path)
            if self.cache:
                self._cache[img_path] = image     
        if self.transform:
            image = self.transform(image)
        if self.return_clinical:
            clinical = torch.tensor(self.clinical_features[index], dtype=torch.float32)
            return image, clinical, label, img_path
        return image, label, img_path

    def _extract_age_from_filename(self, file_name):
        """
        Works for both:
          OAS1_0022_MR1_mpr-1_69_anon.hdr
          OAS1_0022_MR1_mpr-1_69_anon_preprocessed.nii.gz
        """
        m = re.search(r"_(\d+)_anon(?:_preprocessed)?(?:\.hdr|\.nii\.gz)$", file_name)
        if m is None:
            if self.debugger:
                print(f"Could not parse age from filename: {file_name}")
            return None
        return int(m.group(1))
    
    def _load_image(self, img_path):
        if self.debugger:
            print(f"Loading: {img_path}")
        nii_img = nibs.load(img_path)
        data = nii_img.dataobj
        shape = data.shape
        if len(shape) == 4:
            # Use first time/volume dimension
            volume = np.asarray(data[:, :, :, 0], dtype=np.float32)
        elif len(shape) == 3:
            volume = np.asarray(data[:, :, :], dtype=np.float32)
        elif len(shape) == 2:
            volume = np.asarray(data[:, :], dtype=np.float32)
            volume = volume[:, :, None]
        else:
            raise ValueError(f"Unexpected image shape: {shape}")
        volume = np.squeeze(volume).astype(np.float32)
        volume = self._normalize(volume)
        
        if self.mode == "2d":
            image = self._get_2d_slice(volume)
            image = torch.from_numpy(image).float().unsqueeze(0)
        
        elif self.mode == "2.5d":
            image = self._get_25d_slices(volume)
            image = torch.from_numpy(image).float()
        
        elif self.mode == "3d":
            image = np.transpose(volume, (2, 0, 1))
            image = torch.from_numpy(image).float().unsqueeze(0)
        
            if self.resize_3d:
                image = self._resize_3d_tensor(image, self.volume_size)
        if self.debugger:
            print(f"Final tensor shape: {image.shape}")
        return image
        
    def _get_2d_slice(self, volume):
        z = volume.shape[2] // 2
        image = volume[:, :, z]
        return image

    def _get_25d_slices(self, volume):
        """
        Returns multiple neighboring slices as channels.

        Example:
            num_slices=3 -> [middle-1, middle, middle+1]
            output shape -> [3, H, W]
        """
        h, w, d = volume.shape
        center = d // 2
        half = self.num_slices // 2
        slice_indices = []
        for offset in range(-half, half + 1):
            idx = center + offset
            idx = max(0, min(idx, d - 1))
            slice_indices.append(idx)
        slices = [volume[:, :, idx] for idx in slice_indices]
        image = np.stack(slices, axis=0)  # [C, H, W]
        return image
        
    def _normalize(self, image):
        image = image.astype(np.float32)
        if self.normalize_method == "percentile":
            low, high = np.percentile(image, self.percentile_clip)
            image = np.clip(image, low, high)
            min_val = image.min()
            max_val = image.max()
            if max_val > min_val:
                image = (image - min_val) / (max_val - min_val)
            else:
                image = np.zeros_like(image, dtype=np.float32)

        elif self.normalize_method == "zscore":
            mean = image.mean()
            std = image.std()
            if std > 0:
                image = (image - mean) / std
            else:
                image = np.zeros_like(image, dtype=np.float32)

        elif self.normalize_method == "minmax":
            min_val = image.min()
            max_val = image.max()
            if max_val > min_val:
                image = (image - min_val) / (max_val - min_val)
            else:
                image = np.zeros_like(image, dtype=np.float32)
        else:
            raise ValueError("normalize_method must be 'percentile', 'zscore', or 'minmax'")
        return image.astype(np.float32)

    def _resize_3d_tensor(self, image, target_size):
        """
        image shape: [1, D, H, W]
        target_size: (D, H, W)
        """
        image = image.unsqueeze(0)  # [1, 1, D, H, W]
        image = torch.nn.functional.interpolate(
            image,
            size=target_size,
            mode="trilinear",
            align_corners=False
        )

        image = image.squeeze(0)  # [1, D, H, W]
        return image

    def get_labels(self):
        # function to return all the labels of the dataset
        return self.labels

    def display_label_distribution(self):
        # function to visualize the label distribution in the dataset as a barchart
        label_counts = Counter(self.labels)
        if not label_counts:
            print("No labels found in dataset. Please check if data was loaded correctly.")
            return
        labels, counts = zip(*label_counts.items())
        plt.bar(labels, counts)
        plt.xlabel("Label")
        plt.ylabel("Count")
        plt.title("Label Distribution")
        plt.xticks(labels, [self.classes[label] for label in labels])
        plt.show()

    def visualize_images(self, num_images=5):
        if len(self.image_paths) == 0:
            return
        image_files = self.image_paths[:num_images]
        num_images = min(num_images, len(image_files))
    
        # Plot them side by side
        plt.figure(figsize=(3 * num_images, 5))

        for i, img_path in enumerate(image_files, start=1):
            img = nibs.load(img_path)
            data = img.get_fdata()
    
            if data.ndim == 4:
                data = data[:, :, :, 0]
            elif data.ndim == 2:
                data = data[:, :, None]
    
            data = np.squeeze(data)
    
            if data.ndim != 3:
                print(f"Skipping {img_path}: unexpected shape {data.shape}")
                continue
    
            mid_slice = data.shape[2] // 2
    
            plt.subplot(1, num_images, i)
            plt.imshow(data[:, :, mid_slice], cmap="gray")
            plt.title(Path(img_path).name, fontsize=8)
            plt.axis("off")
    
        plt.tight_layout()
        plt.show()

class ClinicalNormalizeDataset(Dataset):
    def __init__(self, base_dataset, mean, std, continuous_indices, transform=None, binary=False):
        self.base_dataset = base_dataset
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)
        self.continuous_indices = torch.tensor(continuous_indices, dtype=torch.long)
        self.transform = transform
        self.binary = binary

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, clinical, label, path = self.base_dataset[idx]
        if self.transform is not None:
            image = self.transform(image)
        clinical = clinical.clone().float()
        clinical[self.continuous_indices] = (clinical[self.continuous_indices] - self.mean) / (self.std + 1e-8)
        if self.binary:
            label = 0 if int(label) == 0 else 1
        return image, clinical, label, path

def compute_clinical_stats(dataset, train_idx, continuous_indices):
    clinical_values = dataset.clinical_features[train_idx]
    continuous_values = clinical_values[:, continuous_indices]
    mean = continuous_values.mean(axis=0)
    std = continuous_values.std(axis=0)
    std[std == 0] = 1.0
    return mean, std

@torch.no_grad()
def extract_late_fusion_features(model_wrapper, loader, device, use_probabilities=True, add_confidence_features=True):
    model_wrapper.model.eval()
    all_x, all_y, all_paths = [], [], []
    for images, clinical, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        logits = model_wrapper.model(images)
        probs = torch.softmax(logits, dim=1)
        if use_probabilities:
            mri_features = probs
        else:
            mri_features = logits
        if add_confidence_features:
            confidence = probs.max(dim=1, keepdim=True).values
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1, keepdim=True)
            mri_features = torch.cat([mri_features, confidence, entropy], dim=1)
        mri_features = mri_features.detach().cpu()
        clinical = clinical.detach().cpu()
        features = torch.cat([mri_features, clinical], dim=1)
        all_x.append(features.numpy())
        all_y.append(labels.numpy())
        all_paths.extend(list(paths))
    X = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)
    return X, y, all_paths

@torch.no_grad()
def extract_embedding_late_fusion_features(
    model_wrapper,
    loader,
    device,
    clinical_indices=None,
    use_probabilities=False,
    add_confidence_features=False,
):
    model_wrapper.model.eval()

    all_x = []
    all_y = []
    all_paths = []

    for images, clinical, labels, paths in loader:
        images = images.to(device, non_blocking=True)

        embeddings = model_wrapper.forward_features(images)
        logits = model_wrapper.model(images)
        probs = torch.softmax(logits, dim=1)

        feature_parts = [
            embeddings.detach().cpu()
        ]

        if use_probabilities:
            feature_parts.append(probs.detach().cpu())

        if add_confidence_features:
            confidence = probs.max(dim=1, keepdim=True).values
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1, keepdim=True)
            feature_parts.append(confidence.detach().cpu())
            feature_parts.append(entropy.detach().cpu())

        clinical = clinical.detach().cpu()

        if clinical_indices is not None:
            clinical = clinical[:, clinical_indices]

        feature_parts.append(clinical)

        features = torch.cat(feature_parts, dim=1)

        all_x.append(features.numpy())
        all_y.append(labels.numpy())
        all_paths.extend(list(paths))

    X = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)

    return X, y, all_paths

def filter_indices_by_age(dataset, indices, min_age=None, max_age=None):
    df = dataset.sample_df
    ages = pd.to_numeric(df.iloc[indices]["Age"], errors="coerce")
    keep_mask = pd.Series(True, index=ages.index)
    if min_age is not None:
        keep_mask &= ages >= min_age
    if max_age is not None:
        keep_mask &= ages <= max_age
    filtered_indices = np.asarray(indices)[keep_mask.to_numpy()]
    return filtered_indices