from pathlib import Path
import numpy as np

def save_late_fusion_features(
    cache_dir,
    X_train,
    y_train,
    X_val,
    y_val,
    split_id,
):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    file_name = f"late_fusion_features_split_{split_id}.npz"
    path = cache_dir / file_name
    np.savez_compressed(path, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    return path

def load_late_fusion_features(path):
    data = np.load(path)
    return data["X_train"], data["y_train"], data["X_val"], data["y_val"]