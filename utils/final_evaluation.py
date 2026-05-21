import os
import random
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
import nibabel.loadsave as nibs
import torch
from typing import Any
from torch.utils.data import Dataset
from PIL import Image
from collections import Counter
from pathlib import Path


class HDRIMGAlzheimersFinalDataset(Dataset):
    def __init__(self, data_dir, excel_dir, classes, transform=None, debugger=False, mode="2.5d", num_slices=3, volume_size=(128, 128, 128), resize_3d=False, normalize_method="percentile", percentile_clip=(1, 99), cache=False):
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

        if self.mode not in ["2d", "2.5d", "3d"]:
            raise ValueError("mode must be one of: '2d', '2.5d', '3d'")
        if self.mode == "2.5d" and self.num_slices % 2 == 0:
            raise ValueError("For 2.5 mode num_slices must be odd")
        self.image_paths = []
        self.labels = []

        patient_df = pd.read_excel(os.path.join(self.excel_dir, "patient_information.xlsx"))
        hdr_files = [f for f in os.listdir(self.data_dir) if f.endswith(".hdr") and "_MR2" not in f]

        for file_name in hdr_files:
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
        if self.mode == "2d":
            image = self._get_2d_slice(volume)
            image = self._normalize(image)
            image = torch.from_numpy(image).float().unsqueeze(0)  # [1, H, W]

        elif self.mode == "2.5d":
            image = self._get_25d_slices(volume)
            image = self._normalize(image)
            image = torch.from_numpy(image).float()  # [C, H, W]

        elif self.mode == "3d":
            image = self._normalize(volume)
            # Convert from [H, W, D] to [D, H, W]
            image = np.transpose(image, (2, 0, 1))
            image = torch.from_numpy(image).float().unsqueeze(0)  # [1, D, H, W]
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


class AgeFilteredDataset(Dataset):
    def __init__(self, base_dataset, min_age, max_age, transform=None):
        self.transform = transform
        self.samples = []
        for i in range(len(base_dataset)):
            img, label, path = base_dataset[i]
            try:
                age = int(str(path).split("_")[-2])
            except:
                continue
            if age >= min_age and age <= max_age:
                self.samples.append((img, label, path))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img, label, path = self.samples[idx]
        if self.transform:
            img = self.transform(img)
        return img, label, path

class TransformSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        x, y, path = self.subset[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, y, path