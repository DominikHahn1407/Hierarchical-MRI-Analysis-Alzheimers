import os
import argparse
from pathlib import Path
import re
import ants
import numpy as np


_AGE_RE = re.compile(r"_mpr-\d+_(\d+)_anon_preprocessed\.nii\.gz$")


def extract_age_from_filename(file_name):
    """
    Parse age from filenames like OAS1_0022_MR1_mpr-1_69_anon.hdr.
    Returns int age or None if it can't be parsed.
    """
    m = _AGE_RE.search(file_name)
    if m is None:
        return None
    return int(m.group(1))

def normalize_for_segmentation(img):
    data = img.numpy().astype(np.float32)
    brain = data[data > 0]
    if brain.size == 0:
        return img
    low, high = np.percentile(brain, (1, 99))
    data = np.clip(data, low, high)
    brain = data[data > 0]
    mean = brain.mean()
    std = brain.std() + 1e-8
    data[data > 0] = (data[data > 0] - mean) / std
    data[data <= 0] = 0

    return ants.from_numpy(
        data.astype(np.float32),
        origin=img.origin,
        spacing=img.spacing,
        direction=img.direction,
    )

def make_brain_mask(img):
    data = img.numpy()
    mask_data = (data > 0).astype(np.float32)
    mask = ants.from_numpy(
        mask_data,
        origin=img.origin,
        spacing=img.spacing,
        direction=img.direction,
    )
    return mask

def generate_tissue_maps(t1_path, output_dir):
    t1_path = Path(t1_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = t1_path.name.replace(".nii.gz", "")
    gm_out = output_dir / f"{stem}_GM.nii.gz"
    wm_out = output_dir / f"{stem}_WM.nii.gz"
    csf_out = output_dir / f"{stem}_CSF.nii.gz"
    seg_out = output_dir / f"{stem}_SEG.nii.gz"
    if gm_out.exists() and wm_out.exists() and csf_out.exists():
        print(f"Skipping existing: {stem}")
        return
    print(f"Processing: {t1_path}")
    img = ants.image_read(str(t1_path))
    img_norm = normalize_for_segmentation(img)
    mask = make_brain_mask(img)
    result = ants.atropos(
        a=img_norm,
        x=mask,
        i="KMeans[3]",
        m="[0.2,1x1x1]",
        c="[5,0]",
    )
    seg = result["segmentation"]
    probs = result["probabilityimages"]
    if len(probs) != 3:
        raise RuntimeError(f"Expected 3 probability images, got {len(probs)} for {t1_path}")    
    csf, gm, wm = probs[0], probs[1], probs[2]
    ants.image_write(csf, str(csf_out))
    ants.image_write(gm, str(gm_out))
    ants.image_write(wm, str(wm_out))
    ants.image_write(seg, str(seg_out))
    print(f"Saved:")
    print(f"  {gm_out}")
    print(f"  {wm_out}")
    print(f"  {csf_out}") 

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preprocessed_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min_age", type=int, default=0)
    parser.add_argument("--max_age", type=int, default=100)
    args = parser.parse_args()
    preprocessed_dir = Path(args.preprocessed_dir)
    output_dir = Path(args.output_dir)
    files = sorted(preprocessed_dir.glob("*_preprocessed.nii.gz"))    
    if args.limit is not None:
        files = files[:args.limit]
    files = [file for file in files if extract_age_from_filename(str(file)) >= args.min_age and extract_age_from_filename(str(file)) <= args.max_age]
    print(f"Found {len(files)} preprocessed files")
    for i, path in enumerate(files):
        print(f"Processing File {i+1}")
        try:
            generate_tissue_maps(path, output_dir)
        except Exception as e:
            print(f"FAILED: {path}")
            print(e)

if __name__ == "__main__":
    main()    