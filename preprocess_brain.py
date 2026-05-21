"""
Offline brain-specific preprocessing pipeline for Alzheimer MRI volumes.

Steps per volume:
  1. Load .hdr/.img via ANTsPy
  2. N4 bias field correction
  3. Skull stripping via HD-BET (PyTorch)
  4. Affine registration to MNI152 template
  5. Resample to 1mm isotropic voxels
  6. Crop to brain bounding box
  7. Save as <stem>_preprocessed.nii.gz

Filename convention: OAS1_0022_MR1_mpr-1_69_anon.hdr
  -> the integer between the last "_mpr-*_" segment and "_anon.hdr" is the age.

Usage:
  python preprocess_brain.py \
    --input_dir /path/to/all_patients \
    --output_dir /path/to/preprocessed \
    --min_age 68 --max_age 73

Dependencies:
  pip install antspyx brainles-hd-bet
"""

import os
import re
import argparse
import tempfile
import traceback
import numpy as np

import ants
import nibabel as nib
import subprocess


# ─── MNI152 Template ─────────────────────────────────────────────────────────

def get_mni_template():
    """Return the ANTs built-in MNI152 template (2mm, cropped)."""
    if hasattr(ants, "get_ants_data"):
        return ants.get_ants_data("mni")

    if hasattr(ants, "utils") and hasattr(ants.utils, "get_ants_data"):
        return ants.utils.get_ants_data("mni")

    raise ImportError(
        "Could not find ANTsPy get_ants_data(). "
        "You may have installed the wrong 'ants' package. "
        "Install ANTsPyX with: pip uninstall -y ants antspy antspyx && pip install antspyx"
    )


# ─── Filename helpers ────────────────────────────────────────────────────────

_AGE_RE = re.compile(r"_(\d+)_anon\.hdr$")


def extract_age_from_filename(file_name):
    """
    Parse age from filenames like OAS1_0022_MR1_mpr-1_69_anon.hdr.
    Returns int age or None if it can't be parsed.
    """
    m = _AGE_RE.search(file_name)
    if m is None:
        return None
    return int(m.group(1))


# ─── Core Pipeline ───────────────────────────────────────────────────────────

def n4_bias_correction(image, shrink_factor=4, convergence=None):
    """Apply N4 bias field correction to an ANTs image."""
    if convergence is None:
        convergence = {"iters": [50, 50, 30, 20], "tol": 1e-6}

    mask = ants.get_mask(image)
    corrected = ants.n4_bias_field_correction(
        image,
        mask=mask,
        shrink_factor=shrink_factor,
        convergence=convergence,
        verbose=False,
    )
    return corrected


def skull_strip(image, tmpdir, device="0", mode="accurate"):
    """
    Skull-strip using HD-BET (PyTorch).
    """
    input_path = os.path.join(tmpdir, "input.nii.gz")
    output_path = os.path.join(tmpdir, "brain.nii.gz")

    # HD-BET (brainles-hd-bet) naming convention:
    #   -o brain.nii.gz  →  brain.nii.gz (skull-stripped)
    #                       brain_bet.nii.gz (mask, when --save_bet_mask is set)
    brain_path = os.path.join(tmpdir, "brain.nii.gz")
    mask_path  = os.path.join(tmpdir, "brain_bet.nii.gz")

    ants.image_write(image, input_path)

    device_str = str(device)
    if device_str.isdigit():
        device_str = f"cuda:{device_str}"

    cmd = [
        "hd-bet",
        "-i", input_path,
        "-o", output_path,
        "-device", device_str,
        "--save_bet_mask",
    ]

    if mode != "accurate":
        cmd.append("--disable_tta")

    print(f"    Running HD-BET: {' '.join(cmd)}")

    env = os.environ.copy()

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        conda_lib = os.path.join(conda_prefix, "lib")
        env["LD_LIBRARY_PATH"] = (
            conda_lib + ":" + env["LD_LIBRARY_PATH"]
            if env.get("LD_LIBRARY_PATH")
            else conda_lib
        )
    subprocess.run(cmd, env=env, check=True)
    env["MKL_THREADING_LAYER"] = "GNU"
    env["MKL_SERVICE_FORCE_INTEL"] = "1"

    subprocess.run(cmd, env=env, check=True)

    if not os.path.exists(brain_path) or not os.path.exists(mask_path):
        raise FileNotFoundError(
            f"HD-BET output missing. tmpdir contents: {os.listdir(tmpdir)}"
        )

    brain = ants.image_read(brain_path)
    mask  = ants.image_read(mask_path)

    return brain, mask


def register_to_mni(image, template, transform_type="Affine"):
    """
    Register an image to MNI space using ANTs registration.
    Returns the warped image in template space.
    """
    reg = ants.registration(
        fixed=template,
        moving=image,
        type_of_transform=transform_type,
        verbose=False,
    )
    warped = reg["warpedmovout"]
    return warped


def resample_isotropic(image, spacing=(1.0, 1.0, 1.0)):
    """Resample image to isotropic voxel spacing."""
    return ants.resample_image(image, list(spacing), use_voxels=False, interp_type=0)


def crop_to_brain(image, pad=4):
    """Crop image tightly around non-zero voxels with optional padding."""
    data = image.numpy()
    nz = np.nonzero(data)
    if len(nz[0]) == 0:
        return image

    mins = [max(0, n.min() - pad) for n in nz]
    maxs = [min(s, n.max() + pad + 1) for n, s in zip(nz, data.shape)]

    cropped_data = data[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]]

    origin = image.origin
    spacing = image.spacing
    new_origin = [o + m * sp for o, m, sp in zip(origin, mins, spacing)]

    cropped = ants.from_numpy(
        cropped_data.astype(np.float32),
        origin=new_origin,
        spacing=image.spacing,
        direction=image.direction,
    )
    return cropped


# ─── Full Pipeline ───────────────────────────────────────────────────────────

def preprocess_volume(input_path, output_path, template, device="0"):
    """
    Run the full preprocessing pipeline on a single volume.

    Steps: N4 → skull strip → register to MNI → resample → crop → save
    """
    # 1. Load
    image = ants.image_read(input_path)

    # Handle 4D images (take first volume)
    if image.dimension == 4:
        data = image.numpy()
        data_3d = data[:, :, :, 0]
        image = ants.from_numpy(
            data_3d.astype(np.float32),
            origin=image.origin[:3],
            spacing=image.spacing[:3],
        )

    # 2. N4 bias field correction
    corrected = n4_bias_correction(image)

    # 3. Skull stripping via HD-BET
    with tempfile.TemporaryDirectory() as tmpdir:
        brain, mask = skull_strip(corrected, tmpdir, device=device)

    # 4. Register to MNI space
    registered = register_to_mni(brain, template, transform_type="Affine")

    # 5. Resample to 1mm isotropic
    resampled = resample_isotropic(registered, spacing=(1.0, 1.0, 1.0))

    # 6. Crop to brain bounding box
    cropped = crop_to_brain(resampled, pad=4)

    # 7. Save
    ants.image_write(cropped, output_path)
    return cropped


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Brain-specific preprocessing for Alzheimer MRI volumes"
    )
    parser.add_argument(
        "--input_dir", required=True,
        help="Directory containing .hdr/.img files",
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Directory to save preprocessed .nii.gz files",
    )
    parser.add_argument(
        "--device", default="0",
        help="GPU device for HD-BET (use 'cpu' for CPU). Default: '0'",
    )
    parser.add_argument(
        "--skip_existing", action="store_true", default=True,
        help="Skip volumes that already have preprocessed output",
    )
    parser.add_argument(
        "--min_age", type=int, default=68,
        help="Minimum age (inclusive) parsed from filename. Default: 68",
    )
    parser.add_argument(
        "--max_age", type=int, default=73,
        help="Maximum age (inclusive) parsed from filename. Default: 73",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Collect all .hdr files (exclude MR2 repeats)
    all_hdr_files = sorted([
        f for f in os.listdir(args.input_dir)
        if f.endswith(".hdr") and "_MR2" not in f
    ])
    print(all_hdr_files)
    # Filter by age parsed from filename
    hdr_files = []
    skipped_age = 0
    skipped_unparseable = 0
    for f in all_hdr_files:
        age = extract_age_from_filename(f)
        if age is None:
            skipped_unparseable += 1
            continue
        if age < args.min_age or age > args.max_age:
            skipped_age += 1
            continue
        hdr_files.append(f)

    print(f"Found {len(all_hdr_files)} .hdr files in {args.input_dir}")
    print(f"  Age filter: keep [{args.min_age}, {args.max_age}]")
    print(f"  → {len(hdr_files)} files in age range")
    print(f"  → {skipped_age} files outside age range")
    if skipped_unparseable:
        print(f"  → {skipped_unparseable} files with unparseable age (skipped)")

    if not hdr_files:
        print("No files to process. Exiting.")
        return

    # Load MNI template
    template_path = get_mni_template()
    template = ants.image_read(template_path)
    print(f"MNI template shape: {template.numpy().shape}")

    succeeded, failed, skipped = 0, 0, 0

    for i, hdr_file in enumerate(hdr_files):
        stem = os.path.splitext(hdr_file)[0]
        input_path = os.path.join(args.input_dir, hdr_file)
        output_path = os.path.join(args.output_dir, f"{stem}_preprocessed.nii.gz")

        if args.skip_existing and os.path.exists(output_path):
            skipped += 1
            continue

        print(f"\n[{i + 1}/{len(hdr_files)}] Processing: {hdr_file}")
        try:
            result = preprocess_volume(input_path, output_path, template, device=args.device)
            print(f"  ✓ Saved: {output_path}  (shape: {result.numpy().shape})")
            succeeded += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'=' * 60}")
    print(f"DONE: {succeeded} succeeded, {failed} failed, {skipped} skipped")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()