"""
hu_analysis.py — Per-vertebra trabecular HU calculation on CTSpinoPelvic1K-Sample.

Opportunistic osteoporosis screen via mean Hounsfield Units in trabecular bone.
For each fused case, for each lumbar vertebra (L1-L5/L6):
  1. Erode the segmentation mask by ~3 mm to exclude cortex/endplates.
  2. Restrict to the central 50% axial slab of the vertebral body.
  3. Compute mean/SD HU in that ROI.
L1 mean HU is classified using Pickhardt thresholds:
  >160 normal, 110-160 osteopenia, <110 osteoporosis.

Outputs:
  outputs/hu_per_vertebra.csv       per-case per-vertebra results
  outputs/sanity_check.png          mid-sagittal slice with eroded L1 ROI
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion

from dataset_interface import CTSpinoPelvic1K, LABEL_NAMES

DEFAULT_REPO = "anonymous-neurips-ED/CTSpinoPelvic1K-Sample"

VERTEBRAL_LABELS = [1, 2, 3, 4, 5, 6]
LABEL_TO_NAME = {1: "L1", 2: "L2", 3: "L3", 4: "L4", 5: "L5", 6: "L6"}

EROSION_MM = 3.0
MIN_VOXELS = 100
CENTRAL_SLAB_FRAC = 0.5


def classify_l1(mean_hu: float) -> str:
    if mean_hu > 160:
        return "normal"
    if mean_hu >= 110:
        return "osteopenia"
    return "osteoporosis"


def voxel_spacing_mm(affine: np.ndarray) -> np.ndarray:
    """Per-axis voxel size in mm from the affine. Robust to rotations."""
    return np.linalg.norm(affine[:3, :3], axis=0)


def axial_axis_index(affine: np.ndarray) -> int:
    """Index of the voxel axis most aligned with the world +Z (superior) axis."""
    return int(np.argmax(np.abs(affine[2, :3])))


def make_erosion_structure(spacing: np.ndarray, radius_mm: float) -> np.ndarray:
    """Anisotropy-aware ellipsoidal structuring element."""
    radii_vox = np.maximum(1, np.round(radius_mm / spacing).astype(int))
    shape = tuple(2 * r + 1 for r in radii_vox)
    grid = np.indices(shape).astype(float)
    for i, r in enumerate(radii_vox):
        grid[i] = (grid[i] - r) / r
    dist = np.sqrt((grid ** 2).sum(axis=0))
    return dist <= 1.0


def central_slab_mask(mask: np.ndarray, axial_axis: int, frac: float) -> np.ndarray:
    """Restrict mask to the central `frac` of its extent along `axial_axis`."""
    if not mask.any():
        return mask
    coords = np.where(mask)[axial_axis]
    z_min, z_max = coords.min(), coords.max()
    extent = z_max - z_min + 1
    margin = int(round(extent * (1 - frac) / 2))
    z_lo = z_min + margin
    z_hi = z_max - margin
    out = np.zeros_like(mask)
    slc = [slice(None)] * mask.ndim
    slc[axial_axis] = slice(z_lo, z_hi + 1)
    out[tuple(slc)] = mask[tuple(slc)]
    return out


def trabecular_roi(label_arr: np.ndarray, label_id: int, affine: np.ndarray,
                   structure: np.ndarray, axial_axis: int) -> np.ndarray:
    raw = label_arr == label_id
    if not raw.any():
        return raw
    eroded = binary_erosion(raw, structure=structure)
    return central_slab_mask(eroded, axial_axis, CENTRAL_SLAB_FRAC)


def analyze_case(case, structure_cache: dict) -> list[dict]:
    ct, ct_affine = case.load_ct()
    label, lbl_affine = case.load_label()
    if ct.shape != label.shape:
        print(f"  skip {case.token}: shape mismatch CT {ct.shape} vs label {label.shape}",
              file=sys.stderr)
        return []

    spacing = voxel_spacing_mm(lbl_affine)
    spacing_key = tuple(np.round(spacing, 3))
    if spacing_key not in structure_cache:
        structure_cache[spacing_key] = make_erosion_structure(spacing, EROSION_MM)
    structure = structure_cache[spacing_key]
    axial_axis = axial_axis_index(lbl_affine)

    rows = []
    for lbl in VERTEBRAL_LABELS:
        roi = trabecular_roi(label, lbl, lbl_affine, structure, axial_axis)
        n_vox = int(roi.sum())
        if n_vox < MIN_VOXELS:
            continue
        vals = ct[roi]
        mean_hu = float(vals.mean())
        sd_hu = float(vals.std())
        classification = classify_l1(mean_hu) if lbl == 1 else ""
        rows.append({
            "token": case.token,
            "vertebra": LABEL_TO_NAME[lbl],
            "mean_HU": round(mean_hu, 2),
            "sd_HU": round(sd_hu, 2),
            "voxel_count": n_vox,
            "classification": classification,
        })
    return rows


def make_sanity_figure(case, out_path: Path) -> None:
    """Mid-sagittal slice with eroded L1 ROI overlaid."""
    ct, _ = case.load_ct()
    label, affine = case.load_label()
    spacing = voxel_spacing_mm(affine)
    structure = make_erosion_structure(spacing, EROSION_MM)
    axial_axis = axial_axis_index(affine)

    l1 = label == 1
    if not l1.any():
        print(f"  sanity figure skipped: no L1 in {case.token}", file=sys.stderr)
        return
    roi = trabecular_roi(label, 1, affine, structure, axial_axis)

    # Pick the sagittal axis: the voxel axis most aligned with world +X.
    sag_axis = int(np.argmax(np.abs(affine[0, :3])))
    # Slice through the L1 centroid.
    centroid = np.array(np.where(l1)).mean(axis=1).astype(int)
    sag_idx = int(centroid[sag_axis])

    def take(arr, idx, axis):
        slc = [slice(None)] * arr.ndim
        slc[axis] = idx
        return arr[tuple(slc)]

    ct_slice = take(ct, sag_idx, sag_axis)
    roi_slice = take(roi, sag_idx, sag_axis)
    l1_slice = take(l1, sag_idx, sag_axis)

    # Orient so superior is up: if axial axis (in remaining 2D) corresponds
    # to the second display axis, transpose; flip so +Z points up.
    remaining_axes = [a for a in range(3) if a != sag_axis]
    axial_in_2d = remaining_axes.index(axial_axis)
    if axial_in_2d == 1:
        ct_slice = ct_slice.T
        roi_slice = roi_slice.T
        l1_slice = l1_slice.T
    # +Z up: flip vertically if affine z-direction along axial_axis is negative.
    if affine[2, axial_axis] < 0:
        ct_slice = ct_slice[::-1, :]
        roi_slice = roi_slice[::-1, :]
        l1_slice = l1_slice[::-1, :]

    fig, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(ct_slice, cmap="gray", vmin=-200, vmax=400)
    ax.contour(l1_slice, levels=[0.5], colors="yellow", linewidths=0.8)
    if roi_slice.any():
        ax.contour(roi_slice, levels=[0.5], colors="red", linewidths=1.2)
    ax.set_title(f"{case.token}: L1 mask (yellow), eroded trabecular ROI (red)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default=DEFAULT_REPO,
                   help="HuggingFace dataset repo (default: sample dataset)")
    p.add_argument("--cache-dir", default=None,
                   help="HF cache dir (default: ~/.cache/huggingface)")
    p.add_argument("--output-dir", default="outputs", type=Path)
    p.add_argument("--limit", type=int, default=None,
                   help="Only process first N cases (for quick testing)")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading dataset metadata from {args.repo_id} ...")
    ds = CTSpinoPelvic1K.from_hub(repo_id=args.repo_id, cache_dir=args.cache_dir)
    # HU analysis needs vertebral labels — keep cases that have lumbar
    # segmentation (fused or spine_only). pelvic_native cases have no
    # spine and are skipped.
    cases = [c for c in ds.cases
             if c.config in ("fused", "spine_only") and c.n_lumbar_labels > 0]
    if args.limit:
        cases = cases[:args.limit]
    print(f"  {len(cases)} cases with lumbar labels "
          f"(configs: {sorted({c.config for c in cases})})")

    structure_cache: dict = {}
    all_rows: list[dict] = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case.token}")
        try:
            rows = analyze_case(case, structure_cache)
        except Exception as e:
            print(f"  error on {case.token}: {e}", file=sys.stderr)
            continue
        all_rows.extend(rows)

    if not all_rows:
        print("no rows produced", file=sys.stderr)
        return 1

    df = pd.DataFrame(all_rows)
    csv_path = args.output_dir / "hu_per_vertebra.csv"
    df.to_csv(csv_path, index=False)
    print(f"wrote {csv_path} ({len(df)} rows)")

    l1 = df[df.vertebra == "L1"]
    if not l1.empty:
        print(f"\nL1 summary across {len(l1)} cases:")
        print(f"  mean HU: {l1.mean_HU.mean():.1f} +/- {l1.mean_HU.std():.1f}")
        print(f"  range:   {l1.mean_HU.min():.1f} to {l1.mean_HU.max():.1f}")
        print(f"  classification counts: {l1.classification.value_counts().to_dict()}")

    fig_case = next((c for c in cases if (c.label_path).exists() or True), None)
    if fig_case is not None:
        try:
            make_sanity_figure(fig_case, args.output_dir / "sanity_check.png")
            print(f"wrote {args.output_dir / 'sanity_check.png'}")
        except Exception as e:
            print(f"sanity figure failed: {e}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
