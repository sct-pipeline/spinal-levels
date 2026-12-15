# Lumbar Fudan

Lumbar spinal cord length from the top of L1 to the bottom of L5, measured **along the cord centerline**, for the
Fudan (Shanghai) lumbar dataset. Unlike the Balgrist and EPFL cohorts, the Fudan dataset does not ship a per-level
`*_spinallevels_dseg.nii.gz`; it ships Slicer markups (a cord contour per CISS slice and nerve-root points), so the
length script builds the inputs it needs from those markups and then uses the **same centerline measurement** as
[`../lumbar-epfl`](../lumbar-epfl) / [`../lumbar-balgrist`](../lumbar-balgrist) (`-metric top-bottom`), making the
Fudan numbers comparable to the other cohorts.

## Method

1. **Cord mask.** The `cord_*` closed-curve markers (one closed contour per CISS axial slice) are rasterized onto
   the CISS grid → binary cord mask.
2. **End boundaries** (superior-inferior axis), each at the rootlet zone of entry (ZEP) on the cord:
   the most superior point of the L/R `nerveroots_<level>` markers; the boundary is the top edge of the CISS slice
   containing it:
   - L1 top = top edge of the L1-ZEP slice;
   - L5/S1 border = top edge of the S1-ZEP slice, so L5 ends where S1 starts (bottom of L5 = top of S1, as in the
     contiguous Balgrist spinal-level segmentation).
   No manual points are needed: everything is derived from the source dataset.
3. **Length.** A labeled segmentation is built (whole cord = 2, value 1 on the L1-top slice, value 5 on the
   L5-bottom slice) and the centerline is fitted with SCT (`ParamCenterline`, bspline, smooth = 30). The length is
   the arc length of the centerline between the two end slices (both included).
4. **Correlation.** `correlation_length_height.py` correlates the length with subject height, coloured by sex,
   reporting the Spearman rank correlation (ρ with 95 % CI) and a least-squares linear fit (visual guide), same
   style as the other cohorts.

## Scripts

| Script | What it does |
|---|---|
| `lumbar_fudan_L1-L5_length.py` | Build the cord mask + boundaries from the Slicer markups and measure the L1–L5 length along the centerline → `L1-L5_lengths.csv`. |
| `correlation_length_height.py` | Correlation between the L1–L5 length and subject height, by sex. |
| `utils.py` | Shared plotting style and statistics (mirrors `../lumbar-balgrist/utils.py`). |

```bash
python lumbar_fudan_L1-L5_length.py -i <hc-lumbar-shanghai> -o <lumbar_fudan>/derivatives
python correlation_length_height.py -i <lumbar_fudan>/derivatives/L1-L5/L1-L5_lengths.csv
```

`lumbar_fudan_L1-L5_length.py` requires SCT (`conda activate venv_sct`). It reads the CISS images, the Slicer
markups and `participants.tsv` (sex, age, height, weight) from the source dataset (`hc-lumbar-shanghai`); the sex,
age, height and weight are carried into `L1-L5_lengths.csv`.

Layout of the derivatives folder (`-o`, BIDS-like), all written by `lumbar_fudan_L1-L5_length.py`:
- `labels/sub-*/anat/`: labels derived from the manual Slicer markups
  - `sub-*_label-SC_seg.nii.gz`: cord mask rasterized from the `cord_*` contours (also used by `../sacral-fudan`)
  - `sub-*_label-{S1top,conus}.mrk.json`: S1-top and conus points used by `../sacral-fudan`
- `L1-L5/`: outputs of `lumbar_fudan_L1-L5_length.py`
  - `L1-L5_lengths.csv` / `.xlsx`
  - `sub-*/anat/sub-*_label-L1L5_dseg.nii.gz` (cord = 2, L1-top slice = 1, L5-bottom slice = 5; not a per-level
    segmentation) and `sub-*/anat/sub-*_centerline.nii.gz`, for visual QC.

### Two-step pipeline

Only `lumbar_fudan_L1-L5_length.py` reads the source dataset; all other Fudan scripts read its outputs:

```
hc-lumbar-shanghai (source: CISS, Slicer markups, participants.tsv)
        │  lumbar_fudan_L1-L5_length.py
        ▼
<lumbar_fudan>/derivatives
   ├─ labels/   (cord mask, S1 top, conus)  ──► ../sacral-fudan/fundan_sacral_length.py, fudan_LSE_tip_length.py
   └─ L1-L5/L1-L5_lengths.csv/.xlsx         ──► ../sacral-fudan/fudan_LSE_tip_length.py (L1 top, sex, height),
                                                ../sacral-fudan/correlation_LSE_tip.py,
                                                ../lumbar-combined/combine_lumbar_lengths.py,
                                                ../demographics_across_datasets.py
```

The derivatives contain no manual information: they can be deleted and recreated exactly by re-running
`lumbar_fudan_L1-L5_length.py`. They are kept (rather than recomputed in every script) so that the cord mask is
rasterized once and the masks and centerlines can be checked visually (e.g., `ff`). The sacral scripts read them via
`<sacral_fudan>/derivatives`, a symlink to `<lumbar_fudan>/derivatives`.
