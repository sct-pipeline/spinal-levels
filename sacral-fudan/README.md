# Sacral Fudan

Sacral spinal cord length from the top of the **S1** spinal level to the **conus medullaris** tip, measured
**along the cord centerline**, for the Fudan (Shanghai) lumbar cohort. Same metric as
[`../sacral-balgrist`](../sacral-balgrist), so the numbers are comparable across cohorts. Unlike Balgrist, the Fudan
dataset does not ship a localizer centerline; it ships manual cord contours, so the centerline substrate differs.

## Method

1. **Centerline.** Per-axial-slice centroid of the CISS cord segmentation
   (`derivatives/labels/sub-*/anat/sub-*_label-SC_seg.nii.gz`, rasterized from the manual `cord_*` contours); it
   reaches the conus.
2. **Bounds.** Top of S1 and conus points (`derivatives/labels/sub-*/anat/sub-*_label-{S1top,conus}.mrk.json`), written by
   `../lumbar-fudan/lumbar_fudan_L1-L5_length.py`: top of S1 = L5/S1 border = top edge of the slice with the S1
   nerve-root entry (most superior S1 nerve-root point), i.e., the bottom of L5 used for the L1–L5 length; conus =
   lowest slice of the cord segmentation.
3. **Corrected bounds (optional).** If a corrected point exists in a `new/` subfolder of a subject's labels folder (`sub-*/anat/new/`), the
   length script uses it instead and records the choice in the `S1top_source` / `conus_source` columns. No `new/`
   folders exist at the moment.
4. **Length.** The centerline x, y are smoothed and the arc length is taken between the two world-Z levels, with
   exact interpolation at each level (same as `../sacral-balgrist`).
5. **Correlation.** `correlation_length_height.py` correlates the length with subject height, coloured by sex,
   reporting the Spearman rank correlation (rho with 95 % CI) and a least-squares linear fit, same style as the
   other cohorts.

## Scripts

| Script | What it does |
|---|---|
| `fundan_sacral_length.py` | Build the per-slice centroid centerline, read the S1-top and conus bounds (`new/` preferred when present) and measure the S1-to-conus length along the centerline -> `fundan_sacral_length.csv`. Needs only numpy / pandas / nibabel (no SCT). |
| `correlation_length_height.py` | Correlation between the sacral S1-conus length and subject height, using the shared figure `../visualisation_utils.py` (`plot_correlation`: sex by color, dataset by marker, linear fit + 95 % CI, Spearman rho [95 % CI]), so the figure matches the cervical and combined panels. |
| `fudan_LSE_tip_length.py` | Length from the lumbosacral enlargement (LSE) to the conus tip along the centroid centerline. LSE = slice with the largest cord CSA (`sct_process_segmentation`, angle-corrected) after a ~15 mm moving average (SCmax,mw of Büeler et al. 2024, PLOS ONE; their preferred GMmax,mw needs a GM segmentation, not available here). Tip = the same conus bound as the S1-tip length. Also computes the L1-tip length on the same centerline. Writes per-subject CSA profile QC figures -> `LSE_tip_length/fudan_LSE_tip_length.csv`. Needs SCT. |
| `correlation_LSE_tip.py` | Correlation between the LSE-tip length and the L1-L5, L1-tip and S1-tip lengths for Fudan and Balgrist: one-row figure (A: L1-L5, B: L1-tip, C: S1-tip; dataset by marker, Spearman rho pooled) -> `sacral_combined/figure_correlation_LSE-tip_combined_fudan_balgrist.png`. |

```bash
python fudan_LSE_tip_length.py -i <fudan root>
python correlation_LSE_tip.py   # default input/output paths under ~/data/spinal-levels
python fundan_sacral_length.py -i <fudan dataset root>
python correlation_length_height.py -i <fudan root>/sacral_length/fundan_sacral_length.csv
```

## Notes

- The subject sex and height are read from the dataset's L1-L5 demographics table and carried into the CSV.
