# Cord length on the whole-spine localizer

Spinal cord length (PMJ to conus) measured on the whole-spine sagittal localizer for the Balgrist dataset (`*_acq-localizerSag_T2w`).

Requires the SCT conda environment (`conda activate venv_sct`). See each script's docstring for usage.

| Script | What it does |
|---|---|
| `01_label_centerline_pmj_conus.sh` | Interactive labeling per subject: manual centerline, PMJ (label 50) and conus (label 60), plus sagittal QC. Labels are saved to `derivatives/labels`. |
| `01a_place_conus_from_ciss.py` | Called by `01`: places the conus on the centerline at a known S-I level (e.g., from the CISS image). |
| `01b_merge_labels_for_qc.py` | Called by `01`: merges the centerline, PMJ and conus into one file for a single QC entry. |
| `02_compute_cord_length.py` | Computes the cord length along the centerline between the PMJ and the conus → `cord_length.csv`. |
| `03_correlation_cord_length.py` | Compares the cord length with body height and cervical/lumbar spinal level lengths; produces figures. |
| `04_stats_cord_length.py` | Statistics: descriptive, female vs. male, correlation with height, and sex/dataset/height linear models. |
