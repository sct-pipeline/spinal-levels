# Lumbar Marseille

Lumbar spinal cord length (top of L1 to bottom of L5) from the L1–L5 spinal level masks shared by Sergio
(`~/data/spinal-levels/lumbar-marseille/from_Sergio_2026-12-07/spinal_levels_L1-L5`).

The earlier, rootlets-based version (spinal levels from the manual rootlets ZEP, 7 subjects) is no longer used in the
figures; its scripts and notes are in [`archive_rootlets/`](archive_rootlets/README.md).

| Script | What it does |
|---|---|
| `lumbar_length_along_centerline_levels.py` | Length from the top of L1 to the bottom of L5 along the spinal cord centerline (same measurement as `lumbar-epfl/lumbar_length_along_centerline.py`), from the L1–L5 level masks shared by Sergio (`from_Sergio_2026-12-07/spinal_levels_L1-L5`, 30 subjects, ses-SPpre T2w; `-image-type acq-zoomit_T2w` for the ZOOMit); centerline fitted to the union of the L1–L5 masks. **T2w used in the combined lumbar figures.** |
| `compare_t2w_zoomit.py` | L1–L5 length T2w vs. ZOOMit: scatter plot with the identity line and Bland–Altman plot. |
| `compare_jan_vs_sergio.py` | L1–L5 length Jan's vs. Sergio's (`L1_L5_length_mm`): scatter plot with the identity line, largest differences labelled. |
| `compare_centerline_fitting.py` | Centerline fitting (bspline vs. polyfit vs. linear) on the L1–L5 masks: A-P/R-L profiles, lengths vs. Sergio's, and a sagittal T2w QC figure (`centerline_fitting/`). |

```bash
python lumbar_length_along_centerline_levels.py -i ~/data/spinal-levels/lumbar-marseille/from_Sergio_2026-12-07/spinal_levels_L1-L5
python ../lumbar-combined/combine_lumbar_lengths.py
python ../lumbar-combined/combine_lumbar_lengths.py -sort-by length
```

All lumbar length scripts (Marseille, EPFL, Balgrist) fit the centerline with **polyfit**. Fitted only to the short
L1–L5 masks, the bspline follows the jagged mask edge (sub-voxel wiggles, hooks at the ends) and adds 4.0 ± 2.0 mm
(up to 8.5 mm) to the length; on the EPFL and Balgrist whole-cord masks, bspline and polyfit agree within 0.1 mm
(`compare_centerline_fitting.py`, figures in `~/data/spinal-levels/lumbar-marseille/centerline_fitting/`).

The top of L1 and the bottom of L5 are where the centerline enters L1 and leaves L5 (all lumbar scripts). The partial
end slices, where the oblique level boundary (tilted cord on the sagittal T2w) covers only a part of the cord, are
therefore ignored; counting them would add ~0.7 mm here. For EPFL and Balgrist (axial level boundaries) this gives the
same lengths as the most superior/inferior slice of the level.

Jan's length (T2w) − Sergio's own `L1_L5_length_mm` (`analysis/distances_per_subject.tsv`) = +0.1 ± 0.4 mm
[−0.4, +0.9] (`compare_jan_vs_sergio.py`). Both values are in `lumbar_length_L1-L5_along_centerline_levels.csv`.

### T2w (sagittal) vs. ZOOMit (axial)

```bash
python lumbar_length_along_centerline_levels.py -i ~/data/spinal-levels/lumbar-marseille/from_Sergio_2026-12-07/spinal_levels_L1-L5 -image-type acq-zoomit_T2w
python compare_t2w_zoomit.py
```

27 subjects have both (no ZOOMit for sub-CTS07, sub-CTS08, sub-CTS19; ZOOMit from ses-SPanat/ses-SPpost for sub-CTS10,
sub-CTS22, sub-CTS23; L1 and L5 inside the ZOOMit field of view for all). ZOOMit − T2w = +0.0 ± 0.3 mm
[−0.6, +0.6], 95% limits of agreement [−0.6, +0.7], r = 1.00. The T2w is used (default).

All scripts computing the length require SCT (`conda activate venv_sct`); the comparison scripts run in the `stats`
environment. `participants.tsv` has the sex and height per session (the ses-SPpre values are used).
