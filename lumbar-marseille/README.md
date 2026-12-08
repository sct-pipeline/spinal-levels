# Lumbar Marseille

Lumbar spinal cord length (top of L1 to bottom of L5) from the L1–L5 spinal level masks shared by Sergio
(`~/data/spinal-levels/lumbar-marseille/from_Sergio_2026-12-07/spinal_levels_L1-L5`), used in the combined lumbar
figures, and earlier from manual rootlets and spinal cord segmentations
(`~/data/data.neuro.polymtl.ca/lumbar-marseille/derivatives/labels`, 7 subjects; no longer used in the figures).

| Script | What it does |
|---|---|
| `rootlets_to_spinal_levels.py` | Spinal levels L1–L5 from the rootlets ZEP (Zone of Entry of the rootlets), following the SOP Rootlet segmentation (Balgrist Campus, v1.0 2026). Rootlet values follow the SCT convention (L1 = 21, ..., L5 = 25, S1 = 26). Not used in the figures anymore. |
| `lumbar_length_along_centerline.py` | Length from the top of L1 to the bottom of L5 along the spinal cord centerline from the rootlets-based levels. Not used in the figures anymore. |
| `lumbar_length_along_centerline_levels.py` | Length from the top of L1 to the bottom of L5 along the spinal cord centerline (same measurement as `lumbar-epfl/lumbar_length_along_centerline.py`), from the L1–L5 level masks shared by Sergio (`from_Sergio_2026-12-07/spinal_levels_L1-L5`, 30 subjects, ses-SPpre T2w; `-image-type acq-zoomit_T2w` for the ZOOMit); centerline fitted to the union of the L1–L5 masks. **T2w used in the combined lumbar figures.** |
| `compare_t2w_zoomit.py` | L1–L5 length T2w vs. ZOOMit: scatter plot with the identity line and Bland–Altman plot. |
| `compare_jan_vs_sergio.py` | L1–L5 length Jan's vs. Sergio's (`L1_L5_length_mm`): scatter plot with the identity line, largest differences labelled. |
| `compare_centerline_fitting.py` | Centerline fitting (bspline vs. polyfit vs. linear) on the L1–L5 masks: A-P/R-L profiles, lengths vs. Sergio's, and a sagittal T2w QC figure (`centerline_fitting/`). |

Sergio's L1–L5 level masks (2026-12-07, used in the combined figures):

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

Rootlets (7 subjects, no longer used in the figures):

```bash
python rootlets_to_spinal_levels.py -i ~/data/data.neuro.polymtl.ca/lumbar-marseille/derivatives/labels -ofolder ~/data/spinal-levels/lumbar-marseille
python lumbar_length_along_centerline.py -i ~/data/spinal-levels/lumbar-marseille
```

Note: `lumbar_length_along_centerline.py` (rootlets) has not been rerun since `participants.tsv` got one row per
session; it would need a session filter for the merge.

## Left/right ZEP discrepancy

The L1–L5 length depends only on two ZEPs: the top of L1 (ZEP-L1) and the bottom of L5 (one slice above ZEP-S1).

The ZEP-L1 and ZEP-S1 differ between the left and right side by up to 21 slices (0.5 mm slices). Length (number of
slices × 0.5 mm; within ~0.5 mm of the centerline length) using the left-side ZEPs only vs. the right-side ZEPs only:

| Subject | ZEP-L1 L/R diff [slices] | ZEP-S1 L/R diff [slices] | Left only [mm] | Right only [mm] | Used [mm] | Left − right [mm] |
|---|---|---|---|---|---|---|
| sub-CTS04 | 9 | 4 | 41.5 | 35.0 | 38.5 | 6.5 (17%) |
| sub-CTS05 | 1 | 0 | 36.0 | 35.5 | 36.1 | 0.5 (1%) |
| sub-CTS09 | 6 | 5 | 49.0 | 48.5 | 48.5 | 0.5 (1%) |
| sub-CTS10 | 12 | 4 | 35.0 | 39.0 | 37.0 | −4.0 (−11%) |
| sub-CTS14 | 7 | 8 | 49.0 | 48.5 | 49.0 | 0.5 (1%) |
| sub-CTS15 | 21 | 6 | 34.5 | 42.0 | 38.6 | −7.5 (−20%) |
| sub-CTS20 | 8 | 20 | 52.5 | 38.5 | 45.6 | 14.0 (31%) |

- **To be checked (4–14 mm, 11–31%):** the length depends on the side used (the reported length is roughly the middle of the two):
    - sub-CTS20: ZEP-S1 (20 slices)
    - sub-CTS15: ZEP-L1 (21 slices)
    - sub-CTS10: ZEP-L1 (12 slices)
    - sub-CTS04: ZEP-L1 (9 slices)
