"""
Compute the length of the spinal cord from the lumbosacral enlargement (LSE) landmark to the conus medullaris tip,
along the cord centerline, for the Fudan (Shanghai) lumbar cohort.

LSE landmark (after Büeler et al. 2024, PLOS ONE, https://doi.org/10.1371/journal.pone.0301449):
    The paper compares four definitions (largest SC or GM cross-sectional area (CSA), with or without a moving
    window average over 3 adjacent 5-mm slices = 15 mm) and recommends GMmax,mw. The Fudan dataset has no gray
    matter segmentation, so the SC-based variant is used: SCmax,mw = the axial slice with the largest spinal cord
    CSA after a moving window average spanning ~15 mm (odd number of slices, so no interpolation is needed; e.g.,
    7 slices at 2.0 mm, 9 slices at 1.8 mm). The CSA is the angle-corrected per-slice CSA from
    sct_process_segmentation. Slices where the full window does not fit within the cord mask are not considered.
Tip:
    The conus bound already used for the S1-to-conus length (sacral_length/bounds/sub-*/[new/]sub-*_conus.mrk.json;
    new/ preferred), so the LSE-tip and S1-tip lengths share the same tip. This bound is the lowest slice of the cord
    segmentation. (The paper extrapolated the CSA curve to zero because of its 5-mm slices.)
Length:
    Arc length along the per-slice centroid centerline of the cord mask (10 mm moving average), between the world-Z
    levels of the LSE slice and the tip, using the same function as fundan_sacral_length.py. The L1-tip length
    (L1 top from derivatives/L1-L5/L1-L5_lengths.csv, column L1top_z_mm) is computed on the same centerline.

Input (-i: Fudan dataset root):
- derivatives/cord_seg_from_markers/sub-*/sub-*_cord_seg.nii.gz
- sacral_length/bounds/sub-*/[new/]sub-*_conus.mrk.json
- derivatives/L1-L5/L1-L5_lengths.csv                              # sex, height_cm, ..., L1top_z_mm

Output (-o, default <-i>/LSE_tip_length):
- fudan_LSE_tip_length.csv : subject, sex, height_cm, age, weight_kg, length_LSE-conus_centerline_mm,
  length_L1-conus_centerline_mm, LSE slice, LSE world Z, smoothed max CSA, window, QC columns
- csa/sub-*_csa_perslice.csv : sct_process_segmentation per-slice output
- qc/sub-*_csa_profile.png   : raw and smoothed CSA vs world Z with the LSE and the tip marked

The script requires the SCT conda environment:
    source ${SCT_DIR}/python/etc/profile.d/conda.sh
    conda activate venv_sct

Example:
    python fudan_LSE_tip_length.py -i ~/data/spinal-levels/sacral_fudan
"""

import os
import sys
import glob
import argparse
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

from spinalcordtoolbox.image import Image   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fundan_sacral_length import resolve_bound, mrk_pos, cord_centerline, arc_length_between, SMOOTH_MM  # noqa: E402

DEFAULT_ROOT = os.path.expanduser('~/data/spinal-levels/sacral_fudan')
LENGTH_COL = 'length_LSE-conus_centerline_mm'
L1_LENGTH_COL = 'length_L1-conus_centerline_mm'
WINDOW_MM = 15   # Büeler et al. 2024: 3 adjacent 5-mm slices


def csa_per_slice(cord_file, out_csv):
    """Angle-corrected CSA per axial slice with sct_process_segmentation -> dataframe (slice, csa)."""
    if not os.path.exists(out_csv):
        subprocess.run(['sct_process_segmentation', '-i', cord_file, '-perslice', '1', '-angle-corr', '1',
                        '-o', out_csv, '-v', '0'], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    df = pd.read_csv(out_csv)
    df = df[['Slice (I->S)', 'MEAN(area)']].rename(columns={'Slice (I->S)': 'slice', 'MEAN(area)': 'csa'})
    return df.dropna().sort_values('slice').reset_index(drop=True)


def odd_window(window_mm, slice_thickness):
    """Odd number of slices closest to window_mm (at least 1)."""
    n = window_mm / slice_thickness
    return max(1, int(2 * round((n - 1) / 2) + 1))


def lse_slice(csa, n_win):
    """
    LSE = slice with the largest moving-window-averaged CSA. Only slices whose full window lies within the cord
    mask (contiguous slices) are considered.
    :return: (lse_slice_index, smoothed_csa_at_lse, smoothed series aligned with csa['slice'])
    """
    sl = csa['slice'].to_numpy()
    full = pd.Series(csa['csa'].to_numpy(), index=sl).reindex(np.arange(sl.min(), sl.max() + 1))
    smooth = full.rolling(n_win, center=True, min_periods=n_win).mean()   # NaN where any slice is missing
    k = int(smooth.idxmax())
    return k, float(smooth.loc[k]), smooth.reindex(sl).to_numpy()


def slice_world_z(im_rpi, k):
    """World Z (mm) of the cord centroid on RPI slice k."""
    ii, jj = np.nonzero(im_rpi.data[:, :, k] > 0)
    return float(im_rpi.transfo_pix2phys([[ii.mean(), jj.mean(), k]])[0][2])


def plot_profile(sub, csa, smooth, z_slices, z_lse, z_tip, n_win, fname):
    fig, ax = plt.subplots(figsize=(5, 6))
    ax.plot(csa['csa'], z_slices, color='0.6', lw=1, marker='.', ms=3, label='CSA per slice')
    ax.plot(smooth, z_slices, color='#2a78d6', lw=2, label=f'Moving average ({n_win} slices)')
    ax.axhline(z_lse, color='#d62728', ls='--', label='LSE (max smoothed CSA)')
    ax.axhline(z_tip, color='black', ls=':', label='Conus tip')
    ax.set_xlabel('Cord CSA [mm²]')
    ax.set_ylabel('World Z [mm]')
    ax.set_title(f'{sub}: LSE-tip = {abs(z_lse - z_tip):.1f} mm (Z difference)', fontsize=10)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Compute the Fudan cord length from the lumbosacral enlargement (LSE, '
                                             'slice with the largest smoothed cord CSA) to the conus tip along the '
                                             'cord centerline.')
    ap.add_argument('-i', default=DEFAULT_ROOT, help=f'Fudan dataset root. Default: {DEFAULT_ROOT}')
    ap.add_argument('-o', default=None, help='Output folder. Default: <-i>/LSE_tip_length')
    ap.add_argument('-window-mm', type=float, default=WINDOW_MM,
                    help=f'CSA moving window (mm), rounded to an odd number of slices. Default: {WINDOW_MM}')
    ap.add_argument('-smooth', type=int, default=SMOOTH_MM,
                    help=f'Centroid centerline moving average (mm). Default: {SMOOTH_MM}')
    args = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(args.i))
    bounds_dir = os.path.join(root, 'sacral_length', 'bounds')
    cord_dir = os.path.join(root, 'derivatives', 'cord_seg_from_markers')
    demo_csv = os.path.join(root, 'derivatives', 'L1-L5', 'L1-L5_lengths.csv')
    out_dir = os.path.abspath(os.path.expanduser(args.o)) if args.o else os.path.join(root, 'LSE_tip_length')
    dir_csa, dir_qc = os.path.join(out_dir, 'csa'), os.path.join(out_dir, 'qc')
    os.makedirs(dir_csa, exist_ok=True)
    os.makedirs(dir_qc, exist_ok=True)
    demo = pd.read_csv(demo_csv).set_index('subject')

    rows = []
    for d in sorted(glob.glob(os.path.join(cord_dir, 'sub-*'))):
        sub = os.path.basename(d)
        cord = os.path.join(d, f'{sub}_cord_seg.nii.gz')
        tip_file, tip_src = resolve_bound(bounds_dir, sub, 'conus')
        if not os.path.exists(cord) or tip_file is None:
            print(f'  skip {sub}: missing cord_seg or conus bound')
            continue

        im = Image(cord).change_orientation('RPI')
        thickness = round(float(im.dim[6]), 3)
        n_win = odd_window(args.window_mm, thickness)
        csa = csa_per_slice(cord, os.path.join(dir_csa, f'{sub}_csa_perslice.csv'))
        k_lse, csa_lse, smooth = lse_slice(csa, n_win)
        z_slices = np.array([slice_world_z(im, int(k)) for k in csa['slice']])
        z_lse = slice_world_z(im, k_lse)
        z_tip = mrk_pos(tip_file)[2]

        centerline = cord_centerline(cord)
        length, extrap = arc_length_between(centerline, z_lse, z_tip, smooth_mm=args.smooth)

        # L1-tip on the same centerline
        z_l1 = demo.loc[sub, 'L1top_z_mm'] if sub in demo.index else np.nan
        if np.isfinite(z_l1):
            length_l1, extrap_l1 = arc_length_between(centerline, z_l1, z_tip, smooth_mm=args.smooth)
        else:
            length_l1, extrap_l1 = np.nan, np.nan

        # QC: LSE should lie above the tip and not at the edge of the searchable range
        half = n_win // 2
        at_edge = k_lse in (csa['slice'].min() + half, csa['slice'].max() - half)
        flags = []
        if z_lse <= z_tip:
            flags.append('LSE below tip')
        if at_edge:
            flags.append('LSE at edge of cord mask')
        if max(extrap, 0 if np.isnan(extrap_l1) else extrap_l1) > 3:
            flags.append('centerline extrapolated > 3 mm')

        plot_profile(sub, csa, smooth, z_slices, z_lse, z_tip, n_win, os.path.join(dir_qc, f'{sub}_csa_profile.png'))
        print(f'{sub}: LSE slice {k_lse} (Z {z_lse:.1f} mm, CSA {csa_lse:.1f} mm2, window {n_win} x {thickness} mm), '
              f'LSE-tip {length:.1f} mm, L1-tip {length_l1:.1f} mm' + (f'  <-- {"; ".join(flags)}' if flags else ''))

        p = demo.loc[sub] if sub in demo.index else {}
        rows.append({'subject': sub, 'sex': p.get('sex', np.nan), 'height_cm': p.get('height_cm', np.nan),
                     'age': p.get('age', np.nan), 'weight_kg': p.get('weight_kg', np.nan),
                     LENGTH_COL: round(length, 2), L1_LENGTH_COL: round(length_l1, 2),
                     'LSE_slice': k_lse, 'LSE_z_mm': round(z_lse, 2), 'tip_z_mm': round(z_tip, 2),
                     'LSE_csa_smoothed_mm2': round(csa_lse, 2), 'csa_window_slices': n_win,
                     'slice_thickness_mm': thickness, 'centerline_extrap_mm': round(extrap, 2),
                     'L1_centerline_extrap_mm': round(extrap_l1, 2), 'conus_source': tip_src,
                     'qc_flags': '; '.join(flags)})
    if not rows:
        raise FileNotFoundError(f'No cord_seg / conus bounds found under {root}.')

    df = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, 'fudan_LSE_tip_length.csv')
    df.to_csv(out_csv, index=False)
    L = df[LENGTH_COL]
    print(f'\n{len(df)} subjects, LSE-tip {L.mean():.1f} +/- {L.std():.1f} mm (range {L.min():.0f}-{L.max():.0f}). '
          f'-> {out_csv}')
    print('Run correlation_LSE_tip.py on this CSV for the correlation figures.')


if __name__ == '__main__':
    main()
