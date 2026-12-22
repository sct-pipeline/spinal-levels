"""
Measure the lumbosacral cord lengths of the PAM50 template, with the same definitions as the Fudan/Balgrist analyses:
- L1-L5  : top edge of L1 to bottom edge of L5 (= top edge of S1)
- L1-tip : top edge of L1 to the conus tip
- S1-tip : top edge of S1 (= L5/S1 border) to the conus tip
- LSE-tip: lumbosacral enlargement (LSE) to the conus tip
- LSE-tip (label 59): alternative LSE at a fixed PAM50 slice (-lse-slice-alt, default 143, z = -490.34 mm, in L3),
  i.e., the custom "label 59" used in earlier work, with the tip at "label 60"
- LSE-tip (morphometric alignment): LSE of the PMJ-tip aligned CSA profiles of the PAM50 participants
  (PAM50-morphometric-alignment r20261028), mapped onto PAM50 by lse_morphometric_alignment.py (run it first;
  read from -lse-morpho-csv, the row is skipped if the file does not exist)
- S1-S5  : top edge of S1 to bottom edge of S5 (for reference; in PAM50 the bottom of S5 is the lowest cord slice)

Landmarks:
- Spinal levels from PAM50_spinal_levels.nii.gz (1-8 = C1-C8, 9-20 = T1-T12, 21-25 = L1-L5, 26-30 = S1-S5).
- Conus tip = center of the lowest slice of PAM50_cord.nii.gz (as in ../sacral-fudan, label-conus). This is the
  slice of "label 60" (conus) in PAM50_label_disc.nii.gz; the script checks that they agree.
- LSE = slice with the largest angle-corrected cord CSA (sct_process_segmentation on PAM50_cord.nii.gz) after a
  moving window average over ~15 mm (Büeler et al. 2024; same function as ../sacral-fudan/fudan_LSE_tip_length.py).
  The window is applied to the whole-cord CSA profile, but the maximum is searched only within L1-S5 (-lse-levels),
  as the whole-cord maximum is the cervical enlargement.

Length: arc length along the per-slice centroid centerline of PAM50_cord.nii.gz, with the same function as the Fudan
scripts (../sacral-fudan/fundan_sacral_length.py: arc_length_between). PAM50_centerline.nii.gz is not used because it
ends 7.5 mm above the lowest cord slice. PAM50 is a straightened template, so the lengths are close to the S-I extents.

Note: PAM50 is in its own normalized space, so the lengths are template lengths, not those of an average subject.

Input (-i): PAM50 folder (default: the PAM50 of the active SCT installation)
Output (-o, default: ~/data/spinal-levels/pam50):
- pam50_lumbosacral_lengths.csv : one row per length (name, from, to, length_mm)
- pam50_levels.csv              : length of each spinal level L1-S5 (S-I extent)
- pam50_csa_profile.png         : raw and smoothed CSA with the LSE, the L1/S1 tops and the tip marked
- pam50_csa_perslice.csv        : sct_process_segmentation per-slice output

Requires SCT (conda activate venv_sct).

Usage:
    python pam50_lumbosacral_lengths.py
    python pam50_lumbosacral_lengths.py -i ~/code/sct_v7.4/data/PAM50 -o ~/data/spinal-levels/pam50
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

from spinalcordtoolbox.image import Image   # noqa: E402
from spinalcordtoolbox.utils.sys import __data_dir__   # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sacral-fudan'))
from fundan_sacral_length import cord_centerline, arc_length_between   # noqa: E402
from fudan_LSE_tip_length import csa_per_slice, odd_window, WINDOW_MM   # noqa: E402

LEVEL_NAMES = ([f'C{i}' for i in range(1, 9)] + [f'T{i}' for i in range(1, 13)] +
               [f'L{i}' for i in range(1, 6)] + [f'S{i}' for i in range(1, 6)])   # value v -> LEVEL_NAMES[v - 1]


def level_value(name):
    return LEVEL_NAMES.index(name) + 1


def main():
    ap = argparse.ArgumentParser(description='Lumbosacral cord lengths (L1-L5, L1-tip, S1-tip, LSE-tip, S1-S5) of '
                                             'the PAM50 template.')
    ap.add_argument('-i', default=os.path.join(__data_dir__, 'PAM50'),
                    help='PAM50 folder (with template/). Default: PAM50 of the active SCT installation')
    ap.add_argument('-o', default=os.path.expanduser('~/data/spinal-levels/pam50'), help='Output folder')
    ap.add_argument('-window-mm', type=float, default=WINDOW_MM,
                    help=f'CSA moving window (mm), rounded to an odd number of slices. Default: {WINDOW_MM}')
    ap.add_argument('-lse-levels', default='L1:S5',
                    help='Spinal levels within which the LSE (max smoothed CSA) is searched. Default: L1:S5')
    ap.add_argument('-lse-slice-alt', type=int, default=143,
                    help='PAM50 slice of the alternative LSE ("label 59"). Default: 143 (z = -490.34 mm)')
    ap.add_argument('-lse-morpho-csv', default=None,
                    help='lse_morphometric_alignment.csv (PAM50 slice of the LSE of the PMJ-tip aligned profiles). '
                         'Default: <-o>/lse_morphometric_alignment.csv')
    args = ap.parse_args()

    tdir = os.path.join(os.path.expanduser(args.i), 'template')
    f_cord = os.path.join(tdir, 'PAM50_cord.nii.gz')
    f_levels = os.path.join(tdir, 'PAM50_spinal_levels.nii.gz')
    os.makedirs(args.o, exist_ok=True)

    cord = Image(f_cord).change_orientation('RPI')
    lev = Image(f_levels).change_orientation('RPI')
    dz = float(cord.dim[6])
    up = np.sign(cord.transfo_pix2phys([[0, 0, 1]])[0][2] - cord.transfo_pix2phys([[0, 0, 0]])[0][2])

    z_0 = float(cord.transfo_pix2phys([[0, 0, 0]])[0][2])
    z_1 = float(cord.transfo_pix2phys([[0, 0, 1]])[0][2])

    def z_center(k):        # world z of (possibly fractional) slice k
        return z_0 + k * (z_1 - z_0)

    def level_slices(v):
        ks = np.nonzero((lev.data == v).any(axis=(0, 1)))[0]
        return ks.min(), ks.max()

    def top_edge(v):        # superior edge of level v
        return z_center(level_slices(v)[1]) + up * dz / 2

    def bottom_edge(v):     # inferior edge of level v
        return z_center(level_slices(v)[0]) - up * dz / 2

    # Conus tip: center of the lowest cord slice
    k_cord = np.nonzero(cord.data.any(axis=(0, 1)))[0]
    k_tip = k_cord.min() if up > 0 else k_cord.max()
    z_tip = z_center(k_tip)
    disc = Image(os.path.join(tdir, 'PAM50_label_disc.nii.gz')).change_orientation('RPI')
    k_60 = np.argwhere(disc.data == 60)
    if len(k_60) and int(k_60[0][2]) != k_tip:
        print(f'WARNING: label 60 (slice {int(k_60[0][2])}) differs from the lowest cord slice ({k_tip})')

    # LSE: max of the smoothed whole-cord CSA within the given levels
    csa = csa_per_slice(f_cord, os.path.join(args.o, 'pam50_csa_perslice.csv'))
    n_win = odd_window(args.window_mm, dz)
    sl = csa['slice'].to_numpy()
    smooth = (pd.Series(csa['csa'].to_numpy(), index=sl).reindex(np.arange(sl.min(), sl.max() + 1))
              .rolling(n_win, center=True, min_periods=n_win).mean())
    lv_lo, lv_hi = [level_value(s) for s in args.lse_levels.split(':')]
    k_lo, k_hi = level_slices(lv_hi)[0], level_slices(lv_lo)[1]   # slices spanned by the search levels
    search = smooth.loc[min(k_lo, k_hi):max(k_lo, k_hi)].dropna()
    k_lse = int(search.idxmax())
    z_lse = z_center(k_lse)
    def level_at(k):
        s = lev.data[:, :, k]
        return LEVEL_NAMES[int(np.bincount(s[s > 0].astype(int)).argmax()) - 1]

    lse_level = level_at(k_lse)
    k_alt = args.lse_slice_alt
    z_alt = z_center(k_alt)

    c = cord_centerline(f_cord)
    L1, L5, S1, S5 = (level_value(s) for s in ('L1', 'L5', 'S1', 'S5'))
    bounds = {'L1-L5': ('top of L1', top_edge(L1), 'bottom of L5', bottom_edge(L5)),
              'L1-tip': ('top of L1', top_edge(L1), 'conus tip', z_tip),
              'S1-tip': ('top of S1', top_edge(S1), 'conus tip', z_tip),
              'LSE-tip': (f'LSE (slice {k_lse}, {lse_level})', z_lse, 'conus tip', z_tip),
              'LSE-tip (label 59)': (f'label 59 (slice {k_alt}, {level_at(k_alt)})', z_alt, 'label 60', z_tip),
              'S1-S5': ('top of S1', top_edge(S1), 'bottom of S5', bottom_edge(S5))}
    f_morpho = args.lse_morpho_csv or os.path.join(args.o, 'lse_morphometric_alignment.csv')
    k_m = None
    if os.path.isfile(f_morpho):
        k_m = float(pd.read_csv(f_morpho)['pam50_slice'].iloc[0])
        bounds['LSE-tip (morphometric alignment)'] = (
            f'LSE, PMJ-tip aligned profiles (slice {k_m:.1f}, {level_at(int(round(k_m)))})', z_center(k_m),
            'conus tip', z_tip)
    else:
        print(f'NOTE: {f_morpho} not found; skipping the morphometric-alignment LSE')
    rows = []
    for name, (a, za, b, zb) in bounds.items():
        length, _ = arc_length_between(c, za, zb)
        rows.append({'length': name, 'from': a, 'to': b, 'z_from_mm': round(za, 2), 'z_to_mm': round(zb, 2),
                     'length_mm': round(length, 2)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.o, 'pam50_lumbosacral_lengths.csv'), index=False)

    levels = pd.DataFrame([{'level': LEVEL_NAMES[v - 1], 'length_mm': round(top_edge(v) - bottom_edge(v), 2)}
                           for v in range(L1, S5 + 1)])
    levels.to_csv(os.path.join(args.o, 'pam50_levels.csv'), index=False)

    # QC figure: CSA profile in the lumbosacral region
    z_all = np.array([z_center(k) for k in sl])
    sel = z_all <= top_edge(level_value('T10'))
    fig, ax = plt.subplots(figsize=(5, 6))
    ax.plot(csa['csa'].to_numpy()[sel], z_all[sel], color='0.6', lw=1, label='CSA per slice of the current PAM50 cord mask')
    ax.plot(smooth.reindex(sl).to_numpy()[sel], z_all[sel], color='#2a78d6', lw=2,
            label=f'CSA moving average ({n_win} slices = {n_win * dz:.1f} mm)')
    ax.axhline(z_lse, color='#d62728', ls='--',
               label=f'LSE, max smoothed CSA (slice {k_lse}, {lse_level}): current PAM50')
    if k_m is not None:
        ax.axhline(z_center(k_m), color='#2ca02c', ls='--',
                   label=f'LSE, PMJ-tip alignment (slice {k_m:.1f}, {level_at(int(round(k_m)))}): updated PAM50')
    ax.axhline(z_alt, color='#ffbf00', ls='--',
               label=f'LSE, label 59 (slice {k_alt}, {level_at(k_alt)}): Büeler et al. 2024')
    ax.axhline(top_edge(L1), color='0.3', ls=':', label='Top of L1')
    ax.axhline(top_edge(S1), color='0.3', ls='-.', label='Top of S1')
    ax.axhline(z_tip, color='k', ls='-', lw=0.8, label='Conus tip')
    ax.set_xlabel('Cord CSA [mm²]')
    ax.set_ylabel('PAM50 S-I coordinate [mm]')
    ax.set_title('Current PAM50 (SCT) lumbosacral cord', fontsize=10)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(os.path.join(args.o, 'pam50_csa_profile.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f'PAM50: {f_cord}')
    print(out[['length', 'from', 'to', 'length_mm']].to_string(index=False))
    print('\nSpinal levels [mm]: ' + ', '.join(f'{r.level} {r.length_mm:.1f}' for r in levels.itertuples()))
    print(f'\nSaved to {args.o}')


if __name__ == '__main__':
    main()
