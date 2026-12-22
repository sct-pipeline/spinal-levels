"""
Sagittal view of the PAM50 lumbosacral cord: PAM50_t2 midsagittal slice with the spinal levels
(PAM50_spinal_levels.nii.gz, T12-S5) overlaid, and the landmarks used by pam50_lumbosacral_lengths.py marked:
top of L1, bottom of L5 (= top of S1), LSE (max smoothed CSA, "label 59", and the LSE of the PMJ-tip aligned CSA
profiles of the PAM50 participants, if computed), and the conus tip ("label 60").

The landmark positions are read from the CSV written by pam50_lumbosacral_lengths.py (run it first).

Input (-i): PAM50 folder (default: the PAM50 of the active SCT installation)
         (-lengths): pam50_lumbosacral_lengths.csv (default: <-o>/pam50_lumbosacral_lengths.csv)
The right panel shows the CSA of the current PAM50 cord mask per slice and its moving average (as in
pam50_csa_profile.png), read from pam50_csa_perslice.csv (also written by pam50_lumbosacral_lengths.py).

Output (-o, default: ~/data/spinal-levels/pam50): pam50_lumbosacral_sagittal.png

Requires SCT (conda activate venv_sct).

Usage:
    python plot_pam50_lumbosacral.py
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.colors import ListedColormap   # noqa: E402
import matplotlib.patheffects as pe   # noqa: E402

from spinalcordtoolbox.image import Image   # noqa: E402
from spinalcordtoolbox.utils.sys import __data_dir__   # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sacral-fudan'))
from fudan_LSE_tip_length import odd_window, WINDOW_MM   # noqa: E402

LEVEL_NAMES = ([f'C{i}' for i in range(1, 9)] + [f'T{i}' for i in range(1, 13)] +
               [f'L{i}' for i in range(1, 6)] + [f'S{i}' for i in range(1, 6)])   # value v -> LEVEL_NAMES[v - 1]
SHOWN_LEVELS = range(20, 31)   # T12 .. S5
LEVEL_COLORS = ['#bdbdbd',                                                  # T12
                '#08519c', '#3182bd', '#6baed6', '#9ecae1', '#c6dbef',     # L1-L5 (blues)
                '#a63603', '#e6550d', '#fd8d3c', '#fdae6b', '#fdd0a2']     # S1-S5 (oranges)


def main():
    ap = argparse.ArgumentParser(description='Sagittal PAM50 figure with the lumbosacral spinal levels and landmarks.')
    ap.add_argument('-i', default=os.path.join(__data_dir__, 'PAM50'), help='PAM50 folder (with template/)')
    ap.add_argument('-o', default=os.path.expanduser('~/data/spinal-levels/pam50'), help='Output folder')
    ap.add_argument('-lengths', default=None, help='pam50_lumbosacral_lengths.csv. Default: <-o>/...')
    ap.add_argument('-show-morpho-lse', action='store_true',
                    help='Also mark the LSE of the PMJ-tip aligned profiles (lse_morphometric_alignment.py). '
                         'Default: not shown')
    args = ap.parse_args()

    tdir = os.path.join(os.path.expanduser(args.i), 'template')
    t2 = Image(os.path.join(tdir, 'PAM50_t2.nii.gz')).change_orientation('RPI')
    lev = Image(os.path.join(tdir, 'PAM50_spinal_levels.nii.gz')).change_orientation('RPI')
    df = pd.read_csv(args.lengths or os.path.join(args.o, 'pam50_lumbosacral_lengths.csv')).set_index('length')

    # Landmarks (world z, mm)
    z_l1 = df.loc['L1-L5', 'z_from_mm']
    z_s1 = df.loc['L1-L5', 'z_to_mm']
    z_tip = df.loc['S1-tip', 'z_to_mm']
    z_lse = df.loc['LSE-tip', 'z_from_mm']
    z_59 = df.loc['LSE-tip (label 59)', 'z_from_mm']
    z_morpho = (df['z_from_mm'].get('LSE-tip (morphometric alignment)')   # None if not computed or not requested
                if args.show_morpho_lse else None)

    # Midsagittal slice through the cord (RPI: axis 0 = R-L, axis 1 = P-A, axis 2 = I-S). Plotted in voxel
    # coordinates (column = AP voxel, row = axial slice number).
    x_mid = int(round(np.argwhere(lev.data > 0)[:, 0].mean()))
    img = t2.data[x_mid, :, :].T.astype(float)          # rows = slice (I->S), cols = y voxel (P->A)
    levels = lev.data[x_mid, :, :].T.astype(int)
    ny, nz = t2.dim[1], t2.dim[2]
    extent = [-0.5, ny - 0.5, -0.5, nz - 0.5]
    z0 = float(t2.transfo_pix2phys([[x_mid, 0, 0]])[0][2])
    dz = float(t2.transfo_pix2phys([[x_mid, 0, 1]])[0][2]) - z0

    def k_of(z):                                          # world z -> (fractional) slice number
        return (z - z0) / dz

    # Overlay: only the shown levels, color index 0..len-1
    ov = np.full(levels.shape, np.nan)
    for i, v in enumerate(SHOWN_LEVELS):
        ov[levels == v] = i

    # Crop: cord region with enough anterior/posterior margin to see (and label) the vertebrae
    yc = np.argwhere(np.isin(levels, list(SHOWN_LEVELS)))[:, 1].mean()
    k_tip, k_l1 = k_of(z_tip), k_of(z_l1)
    klim = (k_tip - 40, k_l1 + 60)
    ylim = (max(yc - 50, -0.5), ny - 0.5)                 # voxels; anterior = larger y (to the image edge)

    fig, (ax, ax_csa) = plt.subplots(1, 2, figsize=(13, 9), sharey=True, gridspec_kw={'width_ratios': [3, 1.6]})
    ax.imshow(img, cmap='gray', origin='lower', extent=extent, interpolation='bilinear',
              vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
    ax.imshow(ov, cmap=ListedColormap(LEVEL_COLORS), vmin=-0.5, vmax=len(LEVEL_COLORS) - 0.5, origin='lower',
              extent=extent, interpolation='nearest', alpha=0.75)
    ax.set_xlim(ylim[1], ylim[0])   # anterior on the left
    ax.set_ylim(*klim)

    # Level names in the center of the cord
    outline = [pe.withStroke(linewidth=2.5, foreground='black')]
    for v in SHOWN_LEVELS:
        kk, yy = np.nonzero(levels == v)
        if len(kk) and klim[0] < kk.mean() < klim[1]:
            ax.text(yy.mean(), kk.mean(), LEVEL_NAMES[v - 1], color='white', fontsize=12, va='center',
                    ha='center', fontweight='bold', path_effects=outline)

    # Landmark lines with labels (slice numbers) to the right of the image
    def level_slices(v):
        ks = np.nonzero((lev.data == v).any(axis=(0, 1)))[0]
        return ks.min(), ks.max()

    marks = [(k_l1, f'Top of L1 (slice {level_slices(21)[1]})', '#08519c', '-'),
             (k_of(z_s1), f'Bottom of L5 / top of S1 (slices {level_slices(25)[0]}/{level_slices(26)[1]})',
              '#a63603', '-'),
             (k_of(z_lse), f'LSE, max smoothed CSA (slice {round(k_of(z_lse))}): current PAM50', '#d62728', '--'),
             (k_of(z_59), f'LSE, label 59 (slice {round(k_of(z_59))}): Büeler et al. 2024', '#ffbf00', '--'),
             *([(k_of(z_morpho), f'LSE, PMJ-tip alignment (slice {k_of(z_morpho):.1f}): updated PAM50', '#2ca02c', '--')]
               if z_morpho is not None else []),
             (k_tip, f'Conus tip, label 60 (slice {round(k_tip)})', '0.4', '-')]
    # Right panel: CSA of the current PAM50 cord mask (per slice and moving average), same slices as the image
    csa = pd.read_csv(os.path.join(args.o, 'pam50_csa_perslice.csv'))
    sl = csa['Slice (I->S)'].to_numpy()
    n_win = odd_window(WINDOW_MM, abs(dz))
    smooth = (pd.Series(csa['MEAN(area)'].to_numpy(), index=sl).reindex(np.arange(sl.min(), sl.max() + 1))
              .rolling(n_win, center=True, min_periods=n_win).mean())
    ax_csa.plot(csa['MEAN(area)'], sl, color='0.6', lw=1, label='CSA per slice (current PAM50 spinal cord mask)')
    ax_csa.plot(smooth.to_numpy(), smooth.index, color='#2a78d6', lw=2,
                label=f'Moving average ({n_win} slices = {n_win * abs(dz):.1f} mm)')
    in_view = (sl >= klim[0]) & (sl <= klim[1])
    ax_csa.set_xlim(0, np.nanmax(csa['MEAN(area)'].to_numpy()[in_view]) * 1.1)
    ax_csa.set_xlabel('Cord CSA [mm²]', fontsize=13)
    ax_csa.tick_params(labelsize=11)
    ax_csa.set_title('Cord CSA (current PAM50)', fontsize=14)
    ax_csa.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.07))

    for k, label, color, ls in marks:
        ax.axhline(k, color=color, ls=ls, lw=1.5)
        ax_csa.axhline(k, color=color, ls=ls, lw=1.5)
        # Label to the right of the CSA panel, so it does not cover the level names or the curves
        ax_csa.text(1.03, k, label, color='black', fontsize=11, va='center', ha='left', clip_on=False,
                transform=ax_csa.get_yaxis_transform(),
                bbox=dict(facecolor='white', pad=2, edgecolor=color, lw=2))

    ax.set_xlabel('AP', fontsize=13)
    ax.set_xticks([])
    ax.set_ylabel('Slice', fontsize=13)
    ax.tick_params(labelsize=11)
    ax.set_title('PAM50 lumbosacral cord (midsagittal)', fontsize=14)
    fig.tight_layout(w_pad=0.5)
    fname = os.path.join(args.o, 'pam50_lumbosacral_sagittal.png')
    fig.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure saved to {fname}')


if __name__ == '__main__':
    main()
