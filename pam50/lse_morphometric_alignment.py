"""
Locate the lumbosacral enlargement (LSE) in the PMJ-tip aligned CSA profiles of the PAM50 participants
(sct-pipeline/PAM50-morphometric-alignment, release r20261028), and map it onto the PAM50 template.

Release: https://github.com/sct-pipeline/PAM50-morphometric-alignment/releases/tag/r20261028 (morphometrics.zip)
It has, per participant (whole-spine dataset), the per-slice CSA (`sub-*_per_slice.csv`) with the distance from the
PMJ linearly rescaled so that the PMJ is at 0 mm and the cord tip at the average PMJ-tip distance
(`Normalized_PMJ_SCtip`), and the distance from the PMJ of each intervertebral disc
(`sub-*_interpolated_morphometrics.csv`, VertLevel 1.0, 2.0, ...; same numbering as PAM50_label_disc).

Steps:
1. Interpolate each participant's CSA onto a common 0.5 mm grid of `Normalized_PMJ_SCtip` and average them.
2. LSE = largest CSA of the averaged profile after a ~15 mm moving average (Büeler et al. 2024; same window as
   ../sacral-fudan/fudan_LSE_tip_length.py), searched in the caudal -search-mm of the cord.
   The same is done per participant (mean ± SD reported for reference).
3. Map the LSE onto PAM50: the average normalized position of each disc (discs present in at least half of the
   participants) and of the cord tip are matched with the PAM50 slices of the same disc (PAM50_label_disc) and of the
   lowest PAM50 cord slice ("label 60"); the LSE slice is linearly interpolated between the two neighbouring landmarks.
   (PAM50 has no PMJ label, so the mapping uses the discs and the tip, not the PMJ.)

Input:
    -i     : folder with the release CSVs (default: ~/data/spinal-levels/pam50/morphometric_alignment_r20261028)
    -pam50 : PAM50 folder (default: the PAM50 of the active SCT installation)
Output (-o, default: ~/data/spinal-levels/pam50):
    lse_morphometric_alignment.csv : LSE position (average profile and per-participant mean ± SD) and PAM50 slice
    lse_morphometric_alignment.png : averaged CSA profile with the LSE and the discs marked

Requires SCT (conda activate venv_sct).

Usage:
    python lse_morphometric_alignment.py
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

from spinalcordtoolbox.image import Image   # noqa: E402
from spinalcordtoolbox.utils.sys import __data_dir__   # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sacral-fudan'))
from fudan_LSE_tip_length import odd_window, WINDOW_MM   # noqa: E402

GRID_MM = 0.5
POS = 'Normalized_PMJ_SCtip'
CSA = 'MEAN(area)'


def smoothed_max(pos, csa, lo, hi, n_win):
    """Position of the largest moving-average CSA within [lo, hi] (pos and csa on a regular grid)."""
    sm = pd.Series(csa).rolling(n_win, center=True, min_periods=n_win).mean().to_numpy()
    sel = (pos >= lo) & (pos <= hi) & ~np.isnan(sm)
    i = np.flatnonzero(sel)[np.argmax(sm[sel])]
    return pos[i], sm


def main():
    ap = argparse.ArgumentParser(description='LSE in the PMJ-tip aligned CSA profiles of the PAM50 participants.')
    ap.add_argument('-i', default=os.path.expanduser('~/data/spinal-levels/pam50/morphometric_alignment_r20261028'),
                    help='Folder with sub-*_per_slice.csv and sub-*_interpolated_morphometrics.csv')
    ap.add_argument('-pam50', default=os.path.join(__data_dir__, 'PAM50'), help='PAM50 folder (with template/)')
    ap.add_argument('-o', default=os.path.expanduser('~/data/spinal-levels/pam50'), help='Output folder')
    ap.add_argument('-window-mm', type=float, default=WINDOW_MM, help=f'CSA moving window (mm). Default: {WINDOW_MM}')
    ap.add_argument('-search-mm', type=float, default=120,
                    help='The LSE is searched in the caudal part of the cord of this length (mm). Default: 120')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(os.path.expanduser(args.i), 'sub-*_per_slice.csv')))
    if not files:
        sys.exit(f'No sub-*_per_slice.csv in {args.i}')
    profiles = {os.path.basename(f).split('_per_slice')[0]:
                pd.read_csv(f).dropna(subset=[CSA]).sort_values(POS) for f in files}
    tip = np.mean([d[POS].max() for d in profiles.values()])     # = average PMJ-tip distance (mm)
    grid = np.arange(0, np.floor(tip / GRID_MM) * GRID_MM + GRID_MM / 2, GRID_MM)
    n_win = odd_window(args.window_mm, GRID_MM)
    lo, hi = tip - args.search_mm, tip

    # 1-2. Averaged profile and its LSE
    curves = np.vstack([np.interp(grid, d[POS], d[CSA], left=np.nan, right=np.nan) for d in profiles.values()])
    mean_csa = np.nanmean(curves, axis=0)
    sd_csa = np.nanstd(curves, axis=0, ddof=1)
    lse, mean_sm = smoothed_max(grid, mean_csa, lo, hi, n_win)

    # Per participant (each on the same grid, own tip)
    per_sub = []
    for s, d in profiles.items():
        g = np.arange(d[POS].min(), d[POS].max(), GRID_MM)
        p, _ = smoothed_max(g, np.interp(g, d[POS], d[CSA]), d[POS].max() - args.search_mm, d[POS].max(), n_win)
        per_sub.append({'subject': s, 'LSE_tip_mm': d[POS].max() - p})
    per_sub = pd.DataFrame(per_sub)

    # 3. Discs: average normalized position (participant's DistancePMJ rescaled by its own PMJ-tip distance)
    rows = []
    for s, d in profiles.items():
        f = os.path.join(os.path.expanduser(args.i), f'{s}_interpolated_morphometrics.csv')
        if not os.path.isfile(f):
            continue
        m = pd.read_csv(f)
        own_tip = d['DistancePMJ'].max()
        for _, r in m[np.isclose(m['VertLevel'] % 1, 0)].iterrows():
            rows.append({'subject': s, 'disc': int(r['VertLevel']), 'pos': r['DistancePMJ'] / own_tip * tip})
    discs = pd.DataFrame(rows).groupby('disc')['pos'].agg(['count', 'mean'])
    discs = discs[discs['count'] >= len(profiles) / 2]

    tdir = os.path.join(os.path.expanduser(args.pam50), 'template')
    lab = Image(os.path.join(tdir, 'PAM50_label_disc.nii.gz')).change_orientation('RPI')
    cord = Image(os.path.join(tdir, 'PAM50_cord.nii.gz')).change_orientation('RPI')
    k_tip = int(np.nonzero(cord.data.any(axis=(0, 1)))[0].min())
    k_disc = {int(v): int(np.argwhere(lab.data == v)[0][2]) for v in discs.index if (lab.data == v).any()}
    land_pos = np.r_[[discs.loc[v, 'mean'] for v in k_disc], tip]          # normalized mm from PMJ (increasing)
    land_k = np.r_[list(k_disc.values()), k_tip]                           # PAM50 slices (decreasing)
    order = np.argsort(land_pos)
    k_lse = float(np.interp(lse, land_pos[order], land_k[order]))
    i_above = np.searchsorted(land_pos[order], lse) - 1
    names = [f'disc {v}' for v in k_disc] + ['tip']
    between = f'{names[order[i_above]]} and {names[order[i_above + 1]]}'

    out = pd.DataFrame([{
        'n_subjects': len(profiles), 'mean_PMJ_tip_mm': round(tip, 2), 'LSE_from_PMJ_mm': round(lse, 2),
        'LSE_tip_mm': round(tip - lse, 2), 'LSE_fraction_PMJ_tip': round(lse / tip, 4),
        'LSE_tip_mm_per_subject_mean': round(per_sub['LSE_tip_mm'].mean(), 2),
        'LSE_tip_mm_per_subject_sd': round(per_sub['LSE_tip_mm'].std(), 2),
        'pam50_mapping': f'between {between}', 'pam50_slice': round(k_lse, 1)}])
    os.makedirs(args.o, exist_ok=True)
    out.to_csv(os.path.join(args.o, 'lse_morphometric_alignment.csv'), index=False)

    # Figure: averaged CSA profile (caudal half) with the LSE and the discs
    fig, ax = plt.subplots(figsize=(5, 6))
    sel = grid >= tip / 2
    ax.fill_betweenx(grid[sel], (mean_csa - sd_csa)[sel], (mean_csa + sd_csa)[sel], color='0.85',
                     label='± SD across participants')
    ax.plot(mean_csa[sel], grid[sel], color='0.5', lw=1, label=f'Mean CSA across participants (n = {len(profiles)})')
    ax.plot(mean_sm[sel], grid[sel], color='#2a78d6', lw=2, label=f'Mean CSA, moving average ({n_win} points = {n_win * GRID_MM:.1f} mm)')
    ax.axhline(lse, color='#2ca02c', ls='--', label=f'LSE ({tip - lse:.1f} mm above tip)')
    ax.axhline(tip, color='k', lw=0.8, label='Cord tip')
    for v in discs.index:
        if discs.loc[v, 'mean'] >= tip / 2:
            ax.axhline(discs.loc[v, 'mean'], color='0.8', lw=0.6, ls=':')
            ax.text(1, discs.loc[v, 'mean'], f'disc {v}', fontsize=6, va='bottom',
                    color='0.4', transform=ax.get_yaxis_transform())
    ax.invert_yaxis()
    ax.set_xlabel('Cord CSA [mm²]')
    ax.set_ylabel('Distance from PMJ, normalized to the mean PMJ-tip length [mm]')
    ax.set_title('PAM50 participants, PMJ-tip alignment (r20261028)', fontsize=9)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(os.path.join(args.o, 'lse_morphometric_alignment.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(out.T.to_string(header=False))
    print(f'\nSaved to {args.o}')


if __name__ == '__main__':
    main()
