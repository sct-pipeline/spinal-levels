"""
Plot the correlation between the LSE-to-tip cord length (lumbosacral enlargement landmark to the conus tip) and three
other cord lengths, for the Fudan and Balgrist cohorts in one figure (one row; A: L1-L5, B: L1-tip, C: S1-tip; sex by
color, dataset by marker, linear fit + 95% CI band, Spearman rho [95% CI] pooled across both datasets).

Input (defaults under ~/data/spinal-levels):
- Fudan
    -lse   : fudan_LSE_tip_length.csv (fudan_LSE_tip_length.py; LSE-tip and L1-tip lengths)
    -s1    : fundan_sacral_length.csv (fundan_sacral_length.py; S1-tip length)
    -l1l5  : L1-L5_lengths.csv (../lumbar-fudan; L1-L5_length_mm)
- Balgrist
    -balgrist-lse  : balgrist_LSE_tip_length.csv (same columns as fudan_LSE_tip_length.csv)
    -balgrist-s1   : sacral_length_S1-conus_CISS.csv (../sacral-balgrist/sacral_length_ciss.py;
                     length_S1-conus_centerline_mm = to the manually placed conus, the same tip as the LSE-tip length)
    -balgrist-l1l5 : lumbar_length_L1-L5_centerline.csv (length_L1-L5_centerline_mm)

Output:
- <-o>/figure_correlation_LSE-tip_combined_fudan_balgrist.png

Example:
    python correlation_LSE_tip.py
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visualisation_utils import (spearman_ci, linear_fit_ci_band, scatter_points,   # noqa: E402
                                 legend_handles, get_dataset_markers, format_p, SEX_ORDER, SEX_COLOR,
                                 FONT_SIZE, FIT_COLOR, FIT_LINEWIDTH, FIT_BAND_COLOR, FIT_BAND_ALPHA,
                                 FIT_LEGEND_LABEL, CORRELATION_FIGSIZE, CORRELATION_HEADROOM,
                                 PANEL_LETTER_SIZE)

S1_COL = 'length_S1-conus_centerline_mm'   # same column name in the Fudan and Balgrist S1-tip CSVs
L1L5_COL = 'L1-L5_length_mm'
BALGRIST_L1L5_COL = 'length_L1-L5_centerline_mm'
DATA = os.path.expanduser('~/data/spinal-levels')
FUDAN = os.path.join(DATA, 'sacral_fudan')
LSE_LABEL = 'Cord length LSE to conus tip [cm]'
# (column in the merged dataframe, axis label, figure suffix)
COMPARISONS = [('L1-L5_length_mm', 'Cord length L1 to L5 [cm]', 'L1-L5'),
               ('length_L1-conus_centerline_mm', 'Cord length L1 to conus tip [cm]', 'L1-tip'),
               ('length_S1-conus_centerline_mm', 'Cord length S1 to conus tip [cm]', 'S1-tip')]


def correlation_panel(ax, d, x_col, y_col, xlabel, ylabel):
    """One correlation panel drawn like visualisation_utils.plot_correlation (without the legend)."""
    x = d[x_col].astype(float).to_numpy()
    y = d[y_col].astype(float).to_numpy()
    rho, p = stats.spearmanr(x, y)
    rho_lo, rho_hi = spearman_ci(rho, len(d))
    for dataset, marker in get_dataset_markers(d['dataset'].unique()).items():
        for sex in SEX_ORDER:
            mask = ((d['dataset'] == dataset) & (d['sex'] == sex)).to_numpy()
            if mask.any():
                scatter_points(ax, x[mask], y[mask], color=SEX_COLOR[sex], marker=marker, white_edge=True)
    x_fit = np.linspace(x.min(), x.max(), 100)
    y_fit, y_lo, y_hi = linear_fit_ci_band(x, y, x_fit)
    ax.fill_between(x_fit, y_lo, y_hi, color=FIT_BAND_COLOR, alpha=FIT_BAND_ALPHA, linewidth=0, zorder=1)
    ax.plot(x_fit, y_fit, color=FIT_COLOR, linewidth=FIT_LINEWIDTH, zorder=2)
    ax.text(0.03, 0.97, f'n = {len(d)}\nSpearman ρ = {rho:.2f} [95% CI {rho_lo:.2f}, {rho_hi:.2f}], {format_p(p)}',
            transform=ax.transAxes, fontsize=FONT_SIZE - 4, va='top')
    ax.set_xlabel(xlabel, fontsize=FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=FONT_SIZE)
    ax.tick_params(axis='both', labelsize=FONT_SIZE - 2)
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max + CORRELATION_HEADROOM * (y_max - y_min))


def plot_combined(df, fname):
    """The three correlations in one row (panels A, B, C) with a single shared legend above."""
    w, h = CORRELATION_FIGSIZE
    fig, axes = plt.subplots(1, len(COMPARISONS), figsize=(w * len(COMPARISONS), h))
    for ax, letter, (col, label, _) in zip(axes, 'ABC', COMPARISONS):
        d = df.dropna(subset=['LSE_tip_cm', col, 'sex']).copy()
        d['other_cm'] = d[col] / 10
        correlation_panel(ax, d, 'LSE_tip_cm', 'other_cm', LSE_LABEL, label)
        ax.text(-0.2, 1.02, letter, transform=ax.transAxes, fontsize=PANEL_LETTER_SIZE, fontweight='bold',
                ha='left', va='bottom')
    handles = legend_handles(df, get_dataset_markers(df['dataset'].unique()))
    handles.append(Line2D([], [], color=FIT_COLOR, linewidth=FIT_LINEWIDTH, label=FIT_LEGEND_LABEL))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, fontsize=FONT_SIZE - 3,
               handlelength=1.2, handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout(rect=(0.015, 0, 1, 0.9), w_pad=2)
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f'Figure saved to {fname}')


def load_dataset(dataset, lse_csv, l1l5_csv, s1_csv, l1l5_col=L1L5_COL):
    """LSE-tip and L1-tip CSV merged with the L1-L5 (l1l5_col, renamed to L1L5_COL) and S1-tip lengths."""
    df = pd.read_csv(lse_csv)
    l1l5 = pd.read_csv(l1l5_csv)[['subject', l1l5_col]].rename(columns={l1l5_col: L1L5_COL})
    df = df.merge(l1l5, on='subject', how='left')
    df = df.merge(pd.read_csv(s1_csv)[['subject', S1_COL]], on='subject', how='left')
    df['sex'] = df['sex'].astype(str).str.upper()
    df['dataset'] = dataset
    df['LSE_tip_cm'] = df['length_LSE-conus_centerline_mm'] / 10   # plot in cm
    return df


def print_stats(df, label):
    for col, _, suffix in COMPARISONS:
        d = df.dropna(subset=['LSE_tip_cm', col, 'sex'])
        rho, p = stats.spearmanr(d['LSE_tip_cm'], d[col])
        rho_lo, rho_hi = spearman_ci(rho, len(d))
        print(f'{label}: LSE-tip vs {suffix}: n = {len(d)}, Spearman rho = {rho:.2f} '
              f'[95% CI {rho_lo:.2f}, {rho_hi:.2f}], p = {p:.3f}')


def main():
    parser = argparse.ArgumentParser(description='Correlate the LSE-tip cord length with the L1-L5, L1-tip and S1-tip '
                                                 'lengths for Fudan and Balgrist.')
    parser.add_argument('-lse', type=os.path.expanduser,
                        default=os.path.join(FUDAN, 'LSE_tip_length', 'fudan_LSE_tip_length.csv'))
    parser.add_argument('-s1', type=os.path.expanduser,
                        default=os.path.join(FUDAN, 'sacral_length', 'fundan_sacral_length.csv'))
    parser.add_argument('-l1l5', type=os.path.expanduser,
                        default=os.path.join(FUDAN, 'derivatives', 'L1-L5', 'L1-L5_lengths.csv'))
    parser.add_argument('-balgrist-lse', type=os.path.expanduser,
                        default=os.path.join(DATA, 'sacral_balgrist', 'balgrist_LSE_tip_length.csv'))
    parser.add_argument('-balgrist-s1', type=os.path.expanduser,
                        default=os.path.join(DATA, 'sacral_balgrist', 'sacral_length_S1-conus_CISS.csv'))
    parser.add_argument('-balgrist-l1l5', type=os.path.expanduser,
                        default=os.path.join(DATA, 'lumbar_Balgrist', 'results_and_figures',
                                             'lumbar_length_L1-L5_centerline.csv'))
    parser.add_argument('-o', type=os.path.expanduser, default=os.path.join(DATA, 'sacral_combined'),
                        help='Output folder.')
    args = parser.parse_args()
    os.makedirs(args.o, exist_ok=True)

    fudan = load_dataset('Fudan', args.lse, args.l1l5, args.s1)
    balgrist = load_dataset('Balgrist', args.balgrist_lse, args.balgrist_l1l5, args.balgrist_s1,
                            l1l5_col=BALGRIST_L1L5_COL)
    both = pd.concat([fudan, balgrist], ignore_index=True)
    for df, label in [(fudan, 'Fudan'), (balgrist, 'Balgrist'), (both, 'Fudan + Balgrist')]:
        print_stats(df, label)
    plot_combined(both, os.path.join(args.o, 'figure_correlation_LSE-tip_combined_fudan_balgrist.png'))


if __name__ == '__main__':
    main()
