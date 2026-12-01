"""
Plot the correlation between the LSE-to-tip cord length (lumbosacral enlargement landmark to the conus tip,
fudan_LSE_tip_length.py) and three other cord lengths for the Fudan (Shanghai) lumbar cohort:
    - L1-L5 length   (top of L1 to the bottom of L5, ../lumbar-fudan/lumbar_fudan_L1-L5_length.py)
    - S1-tip length  (top of S1 to the conus tip, fundan_sacral_length.py)
    - L1-tip length  (top of L1 to the conus tip, fudan_LSE_tip_length.py, same centerline as LSE-tip)
using the shared correlation figure (visualisation_utils.plot_correlation: sex by color, dataset by marker, linear fit
+ 95% CI band, Spearman rho [95% CI] in the upper-left corner, legend above the plot).

Input:
- -lse   : fudan_LSE_tip_length.csv (subject, sex, length_LSE-conus_centerline_mm, length_L1-conus_centerline_mm)
- -s1    : fundan_sacral_length.csv (subject, length_S1-conus_centerline_mm)
- -l1l5  : L1-L5_lengths.csv (subject, L1-L5_length_mm)

Output (saved to the -lse CSV folder):
- figure_correlation_LSE-tip_vs_L1-L5.png
- figure_correlation_LSE-tip_vs_S1-tip.png
- figure_correlation_LSE-tip_vs_L1-tip.png
- figure_correlation_LSE-tip_combined.png : the three panels in one row (A: L1-L5, B: L1-tip, C: S1-tip) with a
  single shared legend

Example:
    python correlation_LSE_tip.py -i ~/data/spinal-levels/sacral_fudan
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
from visualisation_utils import (plot_correlation, spearman_ci, linear_fit_ci_band, scatter_points,   # noqa: E402
                                 legend_handles, get_dataset_markers, format_p, SEX_ORDER, SEX_COLOR,
                                 FONT_SIZE, FIT_COLOR, FIT_LINEWIDTH, FIT_BAND_COLOR, FIT_BAND_ALPHA,
                                 FIT_LEGEND_LABEL, CORRELATION_FIGSIZE, CORRELATION_HEADROOM,
                                 PANEL_LETTER_SIZE)

DATASET = 'Fudan'
DEFAULT_ROOT = os.path.expanduser('~/data/spinal-levels/sacral_fudan')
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


def main():
    parser = argparse.ArgumentParser(description='Correlate the Fudan LSE-tip cord length with the L1-L5, S1-tip and '
                                                 'L1-tip lengths.')
    parser.add_argument('-i', default=DEFAULT_ROOT, help=f'Fudan dataset root (used for the default CSV paths). '
                                                         f'Default: {DEFAULT_ROOT}')
    parser.add_argument('-lse', default=None, help='LSE-tip CSV. Default: <-i>/LSE_tip_length/fudan_LSE_tip_length.csv')
    parser.add_argument('-s1', default=None, help='S1-tip CSV. Default: <-i>/sacral_length/fundan_sacral_length.csv')
    parser.add_argument('-l1l5', default=None, help='L1-L5 CSV. Default: <-i>/derivatives/L1-L5/L1-L5_lengths.csv')
    args = parser.parse_args()

    root = os.path.abspath(os.path.expanduser(args.i))
    lse_csv = os.path.expanduser(args.lse or os.path.join(root, 'LSE_tip_length', 'fudan_LSE_tip_length.csv'))
    s1_csv = os.path.expanduser(args.s1 or os.path.join(root, 'sacral_length', 'fundan_sacral_length.csv'))
    l1l5_csv = os.path.expanduser(args.l1l5 or os.path.join(root, 'derivatives', 'L1-L5', 'L1-L5_lengths.csv'))
    out_dir = os.path.dirname(os.path.abspath(lse_csv))

    df = pd.read_csv(lse_csv)
    df = df.merge(pd.read_csv(s1_csv)[['subject', 'length_S1-conus_centerline_mm']], on='subject', how='left')
    df = df.merge(pd.read_csv(l1l5_csv)[['subject', 'L1-L5_length_mm']], on='subject', how='left')
    df['sex'] = df['sex'].astype(str).str.upper()
    df['dataset'] = DATASET
    df['LSE_tip_cm'] = df['length_LSE-conus_centerline_mm'] / 10   # plot in cm

    for col, label, suffix in COMPARISONS:
        d = df.dropna(subset=['LSE_tip_cm', col, 'sex']).copy()
        d['other_cm'] = d[col] / 10
        rho, p = stats.spearmanr(d['LSE_tip_cm'], d['other_cm'])
        rho_lo, rho_hi = spearman_ci(rho, len(d))
        print(f'{DATASET}: LSE-tip vs {suffix}: n = {len(d)}, Spearman rho = {rho:.2f} '
              f'[95% CI {rho_lo:.2f}, {rho_hi:.2f}], p = {p:.3f}')
        plot_correlation(d, 'LSE_tip_cm', 'other_cm', LSE_LABEL, label,
                         os.path.join(out_dir, f'figure_correlation_LSE-tip_vs_{suffix}.png'))
        plt.close('all')

    plot_combined(df, os.path.join(out_dir, 'figure_correlation_LSE-tip_combined.png'))


if __name__ == '__main__':
    main()
