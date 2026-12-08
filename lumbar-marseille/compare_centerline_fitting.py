"""
TL;DR: Compare centerline fitting algorithms (SCT get_centerline: bspline, polyfit, linear) for the L1-L5 length of the
lumbar-marseille dataset (L1-L5 spinal level masks shared by Sergio, 2026-12-07).

The centerline is fitted to the union of the L1-L5 masks, as in lumbar_length_along_centerline_levels.py. As the masks
cover only L1-L5 (~4-6 cm), the bspline follows the jagged mask edge (noise of the per-slice cord centroid; sub-voxel
wiggles and hooks at the ends), which makes the length along the centerline longer (~4 mm); polyfit does not.

Figures (in -o, default ~/data/spinal-levels/lumbar-marseille/centerline_fitting):
    - figure_centerline_fitting_AP.png / figure_centerline_fitting_RL.png: per subject, the cord centroid per axial
      slice (gray dots) and the fitted centerlines in the anterior-posterior (A-P) / right-left (R-L) direction vs. the
      superior-inferior (S-I) position; the horizontal axis is stretched to show the wiggles. Subject title: L1-L5
      length per algorithm.
    - figure_centerline_fitting_lengths.png: L1-L5 length per subject and algorithm, with Sergio's L1-L5 length and
      the straight S-I extent of the mask, subjects sorted by Sergio's length.
    - figure_centerline_fitting_qc.png: visual QC, sagittal T2w cropped around L1-L5 with the mask outline and the
      bspline and polyfit centerlines (-qc-algos to change; continuous lines, as the differences are mostly sub-voxel,
      so sct_qc with voxelized centerlines does not show them) and the end points of the L1-L5 length.
CSV: centerline_fitting_lengths.csv (length per subject and algorithm).

The script requires the SCT conda environment:
    source ${SCT_DIR}/python/etc/profile.d/conda.sh && conda activate venv_sct

Example:
    python compare_centerline_fitting.py

Author: Jan Valosek
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

from spinalcordtoolbox.image import Image
from spinalcordtoolbox.centerline.core import ParamCenterline, get_centerline

from lumbar_length_along_centerline_levels import get_level_crossing

DIR = os.path.expanduser('~/data/spinal-levels/lumbar-marseille')
DIR_LEVELS = os.path.join(DIR, 'from_Sergio_2026-12-07', 'spinal_levels_L1-L5')
DIR_BIDS = os.path.expanduser('~/data/data.neuro.polymtl.ca/lumbar-marseille')
QC_ALGOS = ['bspline', 'polyfit']   # centerlines drawn in the QC figure (default; -qc-algos)
QC_MARGIN_MM = 8                    # margin around the L1-L5 mask in the QC figure
# Algorithm: (ParamCenterline arguments, color)
ALGOS = {'bspline': (dict(algo_fitting='bspline', smooth=30), 'tab:red'),
         'polyfit': (dict(algo_fitting='polyfit'), 'tab:blue'),
         'linear': (dict(algo_fitting='linear', smooth=50), 'tab:green')}
L1, L5 = 4, 8   # label values in *_spinal_levels_L1-L5.nii.gz


def process_subject(fname_levels):
    """
    Cord centroid per axial slice and the centerline fitted with each algorithm, in mm (voxel index × voxel size, RPI:
    x = R→L, y = P→A, z = I→S; the images are not oblique, so this is the physical space up to a translation), and
    the L1-L5 length along each centerline (from where the centerline enters L1 to where it leaves L5, as in
    lumbar_length_along_centerline_levels.py; the end points depend on the centerline, so they are kept per algorithm).
    """
    im = Image(fname_levels).change_orientation('RPI')
    labels = im.data.round()
    voxel = np.array(im.dim[4:7])
    seg = im.copy()
    seg.data = (labels > 0).astype(np.uint8)

    z_slices = np.unique(np.where(seg.data)[2])
    centroid = np.array([np.argwhere(seg.data[:, :, z]).mean(0) for z in z_slices]) * voxel[:2]
    fits, lengths, ends = {}, {}, {}
    for algo, (kwargs, _) in ALGOS.items():
        _, arr, _, _ = get_centerline(seg, param=ParamCenterline(minmax=True, **kwargs), verbose=0, space='pix')
        points = arr.T * voxel                                   # (n, 3) in mm
        cumulative = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        length_at_slice = interp1d(arr[2], cumulative, fill_value='extrapolate')
        z_top = get_level_crossing(labels == L1, arr, 'top')
        z_bottom = get_level_crossing(labels == L5, arr, 'bottom')
        lengths[algo] = float(length_at_slice(z_top) - length_at_slice(z_bottom))
        fits[algo] = points
        ends[algo] = (z_top * voxel[2], z_bottom * voxel[2])
    # Straight S-I extent of the L1-L5 mask (top edge of the most superior slice to the bottom edge of the most
    # inferior one)
    lengths['S-I extent'] = (z_slices.max() - z_slices.min() + 1) * voxel[2]
    return dict(z=z_slices * voxel[2], centroid=centroid, fits=fits, lengths=lengths, ends=ends, mask=seg.data,
                voxel=voxel)


def plot_profiles(results, direction, fname):
    """Grid of per-subject profiles: centroid and fitted centerlines in one direction (0: R-L, 1: A-P) vs. S-I."""
    n = len(results)
    ncol = 6
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 3.2 * nrow), sharex=True)
    for ax, (subject, res) in zip(axes.flat, results.items()):
        offset = res['centroid'][:, direction].mean()
        ax.scatter(res['centroid'][:, direction] - offset, res['z'], s=3, color='lightgray', zorder=1)
        for algo, (_, color) in ALGOS.items():
            pts = res['fits'][algo]
            ax.plot(pts[:, direction] - offset, pts[:, 2], color=color, linewidth=1.2, zorder=2)
        ax.set_title(f"{subject}\n" + ' / '.join(f"{res['lengths'][a]:.1f}" for a in ALGOS) + ' mm', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
        ax.grid(alpha=0.2)
    for ax in axes.flat[n:]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel(f"{'A-P' if direction else 'R-L'} [mm]", fontsize=8)
    ax_x = 'anterior-posterior (A-P, + anterior)' if direction else 'right-left (R-L, + left)'
    handles = [plt.Line2D([], [], color=c, label=a) for a, (_, c) in ALGOS.items()] + \
              [plt.Line2D([], [], marker='o', linestyle='', color='lightgray', label='cord centroid per slice')]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=10)
    fig.suptitle(f'Centerline fitted to the L1-L5 mask: {ax_x} position vs. S-I position (vertical, L1 at the top); '
                 f'title: L1-L5 length {" / ".join(ALGOS)}', fontsize=10, y=0.985)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(fname, dpi=200)
    plt.close(fig)
    print(f'Figure saved to {fname}')


def plot_qc(results, fnames_t2w, fname, qc_algos=QC_ALGOS):
    """
    Visual QC: per subject, the sagittal T2w slice through the cord (median R-L position of the L1-L5 mask), cropped
    around the mask, with the mask outline on this slice and the fitted centerlines drawn as continuous lines (the
    centerline differences are mostly sub-voxel, so they are not visible on voxelized centerlines, e.g. in sct_qc).
    The centerline is projected onto the sagittal plane (its R-L position is ignored). The end points of the L1-L5
    length (where the centerline enters L1 and leaves L5) are marked with a short horizontal line.
    """
    subjects = [s for s in results if s in fnames_t2w]
    ncol = 6
    nrow = int(np.ceil(len(subjects) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 4.2 * nrow))
    for ax, subject in zip(axes.flat, subjects):
        res = results[subject]
        t2w = Image(fnames_t2w[subject]).change_orientation('RPI')
        if t2w.data.shape != res['mask'].shape:
            print(f'WARNING: {subject}: T2w and mask grids differ; skipped in the QC figure.')
            ax.axis('off')
            continue
        voxel = res['voxel']
        x_mid = int(np.median(np.where(res['mask'])[0]))
        # Sagittal slice: A-P (y) horizontal, S-I (z) vertical; pixel centres at index × voxel size
        extent = [-0.5 * voxel[1], (t2w.data.shape[1] - 0.5) * voxel[1],
                  -0.5 * voxel[2], (t2w.data.shape[2] - 0.5) * voxel[2]]
        sagittal = t2w.data[x_mid].T
        y, z = np.where(res['mask'][x_mid])
        crop = sagittal[max(z.min() - 40, 0):z.max() + 40, max(y.min() - 40, 0):y.max() + 40]
        ax.imshow(sagittal, cmap='gray', origin='lower', extent=extent, interpolation='nearest',
                  vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
        ax.contour(np.arange(t2w.data.shape[1]) * voxel[1], np.arange(t2w.data.shape[2]) * voxel[2],
                   res['mask'][x_mid].T, levels=[0.5], colors='yellow', linewidths=0.5)
        for algo in qc_algos:
            pts = res['fits'][algo]
            ax.plot(pts[:, 1], pts[:, 2], color=ALGOS[algo][1], linewidth=0.9)
            # End points of the L1-L5 length: short horizontal line centred on the centerline
            for z_end in res['ends'][algo]:
                y_end = np.interp(z_end, pts[:, 2], pts[:, 1])
                ax.plot([y_end - 3, y_end + 3], [z_end, z_end], color='cyan', linewidth=1)
        ax.set_xlim(y.min() * voxel[1] - QC_MARGIN_MM, y.max() * voxel[1] + QC_MARGIN_MM)
        ax.set_ylim(z.min() * voxel[2] - QC_MARGIN_MM, z.max() * voxel[2] + QC_MARGIN_MM)
        ax.set_title(f"{subject}\n" + ' / '.join(f"{res['lengths'][a]:.1f}" for a in qc_algos) + ' mm', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(subjects):]:
        ax.axis('off')
    handles = [plt.Line2D([], [], color=ALGOS[a][1], label=f'{a} centerline') for a in qc_algos] + \
              [plt.Line2D([], [], color='cyan', label='top of L1 / bottom of L5 (centerline crossing)'),
               plt.Line2D([], [], color='yellow', label='L1-L5 mask (this slice)')]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, fontsize=10)
    fig.suptitle(f'Sagittal T2w (anterior to the right) with the centerline fitted to the L1-L5 mask; title: L1-L5 '
                 f'length ({" / ".join(qc_algos)})', fontsize=10, y=0.985)
    plt.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(fname, dpi=250)
    plt.close(fig)
    print(f'Figure saved to {fname}')


def plot_lengths(df, fname):
    """L1-L5 length per subject and algorithm, with Sergio's length and the straight S-I extent."""
    df = df.sort_values('sergio').reset_index(drop=True)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(12, 5))
    for algo, (_, color) in ALGOS.items():
        diff = df[algo] - df['sergio']
        ax.plot(x, df[algo], 'o', color=color, markersize=5,
                label=f'{algo} (− Sergio: {diff.mean():+.1f} ± {diff.std():.1f} mm)')
    diff = df['S-I extent'] - df['sergio']
    ax.plot(x, df['S-I extent'], '_', color='black', markersize=12, markeredgewidth=1.5,
            label=f'straight S-I extent of the mask (− Sergio: {diff.mean():+.1f} ± {diff.std():.1f} mm)')
    ax.plot(x, df['sergio'], 'x', color='gray', markersize=6, label="Sergio's L1-L5 length")
    ax.set_xticks(x)
    ax.set_xticklabels(df['subject'].str.replace('sub-', ''), rotation=90, fontsize=8)
    ax.set_xlabel("Subjects sorted by Sergio's L1-L5 length")
    ax.set_ylabel('L1-L5 length [mm]')
    ax.grid(alpha=0.2)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    plt.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)
    print(f'Figure saved to {fname}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('-i', default=DIR_LEVELS, help='spinal_levels_L1-L5 folder from Sergio. Default: %(default)s')
    parser.add_argument('-session', default='ses-SPpre', help='Session of the T2w image. Default: %(default)s')
    parser.add_argument('-bids', default=DIR_BIDS,
                        help='BIDS dataset with the sagittal T2w (<subject>/<session>/anat/*_acq-sag_T2w.nii.gz, same '
                             'grid as the masks) for the QC figure. Default: %(default)s')
    parser.add_argument('-qc-algos', nargs='+', choices=list(ALGOS), default=QC_ALGOS,
                        help='Centerlines drawn in the QC figure. Default: %(default)s')
    parser.add_argument('-o', default=os.path.join(DIR, 'centerline_fitting'),
                        help='Output folder. Default: %(default)s')
    args = parser.parse_args()
    dir_in = os.path.expanduser(args.i)
    os.makedirs(args.o, exist_ok=True)

    results = {}
    for subject in sorted(d for d in os.listdir(dir_in) if d.startswith('sub-')):
        image = f'{subject}_{args.session}_T2w'
        fname = os.path.join(dir_in, subject, args.session, image, f'{image}_spinal_levels_L1-L5.nii.gz')
        if not os.path.exists(fname):
            print(f'WARNING: {fname} not found; skipping.')
            continue
        results[subject] = process_subject(fname)
        print(f"{subject}: " + ', '.join(f'{a} {v:.1f}' for a, v in results[subject]['lengths'].items()))

    df = pd.DataFrame([{'subject': s, **r['lengths']} for s, r in results.items()])
    fname_sergio = os.path.join(dir_in, 'analysis', 'distances_per_subject.tsv')
    df_sergio = pd.read_csv(fname_sergio, sep='\t')[['subject', 'L1_L5_length_mm']]
    df = df.merge(df_sergio.rename(columns={'L1_L5_length_mm': 'sergio'}), on='subject', how='left')
    df.to_csv(os.path.join(args.o, 'centerline_fitting_lengths.csv'), index=False)
    for col in list(ALGOS) + ['S-I extent']:
        diff = df[col] - df['sergio']
        print(f'{col} − Sergio: {diff.mean():+.1f} ± {diff.std():.1f} mm [{diff.min():+.1f}, {diff.max():+.1f}]')

    plot_profiles(results, 1, os.path.join(args.o, 'figure_centerline_fitting_AP.png'))
    plot_profiles(results, 0, os.path.join(args.o, 'figure_centerline_fitting_RL.png'))
    plot_lengths(df, os.path.join(args.o, 'figure_centerline_fitting_lengths.png'))
    fnames_t2w = {s: os.path.join(os.path.expanduser(args.bids), s, args.session, 'anat',
                                  f'{s}_{args.session}_acq-sag_T2w.nii.gz') for s in results}
    fnames_t2w = {s: f for s, f in fnames_t2w.items() if os.path.exists(f)}
    suffix = '' if args.qc_algos == QC_ALGOS else '_' + '_'.join(args.qc_algos)
    plot_qc(results, fnames_t2w, os.path.join(args.o, f'figure_centerline_fitting_qc{suffix}.png'), args.qc_algos)


if __name__ == '__main__':
    main()
