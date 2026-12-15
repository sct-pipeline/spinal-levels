"""
TL;DR: Compute the lumbar spinal cord L1-L5 length along the centerline for the Fudan
(Shanghai) lumbar dataset, straight from the provided Slicer annotations.

Unlike the Balgrist/EPFL lumbar scripts, the Fudan dataset does not ship a per-level
`*_spinallevels_dseg.nii.gz`; it ships Slicer markups instead. This script builds the
inputs it needs and measures the length, in three steps:

    1. Spinal cord mask: the `cord_*` ClosedCurve markers (one closed contour per CISS
       axial slice, LPS) are rasterized onto the CISS grid -> binary cord mask.
    2. L1-L5 end boundaries along the superior-inferior (S-I) axis, each at a rootlet zone of
       entry (ZEP) on the cord = the most superior (max world-Z) point of the L/R
       `nerveroots_<level>` markers; the boundary is the top edge of the CISS slice containing it:
         - L1 top        = top edge of the L1-ZEP slice
         - L5/S1 border  = top edge of the S1-ZEP slice, i.e., L5 ends where S1 starts (bottom of
                           L5 = top of S1, as in the contiguous Balgrist spinal-level segmentation)
       No manual points are needed, so everything is derived from the source dataset.
    3. Length: a labeled seg is built (whole cord = 2, value 1 on the L1-top slice, value
       5 on the L5-bottom slice) and the centerline is fitted with SCT's get_centerline()
       + ParamCenterline (bspline, smooth=30, as in sct_process_segmentation). The length
       is the arc length of the centerline between the two end slices (both included),
       computed from SCT's Centerline.incremental_length -- i.e., the exact same
       measurement as lumbar_length_along_centerline.py (-metric top-bottom), so the Fudan
       numbers are comparable to the Balgrist/EPFL cohorts.

Input:
    -i : the Fudan source dataset (hc-lumbar-shanghai, BIDS) with
         sub-*/anat/sub-*_acq-axCISS3d_T2w.nii.gz
         derivatives/markers/sub-*/sub-*_{cord_*,nerveroots_<level>_<L|R>}.json   (Slicer markups, LPS)
         participants.tsv                                                          (sex, age, height, weight)

Output (-o: derivatives folder):
    <-o>/labels/sub-*/anat/sub-*_label-SC_seg.nii.gz   cord mask rasterized from the cord_* contours
    <-o>/labels/sub-*/anat/sub-*_label-S1top.mrk.json  top of S1 (= L5/S1 border), for ../sacral-fudan
    <-o>/labels/sub-*/anat/sub-*_label-conus.mrk.json  conus tip = center of the lowest slice of the cord mask,
                                                       for ../sacral-fudan
    <-o>/L1-L5/L1-L5_lengths.csv / .xlsx   length per subject with sex, height, age, weight
    <-o>/L1-L5/L1-L5_vs_height.png         length vs height, coloured by sex, with the correlation
    <-o>/L1-L5/sub-*/anat/sub-*_label-L1L5_dseg.nii.gz   cord = 2, L1-top slice = 1, L5-bottom slice = 5 (not a
                                                          per-level segmentation), for visual QC
    <-o>/L1-L5/sub-*/anat/sub-*_centerline.nii.gz        fitted centerline, for visual QC

The script requires the SCT conda environment:
    source ${SCT_DIR}/python/etc/profile.d/conda.sh && conda activate venv_sct

Example:
    python lumbar_fudan_L1-L5_length.py

Centerline method & metric after Jan Valosek (lumbar_length_along_centerline.py).
"""

import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
import nibabel as nib
from matplotlib.path import Path

from spinalcordtoolbox.image import Image
from spinalcordtoolbox.centerline.core import ParamCenterline, get_centerline
from spinalcordtoolbox.types import Centerline

SOURCE_DIR = os.path.expanduser('~/data/data.neuro.polymtl.ca/hc-lumbar-shanghai')
DERIVATIVES_DIR = os.path.expanduser('~/data/spinal-levels/lumbar_fudan/derivatives')

SEX_STYLE = {'F': {'color': '#2a78d6', 'marker': 'o', 'label': 'Female'},
             'M': {'color': '#eb6834', 'marker': 's', 'label': 'Male'}}


def lps_points(fname):
    """All control points of a Slicer markups json, (N,3) in LPS (as stored)."""
    j = json.load(open(fname))
    return np.array([c['position'] for m in j['markups'] for c in m['controlPoints']], float)


def rasterize_cord(markers_dir, sub, ref_img):
    """Rasterize the cord ClosedCurve contours onto the reference grid -> binary mask."""
    inv = np.linalg.inv(ref_img.affine)
    cord = np.zeros(ref_img.shape, np.uint8)
    for f in sorted(glob.glob(os.path.join(markers_dir, f'{sub}_cord_*.json'))):
        pts = lps_points(f)
        ras = pts.copy(); ras[:, 0] *= -1; ras[:, 1] *= -1     # LPS -> RAS
        vox = nib.affines.apply_affine(inv, ras)
        k = int(round(vox[:, 2].mean()))
        if not 0 <= k < ref_img.shape[2]:
            continue
        poly = vox[:, :2]
        i0, j0 = np.floor(poly.min(0)).astype(int); i1, j1 = np.ceil(poly.max(0)).astype(int)
        i0, j0 = max(i0, 0), max(j0, 0)
        i1, j1 = min(i1, ref_img.shape[0] - 1), min(j1, ref_img.shape[1] - 1)
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing='ij')
        inside = Path(poly).contains_points(np.c_[ii.ravel(), jj.ravel()]).reshape(ii.shape)
        cord[ii[inside], jj[inside], k] = 1
    return cord


def nerveroot_zep(markers_dir, sub, level):
    """Auto zone of entry of a level = max world-Z of its L/R nerveroots points."""
    zs = []
    for side in ('L', 'R'):
        for f in glob.glob(os.path.join(markers_dir, f'{sub}_nerveroots_{level}_{side}.json')):
            zs.append(lps_points(f)[:, 2])                     # LPS z == world z
    return float(np.concatenate(zs).max()) if zs else np.nan


def slice_world_z(ref_img):
    """World-Z (mm) of each axial slice k, the slice thickness along Z and the index step (+1/-1) towards superior."""
    n = ref_img.shape[2]
    kz = nib.affines.apply_affine(ref_img.affine, np.c_[np.zeros(n), np.zeros(n), np.arange(n)])[:, 2]
    return kz, abs(kz[1] - kz[0]), int(np.sign(kz[1] - kz[0]))


def zep_slice(kz, z_zep):
    """Index of the axial slice containing a ZEP (world-Z)."""
    return int(np.argmin(np.abs(kz - z_zep)))


def cord_slice_center(cord, ref_img, k):
    """World (RAS, mm) centroid of the cord mask in axial slice k."""
    ii, jj = np.nonzero(cord[:, :, k])
    return nib.affines.apply_affine(ref_img.affine, [ii.mean(), jj.mean(), k])


def save_point(fname, ras, description):
    """Save one point (RAS, mm) as a Slicer markups json (same format as the sacral bounds)."""
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    mrk = {'markups': [{'type': 'Fiducial', 'coordinateSystem': 'RAS', 'description': description,
                        'controlPoints': [{'position': [float(v) for v in ras]}]}]}
    with open(fname, 'w') as f:
        json.dump(mrk, f, indent=2)


def build_dseg(cord, k1, k5):
    """Labeled seg for the top-bottom metric: whole cord = 2, L1-top slice k1 = 1, L5-bottom slice k5 = 5."""
    dseg = cord.astype(np.uint8) * 2
    dseg[:, :, k1][cord[:, :, k1] > 0] = 1
    dseg[:, :, k5][cord[:, :, k5] > 0] = 5
    return dseg


def length_along_centerline(dseg_path, param_centerline, fname_centerline=None):
    """Arc length (mm) along the fitted cord centerline between the top of L1 and the bottom of L5.

    Same computation as lumbar_length_along_centerline.py (Jan Valosek): fit the centerline to
    the binarized seg, then interpolate the cumulative centerline length at the two end slices.
    """
    im_seg = Image(dseg_path).change_orientation('RPI')
    data = im_seg.data

    def level_slice(value, point):
        z = np.where(data == value)[2]
        return {'top': z.max() + 0.5, 'bottom': z.min() - 0.5}[point]

    z_first, z_last = level_slice(1, 'top'), level_slice(5, 'bottom')

    im_bin = im_seg.copy(); im_bin.data = (im_seg.data > 0).astype(np.uint8)
    im_ctl, arr_ctl, arr_der, _ = get_centerline(im_bin, param=param_centerline, verbose=0, space='pix')
    points = im_bin.transfo_pix2phys(arr_ctl.T, mode='absolute')
    deriv = im_bin.transfo_pix2phys(arr_der.T, mode='relative')
    centerline = Centerline(*points.T, *deriv.T)
    z_ctl = arr_ctl[2]
    if fname_centerline:
        im_ctl.change_orientation(Image(dseg_path).orientation).save(fname_centerline, mutable=True, verbose=0)
    from scipy.interpolate import interp1d
    length_at = interp1d(z_ctl, centerline.incremental_length, fill_value='extrapolate')
    return float(length_at(z_first) - length_at(z_last))


def make_figure(df, out_png):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from scipy import stats
    x = df['height_cm'].to_numpy(float); y = df['L1-L5_length_mm'].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for sex, s in SEX_STYLE.items():
        m = (df['sex'] == sex).to_numpy()
        if m.any():
            ax.scatter(x[m], y[m], c=s['color'], marker=s['marker'], s=70, zorder=3,
                       edgecolor='white', linewidth=0.5, label=f"{s['label']} (n={m.sum()})")
    slope, intercept = np.polyfit(x, y, 1)
    xx = np.linspace(x.min() - 2, x.max() + 2, 50)
    ax.plot(xx, slope * xx + intercept, color='0.4', lw=1.5, ls='--', zorder=2)
    r, pr = stats.pearsonr(x, y); rho, ps = stats.spearmanr(x, y)
    ax.text(0.03, 0.97, f"Pearson r = {r:.2f} (p = {pr:.3f})\nSpearman ρ = {rho:.2f} (p = {ps:.3f})\nn = {len(x)}",
            transform=ax.transAxes, va='top', ha='left', fontsize=11,
            bbox=dict(boxstyle='round', fc='white', ec='0.8'))
    for _, row in df.iterrows():
        ax.annotate(row['subject'].replace('sub-', ''), (row['height_cm'], row['L1-L5_length_mm']),
                    textcoords='offset points', xytext=(5, 4), fontsize=8, color='0.3')
    ax.set_xlabel('Height [cm]', fontsize=13); ax.set_ylabel('Lumbar cord L1–L5 length [mm]', fontsize=13)
    ax.set_title('Lumbar spinal cord L1–L5 length vs height', fontsize=13)
    ax.grid(alpha=0.25); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=11); plt.tight_layout()
    fig.savefig(out_png, dpi=200)
    return r, pr, rho, ps


def main():
    parser = argparse.ArgumentParser(description='Compute the lumbar cord L1-L5 length along the centerline '
                                                 'for the Fudan lumbar dataset from its Slicer annotations.')
    parser.add_argument('-i', default=SOURCE_DIR,
                        help=f'Fudan source dataset (CISS images and derivatives/markers). Default: {SOURCE_DIR}')
    parser.add_argument('-o', default=DERIVATIVES_DIR,
                        help=f'Derivatives folder (labels/ and L1-L5/ are written there). Default: {DERIVATIVES_DIR}')
    parser.add_argument('-centerline-algo', choices=['polyfit', 'bspline', 'linear', 'nurbs'], default='bspline')
    parser.add_argument('-centerline-smooth', type=int, default=30)
    args = parser.parse_args()

    root = os.path.abspath(os.path.expanduser(args.i))
    dir_derivatives = os.path.abspath(os.path.expanduser(args.o))
    dir_labels = os.path.join(dir_derivatives, 'labels')
    out = os.path.join(dir_derivatives, 'L1-L5')
    os.makedirs(out, exist_ok=True)
    pc = ParamCenterline(algo_fitting=args.centerline_algo, smooth=args.centerline_smooth, minmax=True)
    part = pd.read_csv(os.path.join(root, 'participants.tsv'), sep='\t', na_values='n/a')

    rows = []
    for ciss in sorted(glob.glob(os.path.join(root, 'sub-*', 'anat', 'sub-*_acq-axCISS3d_T2w.nii.gz'))):
        sub = os.path.basename(ciss).split('_')[0]
        mdir = os.path.join(root, 'derivatives', 'markers', sub)
        ref = nib.load(ciss)
        cord = rasterize_cord(mdir, sub, ref)
        if cord.sum() == 0:
            print(f'{sub}: no cord markers, skipped'); continue
        hdr = ref.header.copy(); hdr.set_data_dtype(np.uint8)
        fname_cord = os.path.join(dir_labels, sub, 'anat', f'{sub}_label-SC_seg.nii.gz')
        os.makedirs(os.path.dirname(fname_cord), exist_ok=True)
        nib.save(nib.Nifti1Image(cord.astype(np.uint8), ref.affine, hdr), fname_cord)

        # L1 top = top edge of the L1-ZEP slice; L5/S1 border = top edge of the S1-ZEP slice, so the last L5 slice
        # is the slice just superior to the S1-ZEP slice
        kz, dz, up = slice_world_z(ref)
        k_l1 = zep_slice(kz, nerveroot_zep(mdir, sub, 'L1'))
        k_s1 = zep_slice(kz, nerveroot_zep(mdir, sub, 'S1'))
        z_l1, z_l5 = kz[k_l1] + dz / 2, kz[k_s1] + dz / 2
        dseg = build_dseg(cord, k_l1, k_s1 + up)

        # Sacral bounds: top of S1 at the L5/S1 border; conus tip = center of the lowest slice of the cord mask
        dir_sub_labels = os.path.join(dir_labels, sub, 'anat')
        s1top = cord_slice_center(cord, ref, k_s1); s1top[2] = z_l5
        save_point(os.path.join(dir_sub_labels, f'{sub}_label-S1top.mrk.json'), s1top,
                   'top of S1 = L5/S1 border = top edge of the slice with the S1 nerve-root entry (max z)')
        k_cord = np.nonzero(cord.any(axis=(0, 1)))[0]
        k_tip = k_cord[np.argmin(kz[k_cord])]
        save_point(os.path.join(dir_sub_labels, f'{sub}_label-conus.mrk.json'), cord_slice_center(cord, ref, k_tip),
                   'conus tip = center of the lowest slice of the cord mask')
        dir_sub = os.path.join(out, sub, 'anat')
        os.makedirs(dir_sub, exist_ok=True)
        dseg_path = os.path.join(dir_sub, f'{sub}_label-L1L5_dseg.nii.gz')
        nib.save(nib.Nifti1Image(dseg, ref.affine, hdr), dseg_path)
        L = length_along_centerline(dseg_path, pc, os.path.join(dir_sub, f'{sub}_centerline.nii.gz'))

        p = part[part.participant_id == sub]
        p = p.iloc[0] if len(p) else {}
        rows.append({'subject': sub, 'sex': p.get('sex', ''), 'height_cm': p.get('height', np.nan),
                     'age': p.get('age', np.nan), 'weight_kg': p.get('weight', np.nan),
                     'L1-L5_length_mm': round(L, 2),
                     'L1top_z_mm': round(z_l1, 2), 'L5bot_z_mm': round(z_l5, 2)})
        print(f"{sub}: L1-L5 = {L:5.1f} mm  (sex {p.get('sex','?')}, height {p.get('height','?')} cm)")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'L1-L5_lengths.csv'), index=False)
    try:
        df.to_excel(os.path.join(out, 'L1-L5_lengths.xlsx'), index=False)
    except Exception as e:
        print('xlsx skipped (install openpyxl/xlsxwriter):', e)

    y = df['L1-L5_length_mm'].to_numpy(float)
    print(f"\nL1-L5: mean {y.mean():.1f} ± {y.std(ddof=0):.1f} mm, range {y.min():.0f}-{y.max():.0f}")
    if df['height_cm'].notna().all():
        r, pr, rho, ps = make_figure(df, os.path.join(out, 'L1-L5_vs_height.png'))
        print(f"vs height: Pearson r={r:.2f} (p={pr:.3f}), Spearman ρ={rho:.2f} (p={ps:.3f})")
    print('Saved to', out)


if __name__ == '__main__':
    main()
