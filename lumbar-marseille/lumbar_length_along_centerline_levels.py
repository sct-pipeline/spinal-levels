"""
TL;DR: Compute the lumbar spinal cord length from the top of L1 to the bottom of L5 along the spinal cord centerline
from the L1-L5 spinal level masks shared by Sergio (2026-12-07; one level per file, as the lumbar-epfl masks).

Same measurement as ../lumbar-epfl/lumbar_length_along_centerline.py (-metric top-bottom), so the numbers are
comparable to the other lumbar datasets:
    1. The centerline is fitted to the union of the L1-L5 level masks (no whole spinal cord mask is shared) using SCT's
       get_centerline() with ParamCenterline (default: polyfit; bspline follows the jagged edge of these short masks
       and overestimates the length, see compare_centerline_fitting.py), and converted to physical space (mm).
    2. The end points: top edge of the most superior L1 slice and bottom edge of the most inferior L5 slice (axial
       slices in RPI, both end slices included) in which the centerline lies inside the level, i.e. where the
       centerline crosses the level boundary. The partial end slices, where the oblique level boundary (tilted cord
       on the sagittal T2w) covers only a part of the cord, are ignored; they would add ~0.7 mm.
    3. The length is the arc length of the centerline between the two end points.

One image per subject (-image-type, default T2w: sagittal T2w; acq-zoomit_T2w: axial ZOOMit T2w, short field of
view, for the T2w vs. ZOOMit comparison, see compare_t2w_zoomit.py), from the session -session (default ses-SPpre,
the T2w is available for all subjects), or from another session when the subject has no such image in -session (the
first one in alphabetical order; e.g. ZOOMit only in ses-SPanat or ses-SPpost). According to Sergio's export, the
level bounds are the same for all sessions of a subject.

Images where L1 or L5 reaches the first or last axial slice are flagged ('at_fov_edge'): the level may be cut by the
field of view, so the length may be underestimated.

Input:
    -i : spinal_levels_L1-L5 folder (<subject>/<session>/<image>/<image>_level-L1.nii.gz ... _level-L5.nii.gz)
    -participants : participants.tsv with the sex and height per session

Output (in -o, default: two levels above -i, i.e. ~/data/spinal-levels/lumbar-marseille):
    lumbar_length_L1-L5_along_centerline_levels.csv (T2w)
    or lumbar_length_L1-L5_along_centerline_levels_<image-type>.csv:
        subject, session, image, length_L1-L5_along_centerline_mm, at_fov_edge, sex, height, and Sergio's L1-L5 length
        (L1_L5_length_mm in analysis/distances_per_subject.tsv) for comparison
    centerline_levels/<image>_centerline.nii.gz : fitted centerline for visual QC

The script requires the SCT conda environment:
    source ${SCT_DIR}/python/etc/profile.d/conda.sh && conda activate venv_sct

Example:
    python lumbar_length_along_centerline_levels.py \
        -i ~/data/spinal-levels/lumbar-marseille/from_Sergio_2026-12-07/spinal_levels_L1-L5
    python lumbar_length_along_centerline_levels.py \
        -i ~/data/spinal-levels/lumbar-marseille/from_Sergio_2026-12-07/spinal_levels_L1-L5 -image-type acq-zoomit_T2w

Author: Jan Valosek
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from spinalcordtoolbox.image import Image
from spinalcordtoolbox.centerline.core import ParamCenterline, get_centerline
from spinalcordtoolbox.types import Centerline

DATA_DIR = os.path.expanduser('~/data/data.neuro.polymtl.ca/lumbar-marseille')
LEVELS = ['L1', 'L2', 'L3', 'L4', 'L5']


def get_level_crossing(mask, arr_ctl, point):
    """
    Position where the centerline enters or leaves a spinal level, in RPI slice index: 'top': top edge of the most
    superior slice in which the centerline lies inside the level; 'bottom': bottom edge of the most inferior one.
    Unlike the most superior/inferior slice of the level mask, this ignores the partial end slices where an oblique
    level boundary covers only a part of the cord (e.g. a tilted cord on a sagittal image).
    :param mask: level mask (bool array, RPI)
    :param arr_ctl: centerline in RPI voxel coordinates (3 x n, one point per axial slice)
    :param point: 'top' or 'bottom'
    :return: slice position (float, in slices); NaN if the centerline never enters the level
    """
    ix, iy, iz = (np.clip(np.round(arr_ctl[i]).astype(int), 0, mask.shape[i] - 1) for i in range(3))
    z = iz[mask[ix, iy, iz]]
    if len(z) == 0:
        return np.nan
    return z.max() + 0.5 if point == 'top' else z.min() - 0.5


def fit_centerline(im_seg, param_centerline, fname_out=None):
    """
    Fit the centerline to a spinal cord mask (as in ../lumbar-epfl/lumbar_length_along_centerline.py).
    :param im_seg: spinal cord mask (SCT Image), RPI
    :return: Centerline (SCT) in physical space (mm), and the centerline in RPI voxel coordinates (3 x n)
    """
    im_ctl, arr_ctl, arr_ctl_der, _ = get_centerline(im_seg, param=param_centerline, verbose=0, space='pix')
    points = im_seg.transfo_pix2phys(arr_ctl.T, mode='absolute')
    deriv = im_seg.transfo_pix2phys(arr_ctl_der.T, mode='relative')
    if fname_out:
        im_ctl.save(fname_out, mutable=True, verbose=0)
    return Centerline(*points.T, *deriv.T), arr_ctl


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('-i', required=True, help='spinal_levels_L1-L5 folder from Sergio.')
    parser.add_argument('-image-type', default='T2w',
                        help='Image type, i.e. the part of the image name after the session (T2w or acq-zoomit_T2w). '
                             'Default: %(default)s')
    parser.add_argument('-session', default='ses-SPpre',
                        help='Preferred session; another one is used when the subject has no such image in it. '
                             'Default: %(default)s')
    parser.add_argument('-participants', default=os.path.join(DATA_DIR, 'participants.tsv'),
                        help='participants.tsv. Default: %(default)s')
    parser.add_argument('-o', help='Output folder. Default: two levels above -i.')
    # polyfit, not bspline (default in the other lumbar scripts): fitted only to the short L1-L5 masks, the bspline
    # follows the jagged mask edge (sub-voxel wiggles, hooks at the ends) and adds 4.0 ± 2.0 mm to the length (see
    # compare_centerline_fitting.py)
    parser.add_argument('-centerline-algo', choices=['polyfit', 'bspline', 'linear', 'nurbs'], default='polyfit')
    parser.add_argument('-centerline-smooth', type=int, default=30)
    args = parser.parse_args()
    dir_in = os.path.abspath(os.path.expanduser(args.i))
    dir_out = os.path.abspath(os.path.expanduser(args.o)) if args.o else os.path.dirname(os.path.dirname(dir_in))
    dir_qc = os.path.join(dir_out, 'centerline_levels')
    os.makedirs(dir_qc, exist_ok=True)
    param_centerline = ParamCenterline(algo_fitting=args.centerline_algo, smooth=args.centerline_smooth, minmax=True)

    rows = []
    for subject in sorted(d for d in os.listdir(dir_in) if d.startswith('sub-')):
        sessions = sorted(d for d in os.listdir(os.path.join(dir_in, subject))
                          if os.path.isdir(os.path.join(dir_in, subject, d, f'{subject}_{d}_{args.image_type}')))
        if not sessions:
            print(f'WARNING: {subject}: no {args.image_type} image; skipping.')
            continue
        session = args.session if args.session in sessions else sessions[0]
        if session != args.session:
            print(f'WARNING: {subject}: no {args.image_type} in {args.session}; {session} used.')
        image = f'{subject}_{session}_{args.image_type}'
        dir_image = os.path.join(dir_in, subject, session, image)
        fnames = {level: os.path.join(dir_image, f'{image}_level-{level}.nii.gz') for level in LEVELS}
        missing = [os.path.basename(f) for f in fnames.values() if not os.path.exists(f)]
        if missing:
            print(f'WARNING: {subject}: {", ".join(missing)} not found; skipping.')
            continue

        # RPI: the third axis is the S-I axis (slice 0 is the most inferior)
        masks = {level: Image(f).change_orientation('RPI') for level, f in fnames.items()}
        # L1 or L5 reaching the first or last slice: may be cut by the field of view
        at_fov_edge = bool(np.where(masks['L1'].data > 0)[2].max() == masks['L1'].dim[2] - 1 or
                           np.where(masks['L5'].data > 0)[2].min() == 0)

        # Centerline fitted to the union of the L1-L5 masks
        im_seg = masks['L1'].copy()
        im_seg.data = np.any([m.data > 0 for m in masks.values()], axis=0).astype(np.uint8)
        centerline, arr_ctl = fit_centerline(im_seg, param_centerline,
                                             fname_out=os.path.join(dir_qc, f'{image}_centerline.nii.gz'))
        length_at_slice = interp1d(arr_ctl[2], centerline.incremental_length, fill_value='extrapolate')
        # Where the centerline enters L1 (top) and leaves L5 (bottom)
        z_top = get_level_crossing(masks['L1'].data > 0, arr_ctl, 'top')
        z_bottom = get_level_crossing(masks['L5'].data > 0, arr_ctl, 'bottom')
        length = float(length_at_slice(z_top) - length_at_slice(z_bottom))
        print(f'{image}: length top L1 – bottom L5 = {length:.1f} mm along the centerline'
              f'{" (L1 or L5 at the edge of the field of view)" if at_fov_edge else ""}')
        rows.append({'subject': subject, 'session': session, 'image': image,
                     'length_L1-L5_along_centerline_mm': length, 'at_fov_edge': at_fov_edge})
    df = pd.DataFrame(rows)

    # Sex and height of the session used
    df_participants = pd.read_csv(os.path.expanduser(args.participants), sep='\t')
    df = df.merge(df_participants[['participant_id', 'session_id', 'sex', 'height']], how='left',
                  left_on=['subject', 'session'], right_on=['participant_id', 'session_id'])
    df = df.drop(columns=['participant_id', 'session_id'])

    # Sergio's L1-L5 length (his own centerline), for comparison
    fname_sergio = os.path.join(dir_in, 'analysis', 'distances_per_subject.tsv')
    if os.path.exists(fname_sergio):
        df_sergio = pd.read_csv(fname_sergio, sep='\t')[['subject', 'L1_L5_length_mm']]
        df = df.merge(df_sergio.rename(columns={'L1_L5_length_mm': 'L1_L5_length_mm_sergio'}), how='left',
                      on='subject')
        diff = df['length_L1-L5_along_centerline_mm'] - df['L1_L5_length_mm_sergio']
        print(f'Difference to Sergio\'s L1-L5 length: {diff.mean():+.1f} ± {diff.std():.1f} mm '
              f'[{diff.min():+.1f}, {diff.max():+.1f}]')

    suffix = '' if args.image_type == 'T2w' else f'_{args.image_type}'
    fname_csv = os.path.join(dir_out, f'lumbar_length_L1-L5_along_centerline_levels{suffix}.csv')
    df.to_csv(fname_csv, index=False)
    print(df.to_string())
    print(f'CSV file saved in {fname_csv}. Centerlines saved in {dir_qc}.')


if __name__ == '__main__':
    main()
