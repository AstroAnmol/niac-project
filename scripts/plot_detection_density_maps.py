#!/usr/bin/env python3
"""
2D maps of debris detection density around the satellite (body frame).

A 3D scatter of ~10,000 locations hides most points behind others. This script
bins space instead and shows the DETECTION FRACTION in each bin:

    fraction = (detected debris in bin) / (all debris in bin)

so every one of the (locations x 72) debris counts, and bins with few samples
don't look misleadingly hot or cold.

Figure panels
  Top row    : projections onto the X-Y, X-Z and Y-Z body planes
               (each pixel averages over the third axis)
  Bottom row : (a) direction map: azimuth/elevation of the debris position as
                   seen from the satellite (where around the satellite detections happen)
               (b) detection fraction vs distance from the satellite
               (c) histogram of detections per location (how many of the 72)

Body frame: X = along velocity, Z = nadir (toward Earth), Y completes the triad.

Usage:
  python3 scripts/plot_detection_density_maps.py              # latest Results/Sim_*
  python3 scripts/plot_detection_density_maps.py --dir Sim_X
  python3 scripts/plot_detection_density_maps.py --bins 30    # finer/coarser grid
"""
import os
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CMAP = LinearSegmentedColormap.from_list(
    'det_density', ['#fff7ec', '#fdd49e', '#fc8d59', '#d7301f', '#7f0000'])
CMAP.set_bad('#d9d9d9')  # bins with too few samples


def get_latest_sim_dir(results_dir, target_dir=None):
    if target_dir is None:
        dirs = glob.glob(os.path.join(results_dir, 'Sim_*'))
        return max(dirs, key=os.path.getmtime) if dirs else None
    if not os.path.isabs(target_dir) and not os.path.isdir(target_dir):
        candidate = os.path.join(results_dir, target_dir)
        if os.path.isdir(candidate):
            return candidate
    return target_dir


def load_data(sim_dir):
    readme = os.path.join(sim_dir, "README.txt")
    key = "Debris file used for detection sim:"
    debris_file = None
    if os.path.exists(readme):
        with open(readme) as f:
            for line in f:
                if key in line:
                    debris_file = line.split(key)[-1].strip()
                    break
    if debris_file is None or not os.path.exists(debris_file):
        print(f"Error: could not find debris file. Checked: {debris_file}")
        return None, None
    df = pd.read_csv(debris_file)

    oes_files = glob.glob(os.path.join(sim_dir, "debris_oes_*.csv"))
    if not oes_files:
        print(f"Error: no debris_oes_*.csv in {sim_dir}")
        return None, None
    oes_file = max(oes_files, key=os.path.getctime)
    print(f"Plotting data from: {debris_file} and {oes_file}")
    oes = pd.read_csv(oes_file)
    detected_ids = set(oes.loc[oes['detected'] == True, 'debris_id'].tolist())
    return df, detected_ids


def eci_to_body(sat_r, sat_v):
    x = sat_v / np.linalg.norm(sat_v)
    z = -sat_r / np.linalg.norm(sat_r)
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, z)).T


def fraction_map(u, v, n_det, n_tot, bins_u, bins_v, min_count):
    """Detection fraction on a 2D grid; NaN where fewer than min_count debris."""
    tot, _, _ = np.histogram2d(u, v, bins=[bins_u, bins_v], weights=n_tot)
    det, _, _ = np.histogram2d(u, v, bins=[bins_u, bins_v], weights=n_det)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = np.where(tot >= min_count, det / tot, np.nan)
    return frac.T  # transpose so rows = v (y-axis)


def main(sim_dir, nbins=25, min_count=72):
    df, detected_ids = load_data(sim_dir)
    if df is None:
        return

    sat = df.iloc[0]
    sat_r = sat[['x', 'y', 'z']].to_numpy(float)
    sat_v = sat[['vx', 'vy', 'vz']].to_numpy(float)

    deb = df.iloc[1:].copy()
    deb['debris_id'] = deb.index - 1
    deb['is_detected'] = deb['debris_id'].isin(detected_ids)

    # One row per unique location, with how many debris it holds and how many were detected
    loc = (deb.groupby(['x', 'y', 'z'], as_index=False)
              .agg(n_debris=('debris_id', 'size'), n_detected=('is_detected', 'sum')))
    rel = loc[['x', 'y', 'z']].to_numpy(float) - sat_r
    bf = (eci_to_body(sat_r, sat_v) @ rel.T).T
    X, Y, Z = bf[:, 0], bf[:, 1], bf[:, 2]
    R = np.linalg.norm(bf, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        AZ = np.degrees(np.arctan2(Y, X))                       # 0 = ahead, +90 = +Y
        EL = np.degrees(np.arcsin(np.clip(Z / np.where(R > 0, R, np.nan), -1, 1)))  # +90 = nadir

    n_det = loc['n_detected'].to_numpy(float)
    n_tot = loc['n_debris'].to_numpy(float)
    per_loc = int(n_tot.max())
    overall = n_det.sum() / n_tot.sum()
    print(f"{len(loc)} locations, {per_loc} debris per location (max); "
          f"overall detection fraction {overall:.4f} ({int(n_det.sum())}/{int(n_tot.sum())})")

    lim = np.nanmax(np.abs(bf)) * 1.02
    edges = np.linspace(-lim, lim, nbins + 1)

    fig, ax = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(f'Debris detection fraction around the satellite: {os.path.basename(sim_dir)}\n'
                 f'(fraction = detected / all debris in each bin; grey = fewer than {min_count} debris)',
                 fontsize=13)

    # Shared color scale for the spatial maps, stretched to the largest bin value
    maps = []
    for (u, v) in [(X, Y), (X, Z), (Y, Z)]:
        maps.append(fraction_map(u, v, n_det, n_tot, edges, edges, min_count))
    vmax = max(np.nanmax(m) if np.isfinite(m).any() else 0 for m in maps) or 1.0

    labels = [('Body X (along velocity, km)', 'Body Y (cross-track, km)', 'Top view: X-Y'),
              ('Body X (along velocity, km)', 'Body Z (nadir, km)', 'Side view: X-Z'),
              ('Body Y (cross-track, km)', 'Body Z (nadir, km)', 'Front view: Y-Z')]
    for a, m, (xl, yl, title) in zip(ax[0], maps, labels):
        im = a.pcolormesh(edges, edges, m, cmap=CMAP, vmin=0, vmax=vmax, shading='auto')
        a.plot(0, 0, marker='D', color='#1f3b73', ms=7, label='Satellite')
        a.set_aspect('equal')
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        a.set_title(title)
        a.legend(loc='upper right', fontsize=8)
        fig.colorbar(im, ax=a, shrink=0.8, label='Detection fraction')
    # Nadir (+Z) is toward Earth; draw it downward so "down" means down
    ax[0, 1].invert_yaxis()
    ax[0, 2].invert_yaxis()

    # (a) direction map: where around the satellite detections happen
    a = ax[1, 0]
    az_edges = np.linspace(-180, 180, 37)
    el_edges = np.linspace(-90, 90, 19)
    m = fraction_map(AZ, EL, n_det, n_tot, az_edges, el_edges, min_count)
    im = a.pcolormesh(az_edges, el_edges, m, cmap=CMAP, vmin=0,
                      vmax=(np.nanmax(m) if np.isfinite(m).any() else 1), shading='auto')
    fig.colorbar(im, ax=a, shrink=0.8, label='Detection fraction')
    a.set_xlabel('Azimuth from velocity direction (deg)\n0 = ahead, ±180 = behind, +90 = +Y')
    a.set_ylabel('Elevation (deg), +90 = nadir')
    a.set_title('Direction map (as seen from the satellite)')
    a.set_xticks(np.arange(-180, 181, 60))
    a.set_yticks(np.arange(-90, 91, 30))
    a.invert_yaxis()

    # (b) detection fraction vs distance
    a = ax[1, 1]
    r_edges = np.linspace(0, np.nanmax(R) * 1.0001, nbins + 1)
    idx = np.clip(np.digitize(R, r_edges) - 1, 0, nbins - 1)
    tot_r = np.bincount(idx, weights=n_tot, minlength=nbins)
    det_r = np.bincount(idx, weights=n_det, minlength=nbins)
    ok = tot_r >= min_count
    frac_r = np.where(ok, det_r / np.where(tot_r > 0, tot_r, 1), np.nan)
    err_r = np.where(ok, np.sqrt(frac_r * (1 - frac_r) / np.where(tot_r > 0, tot_r, 1)), np.nan)
    centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    a.errorbar(centers, frac_r, yerr=err_r, fmt='o-', ms=4, capsize=2, color='#d7301f')
    a.axhline(overall, color='k', ls='--', lw=1,
              label=(f'Average over all debris at all distances:\n'
                     f'{int(n_det.sum())} detected / {int(n_tot.sum())} total = {overall:.3f} '
                     f'({100 * overall:.1f}%)'))
    a.set_xlabel('Distance from satellite (km)')
    a.set_ylabel('Detection fraction')
    a.set_title('Detection fraction vs distance')
    a.set_ylim(bottom=0)
    a.grid(alpha=0.3)
    a.legend(fontsize=9)

    # (c) how many detections per location
    a = ax[1, 2]
    counts = loc['n_detected'].to_numpy(int)
    k_vals, n_locs = np.unique(counts[counts > 0], return_counts=True)
    a.bar(k_vals, n_locs, width=0.9, color='#fc8d59', edgecolor='white')
    a.set_xlabel(f'Detected debris at a location, k (of {per_loc})')
    a.set_ylabel('Number of locations with k detections')
    a.set_title(f'Detections per location ({int((counts == 0).sum())} locations with 0 not shown)')
    a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    a.grid(axis='y', alpha=0.3)

    # Sum check: sum over bars of (k x number of locations) must equal total detections
    sum_from_hist = int((k_vals * n_locs).sum())
    locs_from_hist = int(n_locs.sum())
    total_detected = len(detected_ids)

    a.text(0.97, 0.95,
           f'Locations with >=1 detection: {locs_from_hist}\n'
           f'Sum of k x (locations): {sum_from_hist}\n'
           f'Detected IDs in debris_oes file: {total_detected}',
           transform=a.transAxes, ha='right', va='top', fontsize=10,
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='grey'))
    print("\nDetections-per-location check:")
    print(f"  {'k':>4} | {'locations':>9} | {'k x locations':>13}")
    for k, n in zip(k_vals, n_locs):
        print(f"  {k:4d} | {n:9d} | {k * n:13d}")
    print(f"  total: {locs_from_hist} locations, {sum_from_hist} detections "
          f"(debris_oes file says {total_detected})")

    fig.tight_layout()
    out = os.path.join(sim_dir, 'detection_density_maps.png')
    fig.savefig(out, dpi=200)
    print(f"Plot saved to: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='2D maps of debris detection fraction around the satellite.')
    parser.add_argument('--dir', type=str, help='Results/Sim_* directory (default: latest).')
    parser.add_argument('--bins', type=int, default=25, help='Grid size for the spatial maps.')
    parser.add_argument('--min-count', type=int, default=72,
                        help='Hide bins with fewer debris than this (default 72 = one location).')
    args = parser.parse_args()

    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Results')
    sim_dir = get_latest_sim_dir(results_dir, args.dir)
    if sim_dir:
        main(sim_dir, nbins=args.bins, min_count=args.min_count)
    else:
        print("No simulation directory found.")