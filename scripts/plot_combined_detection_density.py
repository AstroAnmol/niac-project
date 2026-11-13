#!/usr/bin/env python3
"""
Combined 3D detection-density plot from MANY Sim folders.

Every snapshot's debris locations are put in THAT snapshot's satellite body frame
(x = along velocity, y = cross-track, z = nadir) and drawn together in one 3D plot,
colored by how many of the 72 debris at each location were detected.

Detections are read directly from detection_results_*.csv (no need to run
analyze_detections.py / generate_debris_oes.py first).

Usage (from the project folder):
  python3 scripts/plot_combined_detection_density.py                       # all Results/Sim_*
  python3 scripts/plot_combined_detection_density.py --dirs "Results/Sim_*"
  python3 scripts/plot_combined_detection_density.py --hide-zero           # only detected locations
  python3 scripts/plot_combined_detection_density.py --out plots_OneOrbit/combined_density.png

Notes
- Snapshots taken at different points of the orbit are POOLED: the result is an
  orbit-averaged picture, not one physical situation.
- Run from the project folder: README.txt files store the debris-file path relative to it.
"""
import os
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as mpatches


# ---------------------------------------------------------------------------
# Reading one snapshot
# ---------------------------------------------------------------------------
def read_readme(sim_dir):
    """Return (debris_file, sensor_positions_BF list) from a Sim folder's README.txt."""
    readme = os.path.join(sim_dir, "README.txt")
    debris_file, sensors, reading = None, [], False
    if not os.path.exists(readme):
        return None, []
    with open(readme) as f:
        for line in f:
            if "Debris file used for detection sim:" in line:
                debris_file = line.split("Debris file used for detection sim:")[-1].strip()
            if "--- Sensor Positions (Body Frame) ---" in line:
                reading = True
                continue
            if reading:
                if line.startswith("Sensor"):
                    try:
                        parts = line.split('[')[1].split(']')[0].split()
                        sensors.append(np.array([float(p) for p in parts]))
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("---"):
                    reading = False
    return debris_file, sensors


def body_frame_matrix(sat_r, sat_v):
    """Rows = body axes in ECI (same convention as the C++ and the other scripts)."""
    x = sat_v / np.linalg.norm(sat_v)
    z = -sat_r / np.linalg.norm(sat_r)
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.vstack([x, y, z])


def summarize_snapshot(sim_dir):
    """One row per debris LOCATION: body-frame position, n_debris, n_detected."""
    debris_file, sensors = read_readme(sim_dir)
    if debris_file is None or not os.path.exists(debris_file):
        print(f"  skip {os.path.basename(sim_dir)}: debris file not found ({debris_file})")
        return None, None, None
    res_files = glob.glob(os.path.join(sim_dir, "detection_results_*.csv"))
    if not res_files:
        print(f"  skip {os.path.basename(sim_dir)}: no detection_results file")
        return None, None, None

    df = pd.read_csv(debris_file)
    sat = df.iloc[0]
    sat_r = sat[['x', 'y', 'z']].to_numpy(float)
    sat_v = sat[['vx', 'vy', 'vz']].to_numpy(float)

    deb = df.iloc[1:].reset_index(drop=True)          # debris_id = row index here
    det_ids = pd.read_csv(max(res_files, key=os.path.getmtime))['debris_id'].to_numpy(int)
    detected = np.zeros(len(deb), dtype=np.int64)
    detected[det_ids[(det_ids >= 0) & (det_ids < len(deb))]] = 1
    deb = deb.assign(det=detected)

    loc = (deb.groupby(['x', 'y', 'z'], as_index=False, sort=False)
              .agg(n_debris=('det', 'size'), n_detected=('det', 'sum')))
    rel = loc[['x', 'y', 'z']].to_numpy(float) - sat_r
    bf = rel @ body_frame_matrix(sat_r, sat_v).T
    out = pd.DataFrame({'bx': bf[:, 0], 'by': bf[:, 1], 'bz': bf[:, 2],
                        'n_debris': loc['n_debris'].to_numpy(),
                        'n_detected': loc['n_detected'].to_numpy(),
                        'snapshot': os.path.basename(sim_dir)})
    return out, len(det_ids), sensors


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Combine many Sim folders into one 3D detection-density plot.')
    ap.add_argument('--dirs', default='Results/Sim_*', help='Glob for Sim folders (quote it).')
    ap.add_argument('--out', default='combined_detection_density.png', help='Output image path.')
    ap.add_argument('--hide-zero', action='store_true', help='Do not draw locations with 0 detections.')
    ap.add_argument('--zero-color', default='#34495e', help='Color for 0-detection locations.')
    ap.add_argument('--vmax', type=int, default=None, help='Top of color scale (default: largest count seen).')
    ap.add_argument('--show', action='store_true', help='Also open an interactive window (rotatable).')
    args = ap.parse_args()

    sim_dirs = sorted(d for d in glob.glob(args.dirs) if os.path.isdir(d))
    if not sim_dirs:
        print(f"No folders match {args.dirs}")
        return
    print(f"Combining {len(sim_dirs)} Sim folders")

    tables, sensors_all = [], None
    print(f"{'snapshot':>24} | {'locations':>9} | {'debris':>8} | {'detected':>8} | {'fraction':>8}")
    for d in sim_dirs:
        t, n_ids, sensors = summarize_snapshot(d)
        if t is None:
            continue
        if sensors_all is None and len(sensors) == 4:
            sensors_all = sensors
        n_deb, n_det = int(t['n_debris'].sum()), int(t['n_detected'].sum())
        flag = '' if n_det == n_ids else f'   (results file lists {n_ids})'
        print(f"{os.path.basename(d):>24} | {len(t):9d} | {n_deb:8d} | {n_det:8d} | {n_det / n_deb:8.4f}{flag}")
        tables.append(t)
    if not tables:
        print("Nothing to plot.")
        return
    allloc = pd.concat(tables, ignore_index=True)

    tot_deb, tot_det = int(allloc['n_debris'].sum()), int(allloc['n_detected'].sum())
    fr = np.array([t['n_detected'].sum() / t['n_debris'].sum() for t in tables])
    print(f"\nTOTAL: {len(tables)} snapshots, {len(allloc)} locations, {tot_deb} debris, "
          f"{tot_det} detected ({100 * tot_det / tot_deb:.3f}%)")
    print(f"Per-snapshot detection fraction: mean {fr.mean():.4f}, min {fr.min():.4f}, max {fr.max():.4f}")

    det = allloc[allloc['n_detected'] > 0].sort_values('n_detected')   # darkest drawn last
    zero = allloc[allloc['n_detected'] == 0]
    per_loc = int(allloc['n_debris'].max())
    max_seen = int(allloc['n_detected'].max())
    cmax = args.vmax if args.vmax is not None else max(max_seen, 2)
    print(f"Most detections at one location: {max_seen} of {per_loc}; color scale 1-{cmax}")

    if not args.show:
        matplotlib.use('Agg')
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')

    if not args.hide_zero and len(zero):
        ax.scatter(zero['bx'], zero['by'], zero['bz'], c=args.zero_color, s=0.3, alpha=0.08,
                   depthshade=False, label=f'0 detections ({len(zero)} locations)')
    cmap = LinearSegmentedColormap.from_list('det', ['#fdd49e', '#fc8d59', '#d7301f', '#7f0000'])
    if len(det):
        c = det['n_detected'].to_numpy()
        sc = ax.scatter(det['bx'], det['by'], det['bz'], c=c, cmap=cmap, norm=Normalize(1, cmax),
                        s=3 + 14 * np.minimum(c, cmax) / cmax, alpha=0.9, depthshade=False,
                        label=f'>=1 detection ({len(det)} locations)')
        cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
        cb.set_label(f'Detected debris per location (of {per_loc})')

    ax.scatter([0], [0], [0], c='red', s=50, marker='D', label='Satellite (origin)')

    # equal-ish limits
    lim = np.abs(allloc[['bx', 'by', 'bz']].to_numpy()).max()
    for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setter(-lim, lim)

    # wake pyramid (same geometry as the C++: planes at 60 deg)
    L = lim * 1.5
    t60 = np.tan(np.radians(60))
    apex = np.zeros(3)
    c1, c2 = np.array([-L, L * t60, L * t60]), np.array([-L, -L * t60, L * t60])
    c3, c4 = np.array([-L, -L * t60, -L * t60]), np.array([-L, L * t60, -L * t60])
    ax.add_collection3d(Poly3DCollection([[apex, c1, c2], [apex, c2, c3], [apex, c3, c4], [apex, c4, c1]],
                                         alpha=0.08, facecolor='cyan', edgecolor='blue', linewidths=0.4))
    # sensors (from README; first folder that lists all four)
    if sensors_all is not None:
        s = np.array(sensors_all)
        ax.scatter(s[:, 0], s[:, 1], s[:, 2], color='magenta', s=10, label='Sensors')

    ax.set_xlabel('Body X (along velocity, km)')
    ax.set_ylabel('Body Y (cross-track, km)')
    ax.set_zlabel('Body Z (nadir, km)')
    ax.set_title(f'Detections per debris location, {len(tables)} snapshots combined\n'
                 f'({len(allloc)} locations, {tot_det} detected of {tot_deb} debris)')
    h, l = ax.get_legend_handles_labels()
    h.append(mpatches.Patch(color='cyan', alpha=0.3)); l.append('Wake region')
    leg = ax.legend(h, l, loc='upper left', fontsize=8)
    handles = getattr(leg, 'legend_handles', None) or getattr(leg, 'legendHandles', [])  # name differs by matplotlib version
    for hd in handles:
        if hasattr(hd, 'set_sizes'):
            hd.set_sizes([25])
            hd.set_alpha(1)
    plt.tight_layout()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=250)
    print(f"Plot saved to: {args.out}")
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()