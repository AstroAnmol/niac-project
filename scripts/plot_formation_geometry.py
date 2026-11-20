#!/usr/bin/env python3
"""
Formation geometry of the best boom configuration found by the boom sweep.

Reads best_config.json written by bin/boom_sweep and draws the four booms in the
satellite body frame (x = along velocity, y = right / cross-track, z = nadir):
a 3D view, the three body-plane projections, and a table of lengths and angles.

Usage (from the project folder):
  python3 scripts/plot_formation_geometry.py Results/Sweep_<timestamp>/best_config.json
  python3 scripts/plot_formation_geometry.py Results/Sweep_<timestamp>            # folder works too
  python3 scripts/plot_formation_geometry.py <...> --out my_figure.png --show
"""
import argparse
import json
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

BOOM_COLORS = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd']


def _numbers(x):
    """best_config.json is written by Boost, which stores every value as a string."""
    if isinstance(x, dict):
        return {k: _numbers(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_numbers(v) for v in x]
    if isinstance(x, str):
        if x in ('true', 'false'):
            return x == 'true'
        try:
            return int(x)
        except ValueError:
            try:
                return float(x)
            except ValueError:
                return x
    return x


def load_best(path):
    if os.path.isdir(path):
        path = os.path.join(path, 'best_config.json')
    with open(path) as f:
        cfg = _numbers(json.load(f))
    booms = sorted(cfg['booms'], key=lambda b: int(b['boom']))
    return path, cfg, booms


def draw_projection(ax, booms, i, j, labels, title):
    ax.plot(0, 0, 's', color='black', markersize=7, zorder=5)
    for b, col in zip(booms, BOOM_COLORS):
        c = np.array(b['corner_BF_km'], float) * 1000.0
        s = np.array(b['sensor_BF_km'], float) * 1000.0
        ax.plot([c[i], s[i]], [c[j], s[j]], '-', color=col, lw=2.5)
        ax.plot(s[i], s[j], 'o', color=col, markersize=7, markeredgecolor='black', zorder=6)
        ax.annotate(f"B{b['boom']}", (s[i], s[j]), textcoords='offset points', xytext=(5, 5),
                    color=col, fontsize=9, fontweight='bold')
    ax.axhline(0, color='grey', lw=0.5)
    ax.axvline(0, color='grey', lw=0.5)
    ax.set_xlabel(labels[i])
    ax.set_ylabel(labels[j])
    ax.set_title(title, fontsize=10)
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(alpha=0.3)


def main():
    ap = argparse.ArgumentParser(description='Plot the best boom formation from a boom sweep.')
    ap.add_argument('best', help='best_config.json or the Sweep_* folder containing it')
    ap.add_argument('--out', default=None, help='Output image (default: formation_geometry.png next to the json)')
    ap.add_argument('--show', action='store_true', help='Also open an interactive window')
    args = ap.parse_args()
    if not args.show:
        matplotlib.use('Agg')

    path, cfg, booms = load_best(args.best)
    out = args.out or os.path.join(os.path.dirname(path), 'formation_geometry.png')

    labels = ['Body X: along velocity (m)', 'Body Y: cross-track, right (m)', 'Body Z: nadir (m)']
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 0.55], width_ratios=[1.35, 1, 1])
    fig.suptitle('Formation Geometry', fontsize=18, fontweight='bold')
    k = cfg.get('min_sensors_per_detection', 1)
    rule = 'any sensor' if k == 1 else f'at least {k} different sensors'
    fig.text(0.5, 0.935,
             f"Best boom configuration: {cfg['avg_detections_per_time_point']:.1f} debris per time point seen by {rule} "
             f"(average over {cfg['num_time_points']} orbit time points, "
             f"{100 * cfg['detection_fraction']:.2f}% of {cfg['debris_per_time_point']} debris each)",
             ha='center', fontsize=11)

    # --- 3D view ---------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0:2, 0], projection='3d')
    pts = [np.zeros(3)]
    for b, col in zip(booms, BOOM_COLORS):
        c = np.array(b['corner_BF_km'], float) * 1000.0
        s = np.array(b['sensor_BF_km'], float) * 1000.0
        pts.append(s)
        ax3.plot([c[0], s[0]], [c[1], s[1]], [c[2], s[2]], '-', color=col, lw=3,
                 label=f"Boom {b['boom']}: {1000 * b['length_km']:.0f} m")
        ax3.scatter(*s, color=col, s=60, edgecolor='black', depthshade=False)
        ax3.text(*s, f"  S{b['boom']}", color=col, fontsize=10, fontweight='bold')
    ax3.scatter(0, 0, 0, color='black', marker='s', s=70, label='Satellite (30x20x20 cm, not to scale)')
    span = max(np.abs(np.array(pts)).max(), 1.0) * 1.15
    # direction arrows
    ax3.quiver(0, 0, 0, span * 0.8, 0, 0, color='black', arrow_length_ratio=0.08, lw=1.5)
    ax3.text(span * 0.85, 0, 0, 'velocity', fontsize=9)
    ax3.quiver(0, 0, 0, 0, 0, span * 0.6, color='dimgrey', arrow_length_ratio=0.1, lw=1.2)
    ax3.text(0, 0, span * 0.65, 'nadir', fontsize=9, color='dimgrey')
    ax3.set_xlim(-span, span)
    # Flip BOTH y and z: nadir drawn downward without mirroring the right-handed body frame
    # (flipping only z would show a mirror image, with +y on the wrong side)
    ax3.set_ylim(span, -span)
    ax3.set_zlim(span, -span)
    ax3.set_xlabel('X along velocity (m)')
    ax3.set_ylabel('Y cross-track (m)')
    ax3.set_zlabel('Z nadir (m)')
    try:
        ax3.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    ax3.view_init(elev=22, azim=-60)
    ax3.legend(loc='upper left', fontsize=8)
    ax3.set_title('3D view (body frame)', fontsize=11)

    # --- projections -----------------------------------------------------------------------
    # Each panel is a true (unmirrored) view; the title says where you are looking from.
    axt_ = fig.add_subplot(gs[0, 1])
    draw_projection(axt_, booms, 0, 1, labels, 'Top view (X-Y), looking down from zenith')
    axt_.invert_yaxis()   # +Y (satellite's right) drawn downward when seen from above
    axz = fig.add_subplot(gs[0, 2])
    draw_projection(axz, booms, 0, 2, labels, 'Side view (X-Z), seen from the +Y (right) side')
    axz.invert_yaxis()    # nadir down
    axf = fig.add_subplot(gs[1, 1])
    draw_projection(axf, booms, 1, 2, labels, 'Front view (Y-Z), satellite flying toward you')
    axf.invert_xaxis()    # facing the satellite, its right (+Y) is on your left
    axf.invert_yaxis()    # nadir down

    # detections per time point for the best configuration
    axd = fig.add_subplot(gs[1, 2])
    per = cfg.get('per_time_point', [])
    if per:
        t = [p['time_s'] / 60.0 for p in per]
        d = [p['detections'] for p in per]
        axd.plot(t, d, 'o-', color='#444444', ms=3)
        axd.axhline(cfg['avg_detections_per_time_point'], color='#d62728', ls='--', lw=1, label='orbit average')
        axd.set_xlabel('Time since start (min)')
        axd.set_ylabel('Detected debris')
        axd.set_title('Detections along the orbit', fontsize=10)
        axd.legend(fontsize=8)
        axd.grid(alpha=0.3)
    else:
        axd.axis('off')

    # --- table -----------------------------------------------------------------------------
    axt = fig.add_subplot(gs[2, :])
    axt.axis('off')
    rows = []
    for b in booms:
        s = np.array(b['sensor_BF_km'], float) * 1000.0
        rows.append([f"Boom {b['boom']}", f"{1000 * b['length_km']:.1f}", f"{b['polar_deg']:.2f}",
                     f"{b['azimuth_deg']:.2f}", f"[{s[0]:.1f}, {s[1]:.1f}, {s[2]:.1f}]",
                     f"{b.get('avg_debris_seen_by_this_sensor', b.get('avg_detections_this_boom_alone', float('nan'))):.1f}"])
    tbl = axt.table(cellText=rows,
                    colLabels=['Boom', 'Length (m)', 'Polar from +X (deg)', 'Azimuth (deg)',
                               'Sensor position [x, y, z] (m)', 'Avg debris this sensor sees'],
                    bbox=[0, 0.28, 1, 0.72], cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    for r, col in enumerate(BOOM_COLORS, start=1):
        tbl[r, 0].set_text_props(color=col, fontweight='bold')
    note = ('Polar = angle from the velocity direction (+X). Azimuth = rotation from the corner\'s Z (nadir/zenith) '
            'side (0 deg) toward its Y side (90 deg).')
    if cfg.get('best_case_check'):
        note += '   Check: ' + cfg['best_case_check']
    axt.text(0.5, 0.05, note, ha='center', fontsize=8.5, color='dimgrey', transform=axt.transAxes)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=200)
    print(f"Formation geometry saved to: {out}")
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
