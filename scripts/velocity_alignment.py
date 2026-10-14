#!/usr/bin/env python3
"""
Velocity-alignment analysis for debris detection.

For every debris sample this computes:
  theta_deg      angle between debris velocity and satellite velocity (ECI)
  theta_rel_deg  angle between the RELATIVE velocity (v_deb - v_sat) and the
                 satellite velocity, i.e. the direction the debris moves as seen
                 from the satellite (0 = moving ahead along-track, 180 = coming
                 straight back at it)
  v_rel          relative speed |v_deb - v_sat| (same units as the CSV)

It then tests whether these relate to the chance of being detected:
  - detection RATE vs angle (binned, with binomial error bars)
  - point-biserial correlation and medians (detected vs undetected)
  - Mann-Whitney U test if scipy is installed
  - the same correlation split by location octant (to check for confounding)

Usage (from the repo root, place this file next to your other plot script):
  python3 scripts/velocity_alignment.py              # latest Results/Sim_*
  python3 scripts/velocity_alignment.py --dir Sim_X  # a specific run
  python3 scripts/velocity_alignment.py --show       # also open the plot window
"""
import os
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

NUM_HEADINGS = 72  # debris generated with 72 sequential heading angles


# ---------------------------------------------------------------------------
# Loading (same logic as the existing plotting script)
# ---------------------------------------------------------------------------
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

    detected_ids = set()
    oes_files = glob.glob(os.path.join(sim_dir, "debris_oes_*.csv"))
    if oes_files:
        oes_file = max(oes_files, key=os.path.getctime)
        print(f"Loading detection info from: {oes_file}")
        oes = pd.read_csv(oes_file)
        detected_ids = set(oes.loc[oes['detected'] == True, 'debris_id'].tolist())
    else:
        print(f"Warning: no debris_oes_*.csv in {sim_dir}")
    return df, detected_ids


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def eci_to_body(sat_r, sat_v):
    """Body frame: x along velocity, z toward Earth (nadir), y completes."""
    x = sat_v / np.linalg.norm(sat_v)
    z = -sat_r / np.linalg.norm(sat_r)
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, z)).T


def angle_between_deg(a, b):
    """Angle (deg) between each row of a (N,3) and vector b (3,)."""
    dot = np.sum(a * b, axis=-1)
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b)
    with np.errstate(invalid='ignore', divide='ignore'):
        cosang = np.where(norms > 0, dot / norms, np.nan)
    return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))


def octant_name(r):
    return "({}, {}, {})".format(*["+" if c >= 0 else "-" for c in r])


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def binned_rate(x, detected, bins, min_count=1):
    """Detection rate per bin with binomial standard error (ignores NaN)."""
    ok = np.isfinite(x)
    x, detected = x[ok], detected[ok]
    idx = np.clip(np.digitize(x, bins) - 1, 0, len(bins) - 2)
    centers, rates, errs, counts = [], [], [], []
    for i in range(len(bins) - 1):
        mask = idx == i
        n = int(mask.sum())
        if n < min_count:
            continue
        p = detected[mask].mean()
        centers.append(0.5 * (bins[i] + bins[i + 1]))
        rates.append(p)
        errs.append(np.sqrt(p * (1 - p) / n))
        counts.append(n)
    return np.array(centers), np.array(rates), np.array(errs), np.array(counts)


def point_biserial(x, detected):
    """Pearson correlation between a continuous variable and a 0/1 outcome."""
    y = detected.astype(float)
    ok = np.isfinite(x)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return np.corrcoef(x[ok], y[ok])[0, 1]


def make_bins(x, nbins):
    lo, hi = np.nanmin(x), np.nanmax(x)
    if hi == lo:
        hi = lo + 1.0
    pad = 1e-9 * (hi - lo)
    return np.linspace(lo - pad, hi + pad, nbins + 1)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def analyze(sim_dir, nbins=36, show=False):
    df, detected_ids = load_data(sim_dir)
    if df is None:
        return

    sat = df.iloc[0]
    sat_r = sat[['x', 'y', 'z']].to_numpy(float)
    sat_v = sat[['vx', 'vy', 'vz']].to_numpy(float)

    deb = df.iloc[1:].copy()
    deb['debris_id'] = deb.index - 1
    deb['detected'] = deb['debris_id'].isin(detected_ids)

    v_deb = deb[['vx', 'vy', 'vz']].to_numpy(float)
    r_rel = deb[['x', 'y', 'z']].to_numpy(float) - sat_r
    v_rel = v_deb - sat_v

    deb['theta_deg'] = angle_between_deg(v_deb, sat_v)
    deb['theta_rel_deg'] = angle_between_deg(v_rel, sat_v)
    deb['v_rel'] = np.linalg.norm(v_rel, axis=1)
    deb['heading_deg'] = (deb['debris_id'] % NUM_HEADINGS) * 360.0 / NUM_HEADINGS
    r_bf = (eci_to_body(sat_r, sat_v) @ r_rel.T).T
    deb['octant'] = [octant_name(r) for r in r_bf]

    det = deb['detected'].to_numpy()
    n_det, n_tot = int(det.sum()), len(det)

    # ---------------- printed statistics ----------------
    print(f"\nSimulation: {sim_dir}")
    print(f"Overall detection rate: {det.mean():.4f}  ({n_det}/{n_tot})\n")
    print(f"{'variable':>14} | {'median det':>11} | {'median undet':>12} | {'point-biserial r':>16}")
    print("-" * 64)
    for col in ['theta_deg', 'theta_rel_deg', 'v_rel']:
        x = deb[col].to_numpy(float)
        md = np.nanmedian(x[det]) if n_det else np.nan
        mu = np.nanmedian(x[~det]) if n_tot - n_det else np.nan
        print(f"{col:>14} | {md:11.4f} | {mu:12.4f} | {point_biserial(x, det):+16.4f}")

    try:
        from scipy.stats import mannwhitneyu
        if 0 < n_det < n_tot:
            print("\nMann-Whitney U (do detected and undetected distributions differ?)")
            for col in ['theta_deg', 'theta_rel_deg', 'v_rel']:
                x = deb[col].to_numpy(float)
                ok = np.isfinite(x)
                p = mannwhitneyu(x[det & ok], x[~det & ok]).pvalue
                print(f"  {col:>14}: p = {p:.3g}")
    except ImportError:
        print("\n(Install scipy for a significance test: pip install scipy)")

    print("\nBy location octant (checks whether position is driving the result):")
    print(f"{'octant':>11} | {'N':>7} | {'det rate':>8} | {'r(theta)':>8} | {'r(theta_rel)':>12}")
    for octn, g in deb.groupby('octant'):
        gd = g['detected'].to_numpy()
        print(f"{octn:>11} | {len(g):7d} | {gd.mean():8.3f} | "
              f"{point_biserial(g['theta_deg'].to_numpy(float), gd):+8.3f} | "
              f"{point_biserial(g['theta_rel_deg'].to_numpy(float), gd):+12.3f}")

    out_csv = os.path.join(sim_dir, 'velocity_alignment.csv')
    deb[['debris_id', 'detected', 'theta_deg', 'theta_rel_deg', 'v_rel',
         'heading_deg', 'octant']].to_csv(out_csv, index=False)
    print(f"\nPer-debris angles saved to: {out_csv}")

    # ---------------- plots ----------------
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    overall = det.mean()

    # (a) distribution of theta, detected vs undetected
    b = make_bins(deb['theta_deg'], nbins)
    a = ax[0, 0]
    a.hist(deb.loc[~det, 'theta_deg'], bins=b, density=True, alpha=0.5,
           color='gray', label=f'Undetected ({n_tot - n_det})')
    a.hist(deb.loc[det, 'theta_deg'], bins=b, density=True, alpha=0.6,
           color='orange', label=f'Detected ({n_det})')
    a.set_xlabel(r'$\theta$ between $v_{deb}$ and $v_{sat}$ (deg)')
    a.set_ylabel('Probability density')
    a.set_title(r'Distribution of $\theta$')
    a.legend()

    # (b, c, d) detection rate vs each variable
    panels = [
        (ax[0, 1], 'theta_deg', r'$\theta$ between $v_{deb}$ and $v_{sat}$ (deg)'),
        (ax[0, 2], 'theta_rel_deg', r'Angle between $v_{rel}$ and $v_{sat}$ (deg)'),
        (ax[1, 0], 'v_rel', r'$|v_{rel}|$ (CSV units)'),
    ]
    for a, col, label in panels:
        x = deb[col].to_numpy(float)
        c, r, e, _ = binned_rate(x, det, make_bins(x, nbins))
        a.errorbar(c, r, yerr=e, fmt='o-', ms=4, capsize=2, color='tab:orange')
        a.axhline(overall, color='k', ls='--', lw=1, label=f'Overall {overall:.3f}')
        a.set_xlabel(label)
        a.set_ylabel('Detection rate')
        a.set_title(f'Detection rate vs {col}  (r = {point_biserial(x, det):+.3f})')
        a.set_ylim(bottom=0)
        a.grid(alpha=0.3)
        a.legend()

    # (e) 2D detection rate: theta vs relative speed
    a = ax[1, 1]
    tb = make_bins(deb['theta_deg'], 24)
    vb = make_bins(deb['v_rel'], 24)
    tot2d, _, _ = np.histogram2d(deb['theta_deg'], deb['v_rel'], bins=[tb, vb])
    det2d, _, _ = np.histogram2d(deb.loc[det, 'theta_deg'], deb.loc[det, 'v_rel'], bins=[tb, vb])
    with np.errstate(invalid='ignore', divide='ignore'):
        rate2d = np.where(tot2d >= 5, det2d / tot2d, np.nan)
    m = a.pcolormesh(tb, vb, rate2d.T, cmap='Oranges', vmin=0, vmax=1, shading='auto')
    fig.colorbar(m, ax=a, label='Detection rate (bins with N>=5)')
    a.set_xlabel(r'$\theta$ (deg)')
    a.set_ylabel(r'$|v_{rel}|$')
    a.set_title(r'Detection rate in ($\theta$, $|v_{rel}|$)')

    # (f) sanity check: generator heading index vs physical angle theta
    a = ax[1, 2]
    a.scatter(deb.loc[~det, 'heading_deg'], deb.loc[~det, 'theta_deg'],
              s=3, alpha=0.2, color='gray', label='Undetected')
    a.scatter(deb.loc[det, 'heading_deg'], deb.loc[det, 'theta_deg'],
              s=3, alpha=0.4, color='orange', label='Detected')
    a.set_xlabel('Generator heading angle (deg)  [debris_id % 72]')
    a.set_ylabel(r'$\theta$ (deg)')
    a.set_title(r'What the heading index means physically')
    a.grid(alpha=0.3)
    a.legend(markerscale=4)

    fig.suptitle(f'Velocity alignment vs detection: {os.path.basename(sim_dir)}', fontsize=14)
    fig.tight_layout()
    out_png = os.path.join(sim_dir, 'velocity_alignment_analysis.png')
    fig.savefig(out_png, dpi=200)
    print(f"Plot saved to: {out_png}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Angle between debris and satellite velocity vs detection.')
    parser.add_argument('--dir', type=str, help='Results/Sim_* directory (default: latest).')
    parser.add_argument('--bins', type=int, default=36, help='Number of angle bins.')
    parser.add_argument('--show', action='store_true', help='Open the plot window as well as saving.')
    args = parser.parse_args()

    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Results')
    sim_dir = get_latest_sim_dir(results_dir, args.dir)
    if sim_dir:
        analyze(sim_dir, nbins=args.bins, show=args.show)
    else:
        print("No simulation directory found.")