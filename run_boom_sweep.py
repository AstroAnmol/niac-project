#!/usr/bin/env python3
"""
One command for the whole boom formation study:

  1. builds bin/boom_sweep
  2. runs the sweep (outer loop: boom lengths, inner loop: boom angles) and keeps the
     configuration with the highest orbit-averaged detections as the best case
  3. re-runs the best case with the normal simulation (Debris_*/Sim_* folders)
  4. draws formation_geometry.png for the best case
  5. runs the plotting scripts listed under "plot_scripts" in the config on the best case

Usage (from the project folder):
  python3 run_boom_sweep.py                              # uses sweep_config.json
  python3 run_boom_sweep.py --config my_sweep.json
  python3 run_boom_sweep.py --plots-only Results/Sweep_20261119_143701   # redo plots only
  python3 run_boom_sweep.py --no-build

Everything for one sweep ends up in Results/Sweep_<timestamp>/.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(ROOT, 'scripts')

# How each plotting script is called. "snapshot" scripts run once per Sim_* folder.
PER_SNAPSHOT = {
    'analyze_detections.py':            lambda d: ['--dir', d],
    'generate_debris_oes.py':           lambda d: [d],
    'plot_debris.py':                   lambda d: ['--dir', d, '--save'],
    'plot_oe_analysis.py':              lambda d: ['--dir', d, '--save'],
    'plot_velocity_analysis.py':        lambda d: ['--dir', d, '--save'],
    'plot_debris_detection_density.py': lambda d: ['--dir', d, '--save'],
    'plot_detection_density_maps.py':   lambda d: ['--dir', d],
    'velocity_alignment.py':            lambda d: ['--dir', d],
}
WHOLE_ORBIT = {
    # trailing "/" makes these scripts save their figures inside the sweep folder
    'plot_combined_detection_density.py': lambda s, dirs: ['--dirs', os.path.join(s, 'Sim_*'),
                                                           '--out', os.path.join(s, 'combined_detection_density.png')],
    'plot_full_orbit_analysis.py':        lambda s, dirs: ['--results-dir', s + '/', '--save'],
    'plot_full_orbit_debris_animation.py': lambda s, dirs: ['--results-dir', s + '/', '--save'],
}
# Scripts that need the outputs of other scripts first
NEEDS_OES = {'plot_debris.py', 'plot_oe_analysis.py', 'plot_velocity_analysis.py',
             'plot_debris_detection_density.py', 'plot_detection_density_maps.py',
             'velocity_alignment.py'}
ORDER = ['analyze_detections.py', 'generate_debris_oes.py']


def run(cmd, env=None):
    print('\n$ ' + ' '.join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env=env)


def load_config(path):
    with open(path) as f:
        return json.load(f)


def run_sweep(config_path, threads):
    env = dict(os.environ)
    if threads:
        env['OMP_NUM_THREADS'] = str(threads)
    print(f'\n$ ./bin/boom_sweep {config_path}', flush=True)
    proc = subprocess.Popen([os.path.join(ROOT, 'bin', 'boom_sweep'), config_path], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    sweep_dir = None
    quiet_prefixes = ('Debris samples saved', 'Propagating satellite', 'Reading future state', 'Simulating detections',
                      'Detection results saved', 'Simulation metadata saved', '=====', 'Simulation Complete')
    for line in proc.stdout:
        if line.startswith('SWEEP_DIR='):
            sweep_dir = line.strip().split('=', 1)[1]
            continue
        if line.strip() == '' or line.startswith(quiet_prefixes):
            continue  # per-time-point chatter from the best-case re-run
        print(line, end='', flush=True)
    if proc.wait() != 0 or sweep_dir is None:
        sys.exit('boom_sweep failed (see messages above).')
    return sweep_dir


def make_plots(sweep_dir, cfg):
    env = dict(os.environ, MPLBACKEND='Agg')  # never block on plt.show()
    failures = []

    # formation geometry: always
    if run([sys.executable, os.path.join(SCRIPTS, 'plot_formation_geometry.py'), sweep_dir], env) != 0:
        failures.append('plot_formation_geometry.py')

    wanted = list(dict.fromkeys(cfg.get('plot_scripts', [])))
    if 'plot_debris_comparison.py' in wanted:
        print('Note: plot_debris_comparison.py compares 4 runs on the SAME debris, so it is skipped here.')
        wanted.remove('plot_debris_comparison.py')
    for s in wanted:
        if s not in PER_SNAPSHOT and s not in WHOLE_ORBIT and not os.path.exists(os.path.join(SCRIPTS, s)):
            print(f'Warning: scripts/{s} not found, skipping')
    if any(s in NEEDS_OES for s in wanted):
        wanted = ORDER + [s for s in wanted if s not in ORDER]
    elif 'generate_debris_oes.py' in wanted and 'analyze_detections.py' not in wanted:
        wanted = ['analyze_detections.py'] + wanted

    sims = sorted(glob.glob(os.path.join(sweep_dir, 'Sim_*')))
    if not sims:
        print(f'No Sim_* folders in {sweep_dir} (was write_best_case false?). Only formation geometry was made.')
        return failures

    choice = cfg.get('plot_time_points', 'all')
    if choice == 'best':
        best = load_config(os.path.join(sweep_dir, 'best_config.json'))
        counts = [float(p['detections']) for p in best.get('per_time_point', [])]
        snap = [sims[max(range(len(counts)), key=counts.__getitem__)]] if counts else sims[:1]
    elif isinstance(choice, list):
        snap = [sims[i] for i in choice if 0 <= i < len(sims)]
    else:
        snap = sims

    per_snapshot = [s for s in wanted if s in PER_SNAPSHOT or (s not in WHOLE_ORBIT and s.endswith('.py'))]
    per_snapshot = [s for s in per_snapshot if os.path.exists(os.path.join(SCRIPTS, s))]
    for d in snap:
        print(f'\n===== {os.path.basename(d)} =====')
        for s in per_snapshot:
            args = PER_SNAPSHOT.get(s, lambda x: ['--dir', x])(d)
            if run([sys.executable, os.path.join(SCRIPTS, s), *args], env) != 0:
                failures.append(f'{os.path.basename(d)}: {s}')
                break  # later scripts usually depend on earlier ones

    for s in wanted:
        if s in WHOLE_ORBIT:
            if run([sys.executable, os.path.join(SCRIPTS, s), *WHOLE_ORBIT[s](sweep_dir, sims)], env) != 0:
                failures.append(s)
    return failures


def main():
    ap = argparse.ArgumentParser(description='Boom length/angle sweep + plots for the best formation.')
    ap.add_argument('--config', default='sweep_config.json', help='Sweep settings (default: sweep_config.json)')
    ap.add_argument('--plots-only', metavar='SWEEP_DIR', help='Skip the simulation, just plot an existing sweep')
    ap.add_argument('--no-build', action='store_true', help='Do not run make first')
    ap.add_argument('--threads', type=int, default=None, help='OpenMP threads (default: all cores)')
    args = ap.parse_args()

    cfg = load_config(os.path.join(ROOT, args.config) if not os.path.isabs(args.config) else args.config)

    if args.plots_only:
        sweep_dir = args.plots_only.rstrip('/')
    else:
        if not args.no_build and run(['make', 'bin/boom_sweep']) != 0:
            sys.exit('Build failed.')
        sweep_dir = run_sweep(args.config, args.threads)

    failures = make_plots(sweep_dir, cfg)

    print('\n')
    print(f'Sweep folder: {sweep_dir}')
    print(f'  best_config.json         best lengths/angles + detections per time point')
    print(f'  formation_geometry.png   picture of the best formation')
    print(f'  top_configs.csv          best configurations found, ranked')
    print(f'  single_boom_options.csv  how each boom option does on its own')
    print(f'  sweep_log.txt            full log, including every time the best was replaced')
    if failures:
        print('Some plotting steps failed:')
        for f in failures:
            print('  ' + f)
        sys.exit(1)


if __name__ == '__main__':
    main()
