"""
3D plot of debris locations in the satellite body frame, colored by HOW MANY
of the debris at each location were detected (not just whether any were).

Each unique (x, y, z) location holds several debris pieces (72 velocity
headings). Locations with 0 detections are drawn as blue-grey dots (color set with
--zero-color, or hidden with --hide-zero); locations with detections shade from light orange (few)
to dark red (many).

Usage:  python3 scripts/plot_debris_detection_density.py [--dir Sim_X] [--hide-zero] [--vmax 72]
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import glob
import os
import argparse

def plot_samples(target_dir=None, save=False, hide_zero=False, zero_color='#34495e', vmax=None):
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Results')
    
    if target_dir is None:
        list_of_dirs = glob.glob(os.path.join(results_dir, 'Sim_*'))
        if not list_of_dirs:
            print(f"No Sim directories found in {results_dir}")
            return
        target_dir = max(list_of_dirs, key=os.path.getmtime)
    elif not os.path.isabs(target_dir) and not os.path.isdir(target_dir):
        potential_dir = os.path.join(results_dir, target_dir)
        if os.path.isdir(potential_dir):
            target_dir = potential_dir
            
    list_of_files = glob.glob(os.path.join(target_dir, 'debris_oes_*.csv'))
    if not list_of_files:
        print(f"No debris orbital elements files found in {target_dir}")
        return
    
    filename = max(list_of_files, key=os.path.getctime)
    
    # Read the README to find the debris file used for this simulation
    readme_file = os.path.join(target_dir, "README.txt")
    debris_filename = None

    if os.path.exists(readme_file):
        try:
            with open(readme_file, 'r') as f:
                for line in f:
                    if "Debris file used for detection sim:" in line:
                        # Extract the file path after the colon
                        debris_path = line.split("Debris file used for detection sim:")[-1].strip()
                        debris_filename = debris_path
                        break
        except Exception as e:
            print(f"Warning: Could not read README.txt: {e}")
    
    if debris_filename is None:
        print(f"Warning: Could not find debris file reference in {readme_file}")
        return

    print(f"Plotting data from: {debris_filename} and {filename}")

    # Read the orbital elements data
    oe_df = pd.read_csv(filename)
    
    # Extract detected debris IDs from the 'detected' column
    detected_ids = set(oe_df[oe_df['detected'] == True]['debris_id'].tolist())
    
    # Now read the corresponding debris_samples file for actual positions
    # debris_samples_filename = filename.replace("debris_oes_", "debris_samples_")
    if not os.path.exists(debris_filename):
        print(f"Error: Could not find corresponding debris samples file: {debris_filename}")
        return
    
    df = pd.read_csv(debris_filename)

    # The first row is the satellite's state
    sat_x, sat_y, sat_z = df.iloc[0]['x'], df.iloc[0]['y'], df.iloc[0]['z']
    
    # The rest are debris
    deb_df = df.iloc[1:].copy()
    deb_df['debris_id'] = deb_df.index - 1
    
    # Group debris by unique position (the debris at one position differ only in velocity).
    # For each position, COUNT how many of its debris were detected.
    deb_df['is_detected'] = deb_df['debris_id'].isin(detected_ids)
    unique_df = (deb_df.groupby(['x', 'y', 'z'], as_index=False)
                       .agg(n_debris=('debris_id', 'size'),
                            n_detected=('is_detected', 'sum')))
    unique_df['is_detected'] = unique_df['n_detected'] > 0

    sizes = unique_df['n_debris'].value_counts()
    print(f"{len(unique_df)} unique locations; debris per location: "
          + ", ".join(f"{k} (x{v})" for k, v in sizes.sort_index().items()))
    print(f"Locations with >=1 detection: {int(unique_df['is_detected'].sum())}; "
          f"total detected debris: {int(unique_df['n_detected'].sum())} of {len(deb_df)}")

    # Draw low counts first so the darkest (most-detected) points end up on top
    detected_df = unique_df[unique_df['is_detected']].sort_values('n_detected')
    undetected_df = unique_df[~unique_df['is_detected']]
    
    # Calculate Satellite Body Frame (BF) rotation matrix
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import matplotlib.patches as mpatches
    
    sat_v = np.array([df.iloc[0]['vx'], df.iloc[0]['vy'], df.iloc[0]['vz']])
    sat_r = np.array([sat_x, sat_y, sat_z])
    
    v_norm = np.linalg.norm(sat_v)
    sat_x_BF = sat_v / v_norm if v_norm > 0 else np.array([1.0, 0.0, 0.0])
    
    r_norm = np.linalg.norm(sat_r)
    sat_z_BF = -sat_r / r_norm if r_norm > 0 else np.array([0.0, 0.0, 1.0])
    
    sat_y_BF = np.cross(sat_z_BF, sat_x_BF)
    y_norm = np.linalg.norm(sat_y_BF)
    if y_norm > 0:
        sat_y_BF /= y_norm
    
    M_BF_to_ECI = np.column_stack((sat_x_BF, sat_y_BF, sat_z_BF))
    
    # Transformation function from relative ECI to BF
    def to_bf(sub_df):
        if sub_df.empty:
            return np.array([]), np.array([]), np.array([])
        rel_pos = sub_df[['x', 'y', 'z']].values - sat_r
        pos_BF = rel_pos @ M_BF_to_ECI
        return pos_BF[:, 0], pos_BF[:, 1], pos_BF[:, 2]
    
    ux_bf, uy_bf, uz_bf = to_bf(undetected_df)
    dx_bf, dy_bf, dz_bf = to_bf(detected_df)
    
    # Create a 3D plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot debris in Body Frame
    if len(ux_bf) > 0 and not hide_zero:
        ax.scatter(ux_bf, uy_bf, uz_bf,
                   c=zero_color, s=1, alpha=0.25, depthshade=False,
                   label=f'0 detections ({len(undetected_df)} locations)')

    # Light orange (few detections) -> orange -> dark red (many detections)
    det_cmap = LinearSegmentedColormap.from_list(
        'det_density', ['#fdd49e', '#fc8d59', '#d7301f', '#7f0000'])
    max_per_loc = int(unique_df['n_debris'].max()) if len(unique_df) else 1
    # Color scale: by default stretch to the largest count actually seen, so hotspots
    # are dark red even if no location gets close to the theoretical maximum.
    max_seen = int(unique_df['n_detected'].max()) if len(unique_df) else 1
    color_max = vmax if vmax is not None else max(max_seen, 2)
    print(f"Most detections at a single location: {max_seen} of {max_per_loc}; "
          f"color scale 1-{color_max}")
    det_norm = Normalize(vmin=1, vmax=color_max)

    if len(dx_bf) > 0:
        counts = detected_df['n_detected'].to_numpy()
        sc = ax.scatter(dx_bf, dy_bf, dz_bf,
                        c=counts, cmap=det_cmap, norm=det_norm,
                        s=10 + 30 * np.minimum(counts, color_max) / color_max, alpha=1.0, depthshade=False,
                        label=f'>=1 detection ({len(detected_df)} locations)')
        cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label(f'Detected debris per location (of {max_per_loc} per location)')
               
    # Plot Satellite Origin
    ax.scatter([0], [0], [0], c='red', s=50, marker='D', label='Satellite (Origin)')
    
    # Plot formatting
    ax.set_title(f'Detections per Debris Location in Satellite Body Frame\n({len(unique_df)} unique positions, '
                 f'{int(unique_df["n_detected"].sum())} detected debris)')
    ax.set_xlabel('Body X (Velocity dir, km)')
    ax.set_ylabel('Body Y (Cross-track, km)')
    ax.set_zlabel('Body Z (Radial dir, Nadir, km)')
    
    # Ensure equal aspect ratio visually via limits based on BF coordinates
    all_bf = np.array(to_bf(unique_df)) if len(unique_df) > 0 else np.zeros((3, 1))
    all_x, all_y, all_z = all_bf
    
    max_range = max([
        all_x.max() - all_x.min(),
        all_y.max() - all_y.min(),
        all_z.max() - all_z.min()
    ]) / 2.0 if len(unique_df) > 0 else 1.0
    
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    ax.set_zlim(-max_range, max_range)
    
    # Plot wake planes (pyramid) expanding backwards from satellite in Body Frame
    L = max_range * 1.5  # Length of wake cone
    tan20 = np.tan(np.deg2rad(60))
    
    apex = np.array([0, 0, 0])
    c1 = np.array([-L,  L*tan20,  L*tan20])
    c2 = np.array([-L, -L*tan20,  L*tan20])
    c3 = np.array([-L, -L*tan20, -L*tan20])
    c4 = np.array([-L,  L*tan20, -L*tan20])
    
    verts = [
        [apex, c1, c2],
        [apex, c2, c3],
        [apex, c3, c4],
        [apex, c4, c1]
    ]
    
    cone = Poly3DCollection(verts, alpha=0.1, facecolor='cyan', edgecolor='blue', linewidths=0.5)
    wake_patch = mpatches.Patch(color='cyan', alpha=0.3, label='Wake Cone')
    
    ax.add_collection3d(cone)
    
    # Plot satellite booms and sensors in Body Frame
    sat_x_size, sat_y_size, sat_z_size = 3.0 * 0.0001, 2.0 * 0.0001, 2.0 * 0.0001


    corner_1_BF = np.array([sat_x_size/2, sat_y_size/2, sat_z_size/2])
    corner_2_BF = np.array([sat_x_size/2, -sat_y_size/2, sat_z_size/2])
    corner_3_BF = np.array([sat_x_size/2, -sat_y_size/2, -sat_z_size/2])
    corner_4_BF = np.array([sat_x_size/2, sat_y_size/2, -sat_z_size/2])
    
    # Read sensor positions from README
    readme_file = os.path.join(target_dir, "README.txt")
    sensor_positions_BF = []
    
    if os.path.exists(readme_file):
        try:
            with open(readme_file, 'r') as f:
                reading_sensors = False
                for line in f:
                    if "--- Sensor Positions (Body Frame) ---" in line:
                        reading_sensors = True
                        continue
                    if reading_sensors:
                        if line.startswith("Sensor"):
                            # Parse line like "Sensor 1: [x y z]"
                            try:
                                parts = line.split('[')[1].split(']')[0].strip().split()
                                sensor_pos = np.array([float(p) for p in parts])
                                sensor_positions_BF.append(sensor_pos)
                            except:
                                pass
                        elif line.startswith("---") or line.startswith("Simulation"):
                            # End of sensor section
                            break
        except Exception as e:
            print(f"Warning: Could not read sensor positions from README: {e}")
    
    if len(sensor_positions_BF) != 4:
        print(f"Warning: Expected 4 sensor positions, got {len(sensor_positions_BF)}. Using default positions.")
        # Fallback to defaults if not found
        alpha_x = 54.7356 * np.pi / 180
        alpha_z = 45.0 * np.pi / 180
        
        sv0 = np.array([np.cos(alpha_x), np.sin(alpha_z)*np.sin(alpha_x), np.cos(alpha_z)*np.sin(alpha_x)])
        sv1 = np.array([np.cos(alpha_x), -np.sin(alpha_z)*np.sin(alpha_x), np.cos(alpha_z)*np.sin(alpha_x)])
        sv2 = np.array([np.cos(alpha_x), -np.sin(alpha_z)*np.sin(alpha_x), -np.cos(alpha_z)*np.sin(alpha_x)])
        sv3 = np.array([np.cos(alpha_x), np.sin(alpha_z)*np.sin(alpha_x), -np.cos(alpha_z)*np.sin(alpha_x)])
        

        boom_length = 0.001
        sen_1_BF = corner_1_BF + boom_length * sv0
        sen_2_BF = corner_2_BF + boom_length * sv1
        sen_3_BF = corner_3_BF + boom_length * sv2
        sen_4_BF = corner_4_BF + boom_length * sv3
        
        sensor_positions_BF = [sen_1_BF, sen_2_BF, sen_3_BF, sen_4_BF]
    
    sen_1_BF, sen_2_BF, sen_3_BF, sen_4_BF = sensor_positions_BF
    
    ax.plot([corner_1_BF[0], sen_1_BF[0]], [corner_1_BF[1], sen_1_BF[1]], [corner_1_BF[2], sen_1_BF[2]], color='black', linewidth=1.5, zorder=5)
    ax.plot([corner_2_BF[0], sen_2_BF[0]], [corner_2_BF[1], sen_2_BF[1]], [corner_2_BF[2], sen_2_BF[2]], color='black', linewidth=1.5, zorder=5)
    ax.plot([corner_3_BF[0], sen_3_BF[0]], [corner_3_BF[1], sen_3_BF[1]], [corner_3_BF[2], sen_3_BF[2]], color='black', linewidth=1.5, zorder=5)
    ax.plot([corner_4_BF[0], sen_4_BF[0]], [corner_4_BF[1], sen_4_BF[1]], [corner_4_BF[2], sen_4_BF[2]], color='black', linewidth=1.5, zorder=5)
    
    ax.scatter([sen_1_BF[0], sen_2_BF[0], sen_3_BF[0], sen_4_BF[0]],
               [sen_1_BF[1], sen_2_BF[1], sen_3_BF[1], sen_4_BF[1]],
               [sen_1_BF[2], sen_2_BF[2], sen_3_BF[2], sen_4_BF[2]],
               color='magenta', s=10, zorder=6, label='Sensors')
    
    handles, labels = ax.get_legend_handles_labels()
    handles.append(wake_patch)
    labels.append("Wake Cone")
    ax.legend(handles=handles, labels=labels)
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(os.path.dirname(filename), 'debris_detection_density_plot.png')
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to: {save_path}")
        
    # plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='3D debris locations colored by number of detections.')
    parser.add_argument('--dir', type=str, help='Path to a Results/Sim_* directory.')
    parser.add_argument('--save', action='store_true', help='Save the plot in the sim directory.')
    parser.add_argument('--hide-zero', action='store_true', help='Hide locations with 0 detections.')
    parser.add_argument('--zero-color', type=str, default='#34495e',
                        help="Color for 0-detection locations, e.g. '#34495e' (blue-grey), 'navy', 'gray'.")
    parser.add_argument('--vmax', type=int, default=None,
                        help='Top of the color scale (default: largest count seen; use 72 for the absolute scale).')
    args = parser.parse_args()

    plot_samples(args.dir, save=True, hide_zero=args.hide_zero, zero_color=args.zero_color, vmax=args.vmax)