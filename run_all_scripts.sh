#!/bin/bash

# Run all Python scripts in the scripts folder, once for every Sim_* folder.
# Works by leaving only one Sim_* folder in Results/ at a time, so each

cd "$(dirname "$0")"

SCRIPTS_DIR="scripts"
RESULTS_DIR="Results"
HOLD="$RESULTS_DIR/_hold"

# List of scripts to run
SCRIPTS=(
    "$SCRIPTS_DIR/analyze_detections.py"
    "$SCRIPTS_DIR/generate_debris_oes.py"
    "$SCRIPTS_DIR/plot_debris.py"
    "$SCRIPTS_DIR/plot_oe_analysis.py"
    "$SCRIPTS_DIR/plot_velocity_analysis.py"
    "$SCRIPTS_DIR/plot_debris_detection_density.py"
    "$SCRIPTS_DIR/plot_detection_density_maps.py"
)

# Always put the Sim folders back, even on error or Ctrl+C
restore() {
    mv "$HOLD"/Sim_* "$RESULTS_DIR"/ 2>/dev/null
    rmdir "$HOLD" 2>/dev/null
}
trap restore EXIT

mkdir -p "$HOLD"
mv "$RESULTS_DIR"/Sim_* "$HOLD"/ 2>/dev/null

FAILED=()

for sim in "$HOLD"/Sim_*; do
    [ -d "$sim" ] || { echo "No Sim_* folders found in $RESULTS_DIR"; exit 1; }
    name=$(basename "$sim")
    echo "=============================="
    echo "Simulation: $name"
    echo "=============================="
    mv "$sim" "$RESULTS_DIR"/

    # Run each script sequentially on this simulation
    for script in "${SCRIPTS[@]}"; do
        if [ -f "$script" ]; then
            echo "Running $script..."
            python3 "$script"
            status=$?
            if [ $status -ne 0 ]; then
                echo "Error: $script failed on $name with exit code $status"
                FAILED+=("$name: $(basename "$script")")
                break   # skip remaining scripts for this sim, go to next sim
            fi
            echo "$script completed successfully."
            echo "---"
        fi
    done

    mv "$RESULTS_DIR/$name" "$HOLD"/
done

echo
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "All Python scripts in $SCRIPTS_DIR have finished on every simulation."
else
    echo "Finished with ${#FAILED[@]} failure(s):"
    printf '  %s\n' "${FAILED[@]}"
    exit 1
fi