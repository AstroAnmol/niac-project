#ifndef DETECTION_CORE_H
#define DETECTION_CORE_H

// Shared detection machinery used by Satellite::detection_sim and the boom sweep.
//
// A sensor detects a soliton at time step k when the sensor's ECI position is inside
// the soliton cone AND inside the thin spherical shell |sensor - debris_pos| ~ v_sol * t.
//
// Fast scan: g_k = |sensor_k - debris_pos| - v_sol * t_k decreases strictly with k
// whenever the soliton front moves faster than the sensor (v_sol * dt > sensor step).
// Then the shell is crossed exactly once, so the steps inside the shell form one
// contiguous block that a binary search finds directly instead of scanning all steps.
// Each candidate step is then checked with the original Soliton::within_soliton_shell,
// so the result is the same set of steps the old full scan found. When the condition
// does not hold for a debris piece, the code falls back to scanning every step.

#include <eigen-5.0.0/Eigen/Dense>
#include <string>
#include <vector>
#include "soliton.h"

struct PropState {
    std::vector<double> t;                 // time of each step (s)
    std::vector<Eigen::Vector3d> pos;      // satellite ECI position per step (km)
    std::vector<Eigen::Matrix3d> R;        // body->ECI rotation per step (same as old detection loop)
    double max_dpos = 0.0;                 // max |pos_{k+1} - pos_k|
    double max_dR = 0.0;                   // max Frobenius norm of R_{k+1} - R_k
    double min_dt = 0.0;                   // smallest time step
    int size() const { return static_cast<int>(t.size()); }
};

// Read a CSV written by Orbit::propagate_2BP (same parsing as Satellite::read_propagation_csv).
Eigen::ArrayXXd read_numeric_csv(const std::string& filename);

// Build per-step satellite position and attitude from a propagate_2BP table.
PropState make_prop_state(const Eigen::ArrayXXd& future_state);

// Steps (indices into ps) at which a sensor at sensor_BF (body frame, km) is inside the
// soliton shell. Appends to `hits` when non-null. Returns the number of hit steps.
// `fell_back` (optional) is set true when the full scan had to be used.
int sensor_hit_steps(Soliton& soliton, const PropState& ps, const Eigen::Vector3d& sensor_BF,
                     std::vector<int>* hits = nullptr, bool* fell_back = nullptr);

// The original detection loop only looks at steps within +/- one `cadence` of the coarse
// closest approach between the satellite and the soliton centre, and skips debris whose
// closest approach is beyond 12 km. Returns false when the debris is skipped; otherwise
// sets the step window [start_idx, end_idx).
bool detection_window(const PropState& ps, const Eigen::Vector3d& debris_pos, const Eigen::Vector3d& sol_vel,
                      int cadence, int& start_idx, int& end_idx);

// Reference implementation: checks every step (the original algorithm). Used by tests.
int sensor_hit_steps_full_scan(Soliton& soliton, const PropState& ps, const Eigen::Vector3d& sensor_BF,
                               std::vector<int>* hits = nullptr);

#endif // DETECTION_CORE_H
