#include "detection_core.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>

Eigen::ArrayXXd read_numeric_csv(const std::string& filename) {
    std::ifstream ifs(filename.c_str());
    if (!ifs.is_open()) {
        std::cerr << "read_numeric_csv: failed to open '" << filename << "'\n";
        return Eigen::ArrayXXd();
    }
    std::string line;
    if (!std::getline(ifs, line)) return Eigen::ArrayXXd();  // header

    std::vector<std::vector<double>> rows;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::vector<double> values;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) {
            size_t start = cell.find_first_not_of(" \t\r\n");
            size_t end = cell.find_last_not_of(" \t\r\n");
            cell = (start == std::string::npos) ? "" : cell.substr(start, end - start + 1);
            if (cell.empty()) { values.push_back(0.0); continue; }
            try {
                values.push_back(std::stod(cell));
            } catch (...) {
                std::string filtered;
                for (char c : cell)
                    if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')
                        filtered.push_back(c);
                try { values.push_back(filtered.empty() ? 0.0 : std::stod(filtered)); }
                catch (...) { values.push_back(0.0); }
            }
        }
        if (!values.empty()) rows.push_back(values);
    }
    size_t cols = 0;
    for (auto& r : rows) cols = std::max(cols, r.size());
    Eigen::ArrayXXd out(rows.size(), cols);
    out.setZero();
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t j = 0; j < rows[i].size(); ++j) out(i, j) = rows[i][j];
    return out;
}

PropState make_prop_state(const Eigen::ArrayXXd& fs) {
    PropState ps;
    const int n = static_cast<int>(fs.rows());
    ps.t.resize(n);
    ps.pos.resize(n);
    ps.R.resize(n);
    for (int k = 0; k < n; ++k) {
        ps.t[k] = fs(k, 0);
        Eigen::Vector3d sat_pos = fs.row(k).segment<3>(8);
        Eigen::Vector3d sat_vel = fs.row(k).segment<3>(11);
        // Same attitude construction as the original detection loop
        Eigen::Vector3d sat_x_BF = (sat_vel.norm() != 0) ? sat_vel.normalized() : Eigen::Vector3d(1.0, 0.0, 0.0);
        Eigen::Vector3d sat_z_BF = (sat_pos.norm() != 0) ? (-sat_pos).normalized() : Eigen::Vector3d(0.0, 0.0, 1.0);
        Eigen::Vector3d sat_y_BF = sat_z_BF.cross(sat_x_BF);
        if (sat_y_BF.norm() != 0) sat_y_BF.normalize();
        Eigen::Matrix3d R_mat;
        R_mat.col(0) = sat_x_BF;
        R_mat.col(1) = sat_y_BF;
        R_mat.col(2) = sat_z_BF;
        ps.pos[k] = sat_pos;
        ps.R[k] = R_mat;
    }
    ps.min_dt = (n > 1) ? 1e300 : 0.0;
    for (int k = 0; k + 1 < n; ++k) {
        ps.max_dpos = std::max(ps.max_dpos, (ps.pos[k + 1] - ps.pos[k]).norm());
        ps.max_dR = std::max(ps.max_dR, (ps.R[k + 1] - ps.R[k]).norm());
        ps.min_dt = std::min(ps.min_dt, ps.t[k + 1] - ps.t[k]);
    }
    return ps;
}

int sensor_hit_steps_full_scan(Soliton& soliton, const PropState& ps, const Eigen::Vector3d& sensor_BF,
                               std::vector<int>* hits) {
    int count = 0;
    for (int k = 0; k < ps.size(); ++k) {
        Eigen::Vector3d sensor_pos_ECI = ps.R[k] * sensor_BF + ps.pos[k];
        if (soliton.within_soliton_shell(sensor_pos_ECI, ps.t[k])) {
            ++count;
            if (hits) hits->push_back(k);
        }
    }
    return count;
}

int sensor_hit_steps(Soliton& soliton, const PropState& ps, const Eigen::Vector3d& sensor_BF,
                     std::vector<int>* hits, bool* fell_back) {
    const int n = ps.size();
    if (fell_back) *fell_back = false;
    if (n == 0) return 0;

    // Is the shell guaranteed to sweep past the sensor exactly once?
    const double v_sol = soliton.get_velocity().norm();
    const double max_sensor_step = ps.max_dpos + ps.max_dR * sensor_BF.norm();
    const bool monotone = (n < 2) || (v_sol * ps.min_dt > max_sensor_step * (1.0 + 1e-9) + 1e-15);
    if (!monotone) {
        if (fell_back) *fell_back = true;
        return sensor_hit_steps_full_scan(soliton, ps, sensor_BF, hits);
    }

    auto dist = [&](int k) {
        Eigen::Vector3d p = ps.R[k] * sensor_BF + ps.pos[k];
        return soliton.shell_distance(p, ps.t[k]);
    };
    const double half = soliton.get_shell_thickness() / 2.0;
    const double eps = 1e-12;  // absorbs rounding differences vs. the exact shell test

    // first step where the sensor is no longer outside the shell (dist <= +half)
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (dist(mid) <= half + eps) hi = mid; else lo = mid + 1;
    }
    int count = 0;
    for (int k = std::max(0, lo - 1); k < n; ++k) {
        Eigen::Vector3d p = ps.R[k] * sensor_BF + ps.pos[k];
        if (soliton.within_soliton_shell(p, ps.t[k])) {
            ++count;
            if (hits) hits->push_back(k);
        } else if (k >= lo && soliton.shell_distance(p, ps.t[k]) < -half - eps) {
            break;  // shell has passed the sensor for good
        }
    }
    return count;
}

bool detection_window(const PropState& ps, const Eigen::Vector3d& debris_pos, const Eigen::Vector3d& sol_vel,
                      int cadence, int& start_idx, int& end_idx) {
    const int num_steps = ps.size();
    double min_dist = 1e9;
    int t_idx_closest = 0;
    for (int t_idx = 0; t_idx < num_steps; t_idx += cadence) {
        double dist = (ps.pos[t_idx] - (debris_pos + sol_vel * ps.t[t_idx])).norm();
        if (dist < min_dist) {
            min_dist = dist;
            t_idx_closest = t_idx;
        }
    }
    start_idx = std::max(0, t_idx_closest - cadence);
    end_idx = std::min(num_steps, t_idx_closest + cadence);
    // The fine pass only matters for the 12 km cut-off, so skip it when already inside
    if (min_dist > 12.0) {
        for (int t_idx = start_idx; t_idx < end_idx; ++t_idx) {
            double dist = (ps.pos[t_idx] - (debris_pos + sol_vel * ps.t[t_idx])).norm();
            if (dist < min_dist) min_dist = dist;
        }
        if (min_dist > 12.0) return false;
    }
    return true;
}
