// Compares the fast shell search against the original step-by-step scan.
// Usage: ./bin/test_fast_scan [num_locations] [final_time_s]
#define _USE_MATH_DEFINES
#include "detection_core.h"
#include "orbit.h"
#include "satellite.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sys/stat.h>

int main(int argc, char** argv) {
    int num_locations = (argc > 1) ? std::atoi(argv[1]) : 300;
    double final_time = (argc > 2) ? std::atof(argv[2]) : 0.08;
    mkdir("Results", 0755);

    Eigen::VectorXd oe(6);
    oe << 750 + 6371, 0.063, 45, 0, 0, 30;
    Orbit o;
    o.set_OE(oe);
    o.set_mu(0);

    Satellite sat;
    sat.set_orbit(o);
    Eigen::Vector3d sol;
    sol << 45.0 * M_PI / 180.0, 0.5, 1.2;
    sat.set_soliton_params(sol);
    sat.set_debris_seed(12345, 0);
    Eigen::MatrixXd debris = sat.generate_debris_samples(num_locations, 0.5, 72);

    o.propagate_2BP(1e-5, final_time, 2, "test_fast_scan_prop");
    PropState ps = make_prop_state(read_numeric_csv("Results/test_fast_scan_prop_file.csv"));
    std::cout << "steps=" << ps.size() << " debris=" << debris.rows() << "\n";

    // a spread of boom lengths and directions, including very long booms
    std::vector<Eigen::Vector3d> sensors;
    for (double L : {0.0, 0.05, 0.1, 0.3, 0.6})
        for (int b = 0; b < 4; ++b)
            for (double pol : {0.0, 45.0, 90.0, 135.0, 180.0})
                for (double az : {0.0, 45.0, 90.0})
                    sensors.push_back(sat.sensor_position_BF(b, L, pol * M_PI / 180.0, az * M_PI / 180.0));

    long long checked = 0, mismatches = 0, total_hits = 0, fallbacks = 0;
    #pragma omp parallel for reduction(+:checked, mismatches, total_hits, fallbacks) schedule(dynamic, 64)
    for (int i = 0; i < debris.rows(); ++i) {
        Soliton s(sol[0], sol[1], sol[2], debris.row(i).segment<3>(0), debris.row(i).segment<3>(3));
        std::vector<int> a, b;
        for (const auto& sBF : sensors) {
            a.clear(); b.clear();
            bool fb = false;
            sensor_hit_steps(s, ps, sBF, &a, &fb);
            sensor_hit_steps_full_scan(s, ps, sBF, &b);
            ++checked;
            total_hits += b.size();
            fallbacks += fb;
            if (a != b) ++mismatches;
        }
    }
    std::cout << "pairs checked=" << checked << " hit steps=" << total_hits
              << " fallbacks=" << fallbacks << " mismatches=" << mismatches << "\n";
    std::cout << (mismatches == 0 ? "PASS" : "FAIL") << "\n";
    return mismatches == 0 ? 0 : 1;
}
