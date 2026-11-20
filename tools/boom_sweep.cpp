// Boom formation sweep
// ====================
// Finds the boom lengths and boom angles (each of the 4 booms independently) that give the
// highest AVERAGE number of detected debris over one orbit.
//
//   outer loop : boom lengths  (L1, L2, L3, L4), each over its own range
//   inner loop : boom angles   (polar_i, azimuth_i for each boom), each over its own range
//   score      : detections at each orbit time point, averaged over the orbit
//   best case  : replaced every time a configuration beats the current best
//
// How it stays fast (the answer is the same as running every configuration separately):
//  * Every configuration sees the SAME debris at each time point (seeded sampling), so
//    differences between configurations come from the booms, not from sampling noise.
//  * A boom's hits don't depend on the other booms, so each boom option (length, polar,
//    azimuth) is simulated once per time point and stored as a bitmask "which debris did
//    this boom detect". A full configuration's detection count is the size of the union
//    of its four masks.
//  * Configurations whose upper bound can't beat the current best are skipped. The bound
//    is exact-safe (|A u B u C u D| <= |A u B| + |C u D|), so the best is never missed.
//
// After the search, the best configuration is re-simulated with the normal Satellite code
// path, writing the usual Debris_*/Sim_* folders (same debris), so the regular plotting
// scripts work on it. The two detection counts are compared as a consistency check.
//
// Usage: ./bin/boom_sweep [sweep_config.json]

#define _USE_MATH_DEFINES
#include "constants.h"
#include "detection_core.h"
#include "orbit.h"
#include "satellite.h"

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace pt = boost::property_tree;
using u64 = std::uint64_t;

// ------------------------------------------------------------------------------------------
// config helpers
// ------------------------------------------------------------------------------------------

// A range can be a number, a list [a, b, c] or {"start": a, "stop": b, "step": s} (stop included)
static std::vector<double> parse_range(const pt::ptree& node, const std::string& what) {
    std::vector<double> out;
    if (node.empty()) {  // plain value
        out.push_back(node.get_value<double>());
        return out;
    }
    if (node.count("start")) {
        double start = node.get<double>("start");
        double stop = node.get<double>("stop", start);
        double step = node.get<double>("step", 0.0);
        if (step <= 0.0 || stop < start) {
            out.push_back(start);
            if (stop > start) out.push_back(stop);
            return out;
        }
        int n = static_cast<int>(std::floor((stop - start) / step + 1e-9));
        for (int k = 0; k <= n; ++k) out.push_back(start + k * step);
        return out;
    }
    for (const auto& kv : node) out.push_back(kv.second.get_value<double>());
    if (out.empty()) throw std::runtime_error("empty range for " + what);
    return out;
}

static std::string fmt(double v, int prec = 6) {
    std::ostringstream o;
    o << std::setprecision(prec) << v;
    return o.str();
}

static std::string join(const std::vector<double>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + fmt(v[i]);
    return s;
}

static std::string timestamp_now() {
    auto t = std::time(nullptr);
    auto tm = *std::localtime(&t);
    std::ostringstream o;
    o << std::put_time(&tm, "%Y%m%d_%H%M%S");
    return o.str();
}

static double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// ------------------------------------------------------------------------------------------
// per-boom option grid
// ------------------------------------------------------------------------------------------

struct BoomGrid {
    std::vector<double> lengths;                       // km
    std::vector<std::pair<double, double>> angles;     // (polar_deg, azimuth_deg)
    std::vector<int> uid;                              // raw (li*nA + ai) -> unique option id
    std::vector<int> rep_raw;                          // unique option id -> first raw index
    std::vector<Eigen::Vector3d> sensor_BF;            // unique option id -> sensor position
    int nL() const { return (int)lengths.size(); }
    int nA() const { return (int)angles.size(); }
    int K() const { return (int)sensor_BF.size(); }
    double L_of(int u) const { return lengths[rep_raw[u] / nA()]; }
    double pol_of(int u) const { return angles[rep_raw[u] % nA()].first; }
    double az_of(int u) const { return angles[rep_raw[u] % nA()].second; }
};

// ------------------------------------------------------------------------------------------
// bit-mask storage: masks[b][u] = which (time point, debris) pairs boom b option u detects.
// Only debris that at least one option detects are stored ("compacted").
// ------------------------------------------------------------------------------------------

struct MaskStore {
    std::vector<std::vector<std::vector<u64>>> masks;  // [boom][option][word]
    u64 nbits = 0;
    std::vector<u64> tp_bit_offset;                    // start bit of each time point

    void append_bit(std::vector<u64>& m, u64 bit, bool v) {
        if ((bit >> 6) >= m.size()) m.push_back(0);
        if (v) m[bit >> 6] |= (u64(1) << (bit & 63));
    }
    size_t words() const { return (nbits + 63) / 64; }
};

// Detection rule: a debris piece counts when at least `k` of the four booms' sensors see it.
// Given one 64-bit word per boom (bit = "this sensor saw that debris"), return the word of
// debris seen by at least k sensors.
static inline u64 at_least_k(int k, u64 a, u64 b, u64 c, u64 d) {
    switch (k) {
        case 1:  return a | b | c | d;                                  // any sensor
        case 2:  return (a & b) | (c & d) | ((a | b) & (c | d));        // any two sensors
        case 3:  return (a & b & (c | d)) | (c & d & (a | b));          // any three sensors
        default: return a & b & c & d;                                  // all four
    }
}

static inline u64 popcount_at_least_k(int k, const std::vector<u64>& a, const std::vector<u64>& b,
                                      const std::vector<u64>& c, const std::vector<u64>& d, size_t W) {
    u64 n = 0;
    for (size_t w = 0; w < W; ++w) n += __builtin_popcountll(at_least_k(k, a[w], b[w], c[w], d[w]));
    return n;
}

static inline u64 popcount_intersect2(const std::vector<u64>& a, const std::vector<u64>& b, size_t W) {
    u64 n = 0;
    for (size_t w = 0; w < W; ++w) n += __builtin_popcountll(a[w] & b[w]);
    return n;
}

static inline u64 popcount_union2(const std::vector<u64>& a, const std::vector<u64>& b, size_t W) {
    u64 n = 0;
    for (size_t w = 0; w < W; ++w) n += __builtin_popcountll(a[w] | b[w]);
    return n;
}

static u64 popcount_at_least_k_range(int k, const std::vector<u64>* m[4], u64 bit0, u64 bit1) {
    u64 n = 0;
    for (u64 bit = bit0; bit < bit1;) {
        size_t w = bit >> 6;
        u64 word = at_least_k(k, m[0]->at(w), m[1]->at(w), m[2]->at(w), m[3]->at(w));
        u64 lo = bit & 63;
        u64 hi = std::min<u64>(64, lo + (bit1 - bit));
        u64 mask = (hi == 64 ? ~u64(0) : ((u64(1) << hi) - 1)) & ~((u64(1) << lo) - 1);
        n += __builtin_popcountll(word & mask);
        bit += hi - lo;
    }
    return n;
}

// ------------------------------------------------------------------------------------------

int main(int argc, char** argv) {
    const std::string config_path = (argc > 1) ? argv[1] : "sweep_config.json";
    pt::ptree cfg;
    try {
        pt::read_json(config_path, cfg);
    } catch (const std::exception& e) {
        std::cerr << "Could not read config '" << config_path << "': " << e.what() << "\n";
        return 1;
    }
    auto t_start = std::chrono::steady_clock::now();

    // ---- simulation settings (defaults = values in main.cpp) --------------------------------
    const double a = cfg.get<double>("simulation.orbit.a_km", 750 + 6371);
    const double e = cfg.get<double>("simulation.orbit.e", 0.063);
    const double inc = cfg.get<double>("simulation.orbit.i_deg", 45);
    const double omega = cfg.get<double>("simulation.orbit.omega_deg", 0);
    const double Omega = cfg.get<double>("simulation.orbit.Omega_deg", 0);
    const double num_orbits = cfg.get<double>("simulation.num_orbits", 1.0);
    const double sampling_interval = cfg.get<double>("simulation.sampling_interval_s", 150.0);
    const int num_samples = cfg.get<int>("simulation.num_samples", 10000);
    const int num_headings = cfg.get<int>("simulation.num_headings", 72);
    const double search_radius = cfg.get<double>("simulation.search_radius_km", 0.5);
    const double final_time = cfg.get<double>("simulation.final_time_s", 0.08);
    const u64 seed = cfg.get<u64>("simulation.seed", 20261119);

    Eigen::Vector3d soliton_params;
    soliton_params << cfg.get<double>("soliton.cone_angle_deg", 45.0) * M_PI / 180.0,
                      cfg.get<double>("soliton.cone_height_km", 0.5),
                      cfg.get<double>("soliton.velocity_multiplier", 1.2);

    const bool same_all = cfg.get<bool>("same_config_all_booms", false);
    const bool write_best_case = cfg.get<bool>("write_best_case", true);
    const double max_memory_gb = cfg.get<double>("max_memory_gb", 6.0);
    const std::string output_root = cfg.get<std::string>("output_root", "Results");
    const int top_n = cfg.get<int>("top_configs_to_save", 100);
    // A debris piece counts as detected only if at least this many DIFFERENT sensors see it
    const int min_sensors = std::max(1, std::min(4, cfg.get<int>("min_sensors_per_detection", 2)));

    // ---- boom option grids -----------------------------------------------------------------
    Satellite geom;  // only used for corner positions / boom directions
    BoomGrid grid[4];
    const pt::ptree empty;
    const pt::ptree& all_node = cfg.get_child("booms.all", empty);
    for (int b = 0; b < 4; ++b) {
        const pt::ptree& own = same_all ? empty : cfg.get_child("booms.boom" + std::to_string(b + 1), empty);
        auto pick = [&](const std::string& key) -> const pt::ptree& {
            if (own.count(key)) return own.get_child(key);
            if (all_node.count(key)) return all_node.get_child(key);
            throw std::runtime_error("booms: no '" + key + "' range for boom" + std::to_string(b + 1) +
                                     " (set it under booms.all or booms.boom" + std::to_string(b + 1) + ")");
        };
        try {
            grid[b].lengths = parse_range(pick("length_km"), "length_km");
            std::vector<double> pols = parse_range(pick("polar_deg"), "polar_deg");
            std::vector<double> azs = parse_range(pick("azimuth_deg"), "azimuth_deg");
            for (double p : pols)
                for (double z : azs) grid[b].angles.push_back({p, z});
        } catch (const std::exception& ex) {
            std::cerr << "Config error: " << ex.what() << "\n";
            return 1;
        }
        // unique sensor positions (e.g. polar=0 gives the same boom for every azimuth)
        BoomGrid& g = grid[b];
        g.uid.assign(g.nL() * g.nA(), -1);
        for (int li = 0; li < g.nL(); ++li)
            for (int ai = 0; ai < g.nA(); ++ai) {
                int raw = li * g.nA() + ai;
                Eigen::Vector3d s = geom.sensor_position_BF(b, g.lengths[li], g.angles[ai].first * M_PI / 180.0,
                                                            g.angles[ai].second * M_PI / 180.0);
                int found = -1;
                for (int u = 0; u < g.K(); ++u)
                    if ((g.sensor_BF[u] - s).norm() < 1e-12) { found = u; break; }
                if (found < 0) {
                    found = g.K();
                    g.sensor_BF.push_back(s);
                    g.rep_raw.push_back(raw);
                }
                g.uid[raw] = found;
            }
    }

    double n_configs = 1.0;
    if (same_all) n_configs = double(grid[0].nL()) * grid[0].nA();
    else for (int b = 0; b < 4; ++b) n_configs *= double(grid[b].nL()) * grid[b].nA();

    // ---- output folder ---------------------------------------------------------------------
    const std::string sweep_dir = output_root + "/Sweep_" + timestamp_now();
    if (system(("mkdir -p \"" + sweep_dir + "\"").c_str()) != 0) {
        std::cerr << "Could not create " << sweep_dir << "\n";
        return 1;
    }
    std::ofstream log(sweep_dir + "/sweep_log.txt");
    auto say = [&](const std::string& s) { std::cout << s << std::flush; log << s << std::flush; };
    pt::write_json(sweep_dir + "/sweep_config_used.json", cfg);

    {
        std::ostringstream o;
        o << "=== Boom formation sweep ===\n"
          << "Config: " << config_path << "\nOutput: " << sweep_dir << "\n";
#ifdef _OPENMP
        o << "Threads: " << omp_get_max_threads() << "\n";
#endif
        o << "Debris per time point: " << num_samples << " locations x " << num_headings << " headings = "
          << (long long)num_samples * num_headings << " (seed " << seed << ")\n"
          << "Detection rule: a debris piece counts when at least " << min_sensors
          << " different sensor(s) see its soliton\n"
          << (same_all ? "Mode: all four booms share the same length and angles (mirrored by corner)\n"
                       : "Mode: every boom varied independently\n");
        for (int b = 0; b < 4; ++b) {
            o << "Boom " << (b + 1) << ": lengths [" << join(grid[b].lengths) << "] km, "
              << grid[b].nA() << " angle pairs, " << grid[b].K() << " distinct boom positions\n";
            if (same_all) break;
        }
        o << "Configurations (length combos x angle combos): " << std::setprecision(4) << n_configs << "\n";
        say(o.str());
    }

    // ---- orbit time points (same as main.cpp) ----------------------------------------------
    if (system(("mkdir -p \"Results\"")) != 0) {}
    Orbit o_ref;
    Eigen::VectorXd OE_initial(6);
    OE_initial << a, e, inc, omega, Omega, 0;
    o_ref.set_OE(OE_initial);
    o_ref.set_mu(0);
    const double TimePeriod = o_ref.get_TimePeriod();
    const double total_time = num_orbits * TimePeriod;
    const int n_tp = static_cast<int>(total_time / sampling_interval) + 1;
    Eigen::VectorXd times(n_tp);
    for (int j = 0; j < n_tp; ++j) times(j) = j * sampling_interval;
    {   // the odeint propagator needs at least two output times
        Eigen::VectorXd tprop = times;
        if (n_tp < 2) { tprop.resize(2); tprop << 0.0, std::max(sampling_interval, 1.0); }
        o_ref.propagate_2BP_odeint(tprop, 2, "sweep_sat_propagation_j2");
    }
    Eigen::ArrayXXd orbit_table = read_numeric_csv("Results/sweep_sat_propagation_j2_file.csv");
    {   // copy for the full-orbit plotting scripts, which look for it next to the Sim_* folders
        std::ifstream src("Results/sweep_sat_propagation_j2_file.csv", std::ios::binary);
        std::ofstream dst(sweep_dir + "/sat_propagation_j2_file.csv", std::ios::binary);
        dst << src.rdbuf();
    }
    if (orbit_table.rows() < n_tp) {
        std::cerr << "Orbit propagation returned " << orbit_table.rows() << " rows, expected " << n_tp << "\n";
        return 1;
    }
    say("Orbit period " + fmt(TimePeriod) + " s, " + std::to_string(n_tp) + " time points every " +
        fmt(sampling_interval) + " s\n\n");

    // ---- stage 1: per-boom-option detection masks -----------------------------------------
    MaskStore store;
    // (in same-config mode every boom has the same option list, mirrored to its own corner)
    store.masks.resize(4);
    for (int b = 0; b < 4; ++b) store.masks[b].assign(grid[b].K(), {});

    const int cadence = std::max(1, (int)Constants::DETECTION_FREQ);
    long long total_debris = 0;
    std::vector<long long> debris_per_tp(n_tp, 0);
    say("Stage 1: simulating every boom option on shared debris at each time point\n");

    for (int j = 0; j < n_tp; ++j) {
        auto t_tp = std::chrono::steady_clock::now();
        Eigen::Vector3d r_prop = orbit_table.row(j).segment<3>(8);
        Eigen::Vector3d v_prop = orbit_table.row(j).segment<3>(11);
        Orbit o;
        o.set_cartesian(r_prop, v_prop);
        o.set_mu(0);

        Satellite sat;
        sat.set_orbit(o);
        sat.set_soliton_params(soliton_params);
        sat.set_debris_seed(seed, (u64)j);
        Eigen::MatrixXd debris = sat.generate_debris_samples(num_samples, search_radius, num_headings);
        const int N = (int)debris.rows();
        debris_per_tp[j] = N;
        total_debris += N;

        // Same propagation as Satellite::detection_sim
        o.propagate_2BP(1.0 / Constants::DETECTION_FREQ, final_time, 2, "sweep_satellite_propagation");
        const PropState ps = make_prop_state(read_numeric_csv("Results/sweep_satellite_propagation_file.csv"));

        const size_t W = (N + 63) / 64;
        std::vector<std::vector<std::vector<u64>>> tmp(4);
        for (int b = 0; b < 4; ++b) tmp[b].assign(store.masks[b].size(), std::vector<u64>(W, 0));

        long long fallbacks = 0;
        #pragma omp parallel reduction(+:fallbacks)
        {
            std::vector<int> hits;
            #pragma omp for schedule(dynamic, 4)
            for (long long w = 0; w < (long long)W; ++w) {
                for (int i = (int)(w * 64); i < std::min(N, (int)(w * 64 + 64)); ++i) {
                    Eigen::Vector3d dp = debris.row(i).segment<3>(0);
                    Eigen::Vector3d dv = debris.row(i).segment<3>(3);
                    Soliton sol(soliton_params[0], soliton_params[1], soliton_params[2], dp, dv);
                    int s0 = 0, s1 = 0;
                    if (!detection_window(ps, dp, sol.get_velocity(), cadence, s0, s1)) continue;
                    const u64 bit = u64(1) << (i & 63);
                    for (int b = 0; b < 4; ++b) {
                        const BoomGrid& g = grid[b];
                        for (int u = 0; u < (int)tmp[b].size(); ++u) {
                            const Eigen::Vector3d& sBF = g.sensor_BF[u];
                            hits.clear();
                            bool fb = false;
                            sensor_hit_steps(sol, ps, sBF, &hits, &fb);
                            fallbacks += fb;
                            for (int k : hits)
                                if (k >= s0 && k < s1) { tmp[b][u][w] |= bit; break; }
                        }
                    }
                }
            }
        }

        // keep only debris that some option detects
        std::vector<int> kept;
        for (size_t w = 0; w < W; ++w) {
            u64 any = 0;
            for (int b = 0; b < 4; ++b)
                for (auto& m : tmp[b]) any |= m[w];
            while (any) {
                int bitpos = __builtin_ctzll(any);
                kept.push_back((int)(w * 64 + bitpos));
                any &= any - 1;
            }
        }
        store.tp_bit_offset.push_back(store.nbits);
        for (int b = 0; b < 4; ++b)
            for (size_t u = 0; u < tmp[b].size(); ++u) {
                auto& m = store.masks[b][u];
                u64 bit = store.nbits;
                m.resize((store.nbits + kept.size() + 63) / 64, 0);
                for (int i : kept) {
                    if ((tmp[b][u][i >> 6] >> (i & 63)) & 1) m[bit >> 6] |= (u64(1) << (bit & 63));
                    ++bit;
                }
            }
        store.nbits += kept.size();

        double mem_gb = 0;
        for (int b = 0; b < 4; ++b) mem_gb += store.masks[b].size() * store.words() * 8.0;
        mem_gb /= 1e9;
        double elapsed = seconds_since(t_start);
        double eta = elapsed / (j + 1) * (n_tp - j - 1);
        std::ostringstream line;
        line << "  time point " << std::setw(3) << j + 1 << "/" << n_tp << "  t=" << std::setw(7) << fmt(times(j))
          << " s  debris=" << N << "  detectable by some option=" << kept.size() << "  ("
          << std::fixed << std::setprecision(1) << seconds_since(t_tp) << " s, ETA " << eta / 60.0
          << " min, masks " << std::setprecision(2) << mem_gb << " GB)";
        if (fallbacks) line << "  [" << fallbacks << " full-scan fallbacks]";
        line << "\n";
        say(line.str());
        if (mem_gb > max_memory_gb) {
            say("Stopping: detection masks exceed max_memory_gb = " + fmt(max_memory_gb) +
                ". Use fewer options, fewer debris (num_samples) or raise max_memory_gb.\n");
            return 1;
        }
    }
    store.tp_bit_offset.push_back(store.nbits);
    const size_t Wc = store.words();
    for (int b = 0; b < 4; ++b)
        for (auto& m : store.masks[b]) m.resize(Wc, 0);

    // ---- stage 2: search ----------------------------------------------------------------
    say("\nStage 2: searching configurations (outer loop: lengths, inner loop: angles)\n");
    auto t_search = std::chrono::steady_clock::now();
    const std::vector<u64> zero(Wc, 0);
    auto mask = [&](int b, int u) -> const std::vector<u64>& { return store.masks[b][u]; };
    auto eval = [&](const int u[4]) -> u64 {
        return popcount_at_least_k(min_sensors, mask(0, u[0]), mask(1, u[1]), mask(2, u[2]), mask(3, u[3]), Wc);
    };
    auto avg = [&](u64 total) { return double(total) / n_tp; };

    int Kb[4];
    for (int b = 0; b < 4; ++b) Kb[b] = (int)store.masks[b].size();

    // single-boom hit counts (debris this boom's sensor sees on its own)
    std::vector<std::vector<u64>> single(4);
    for (int b = 0; b < 4; ++b) {
        single[b].resize(Kb[b]);
        #pragma omp parallel for schedule(dynamic)
        for (int u = 0; u < Kb[b]; ++u) single[b][u] = popcount_union2(mask(b, u), zero, Wc);
    }

    // Pair counts for the upper bound: union |X u Y| and overlap |X n Y| for every pair of booms
    const int pairs[6][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}, {0, 3}, {1, 2}};
    int pair_id[4][4];
    for (int p = 0; p < 6; ++p) { pair_id[pairs[p][0]][pairs[p][1]] = p; pair_id[pairs[p][1]][pairs[p][0]] = p; }
    std::vector<std::vector<u64>> pair_union(6), pair_overlap(6);
    if (!same_all) {
        for (int p = 0; p < 6; ++p) {
            int b0 = pairs[p][0], b1 = pairs[p][1];
            pair_union[p].assign((size_t)Kb[b0] * Kb[b1], 0);
            pair_overlap[p].assign((size_t)Kb[b0] * Kb[b1], 0);
            #pragma omp parallel for collapse(2) schedule(dynamic)
            for (int u0 = 0; u0 < Kb[b0]; ++u0)
                for (int u1 = 0; u1 < Kb[b1]; ++u1) {
                    pair_union[p][(size_t)u0 * Kb[b1] + u1] = popcount_union2(mask(b0, u0), mask(b1, u1), Wc);
                    pair_overlap[p][(size_t)u0 * Kb[b1] + u1] = popcount_intersect2(mask(b0, u0), mask(b1, u1), Wc);
                }
        }
    }
    auto U = [&](const int u[4], int x, int y) -> u64 {   // |boom x u boom y|
        int p = pair_id[x][y], b0 = pairs[p][0], b1 = pairs[p][1];
        return pair_union[p][(size_t)u[b0] * Kb[b1] + u[b1]];
    };
    auto I = [&](const int u[4], int x, int y) -> u64 {   // |boom x n boom y|
        int p = pair_id[x][y], b0 = pairs[p][0], b1 = pairs[p][1];
        return pair_overlap[p][(size_t)u[b0] * Kb[b1] + u[b1]];
    };
    // Highest score a configuration could possibly reach (never below its true score, so
    // skipping configurations whose bound can't beat the best never loses the real best).
    // Split the booms into two pairs {a,b},{c,d}:
    //   seen by >=1 sensor  <=  |a u b| + |c u d|
    //   seen by >=2 sensors <=  |a n b| + |c n d| + (seen once in each pair)
    //                           where "once in each pair" <= min(|a u b|, |c u d|, |a n c|+|a n d|+|b n c|+|b n d|)
    //   seen by >=3 or 4 sensors is a subset of >=2, so the >=2 bound also holds.
    const int splits[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};
    auto bound = [&](const int u[4]) -> u64 {
        u64 best = ~u64(0);
        for (const auto& sp : splits) {
            const int a = sp[0], b = sp[1], c = sp[2], d = sp[3];
            u64 v;
            if (min_sensors == 1) {
                v = U(u, a, b) + U(u, c, d);
            } else {
                u64 cross = I(u, a, c) + I(u, a, d) + I(u, b, c) + I(u, b, d);
                v = I(u, a, b) + I(u, c, d) + std::min({U(u, a, b), U(u, c, d), cross});
            }
            best = std::min(best, v);
        }
        return best;
    };

    // Good starting threshold: greedy coordinate ascent (only used to skip hopeless configs)
    u64 seed_value = 0;
    if (!same_all) {
        int g[4];
        for (int b = 0; b < 4; ++b) g[b] = (int)(std::max_element(single[b].begin(), single[b].end()) - single[b].begin());
        seed_value = eval(g);
        for (bool improved = true; improved;) {
            improved = false;
            for (int b = 0; b < 4; ++b)
                for (int u = 0; u < Kb[b]; ++u) {
                    int c[4] = {g[0], g[1], g[2], g[3]};
                    c[b] = u;
                    u64 v = eval(c);
                    if (v > seed_value) { seed_value = v; g[b] = u; improved = true; }
                }
        }
        say("  greedy starting point: avg " + fmt(avg(seed_value)) + " detections per time point\n");
    }

    // The search itself. Best = first configuration (in loop order) with the highest count,
    // exactly what a plain double loop with "if (avg > best) best = this" gives.
    struct Evaluated { u64 value; double raw_index; int li[4]; int ai[4]; };
    std::vector<Evaluated> evaluated;
    u64 best_value = 0;
    bool have_best = false;
    int best_li[4] = {0, 0, 0, 0}, best_ai[4] = {0, 0, 0, 0};
    long long exact_evals = 0, skipped = 0;
    double raw_counter = 0;
    std::ostringstream history;

    auto consider = [&](const int li[4], const int ai[4], u64 value) {
        ++exact_evals;
        evaluated.push_back({value, raw_counter, {li[0], li[1], li[2], li[3]}, {ai[0], ai[1], ai[2], ai[3]}});
        if (!have_best || value > best_value) {
            have_best = true;
            best_value = value;
            std::copy(li, li + 4, best_li);
            std::copy(ai, ai + 4, best_ai);
            std::ostringstream o;
            o << "  new best: avg " << std::setw(10) << fmt(avg(value)) << "  L=[";
            for (int b = 0; b < 4; ++b) o << (b ? ", " : "") << fmt(grid[b].lengths[li[b]]);
            o << "] km  (polar, azimuth)=[";
            for (int b = 0; b < 4; ++b) {
                const auto& an = grid[b].angles[ai[b]];
                o << (b ? ", " : "") << "(" << fmt(an.first) << ", " << fmt(an.second) << ")";
            }
            o << "] deg\n";
            history << o.str();
            say(o.str());
        }
    };

    if (same_all) {
        const BoomGrid& g = grid[0];
        for (int li = 0; li < g.nL(); ++li)            // outer loop: length
            for (int ai = 0; ai < g.nA(); ++ai) {      // inner loop: angles
                int uu[4];
                for (int b = 0; b < 4; ++b) uu[b] = grid[b].uid[li * g.nA() + ai];
                int L4[4] = {li, li, li, li}, A4[4] = {ai, ai, ai, ai};
                consider(L4, A4, eval(uu));
                raw_counter += 1;
            }
    } else {
        // prune: a config can only become the best if its bound exceeds the current best
        // (and is at least the greedy value, which some config is known to reach)
        int li[4], ai[4], u[4];
        for (li[0] = 0; li[0] < grid[0].nL(); ++li[0])
        for (li[1] = 0; li[1] < grid[1].nL(); ++li[1])
        for (li[2] = 0; li[2] < grid[2].nL(); ++li[2])
        for (li[3] = 0; li[3] < grid[3].nL(); ++li[3]) {             // outer loop: boom lengths
            for (ai[0] = 0; ai[0] < grid[0].nA(); ++ai[0]) {
                u[0] = grid[0].uid[li[0] * grid[0].nA() + ai[0]];
                for (ai[1] = 0; ai[1] < grid[1].nA(); ++ai[1]) {
                    u[1] = grid[1].uid[li[1] * grid[1].nA() + ai[1]];
                    for (ai[2] = 0; ai[2] < grid[2].nA(); ++ai[2]) {
                        u[2] = grid[2].uid[li[2] * grid[2].nA() + ai[2]];
                        for (ai[3] = 0; ai[3] < grid[3].nA(); ++ai[3]) {  // inner loop: boom angles
                            u[3] = grid[3].uid[li[3] * grid[3].nA() + ai[3]];
                            u64 ub = bound(u);
                            if (ub < seed_value || (have_best && ub <= best_value)) {
                                ++skipped;
                            } else {
                                consider(li, ai, eval(u));
                            }
                            raw_counter += 1;
                        }
                    }
                }
            }
        }
    }

    // Optional self-check: evaluate every configuration with no pruning (slow; for testing)
    if (!same_all && cfg.get<bool>("verify_exhaustive", false)) {
        u64 bv = 0; bool hb = false; int bl[4] = {0,0,0,0}, ba[4] = {0,0,0,0};
        int li[4], ai[4], u[4];
        for (li[0] = 0; li[0] < grid[0].nL(); ++li[0]) for (li[1] = 0; li[1] < grid[1].nL(); ++li[1])
        for (li[2] = 0; li[2] < grid[2].nL(); ++li[2]) for (li[3] = 0; li[3] < grid[3].nL(); ++li[3])
        for (ai[0] = 0; ai[0] < grid[0].nA(); ++ai[0]) for (ai[1] = 0; ai[1] < grid[1].nA(); ++ai[1])
        for (ai[2] = 0; ai[2] < grid[2].nA(); ++ai[2]) for (ai[3] = 0; ai[3] < grid[3].nA(); ++ai[3]) {
            for (int b = 0; b < 4; ++b) u[b] = grid[b].uid[li[b] * grid[b].nA() + ai[b]];
            u64 v = eval(u);
            if (!hb || v > bv) { hb = true; bv = v; std::copy(li, li + 4, bl); std::copy(ai, ai + 4, ba); }
        }
        bool same = (bv == best_value) && std::equal(bl, bl + 4, best_li) && std::equal(ba, ba + 4, best_ai);
        say(std::string("  exhaustive check: ") + (same ? "PASS (same best configuration)" : "FAIL") +
            " exhaustive avg " + fmt(avg(bv)) + " vs search avg " + fmt(avg(best_value)) + "\n");
    }

    std::ostringstream o2;
    o2 << "  configurations: " << std::setprecision(6) << raw_counter << "  simulated exactly: " << exact_evals
       << "  ruled out by bound: " << skipped << "  (" << std::fixed << std::setprecision(1)
       << seconds_since(t_search) << " s)\n";
    say(o2.str());

    // ---- best configuration --------------------------------------------------------------
    const BoomGrid* gb[4];
    for (int b = 0; b < 4; ++b) gb[b] = &grid[b];
    Eigen::Vector4d best_L;
    Eigen::ArrayXd best_ang_rad(8);
    int best_u[4];
    for (int b = 0; b < 4; ++b) {
        best_L[b] = gb[b]->lengths[best_li[b]];
        best_ang_rad[2 * b] = gb[b]->angles[best_ai[b]].first * M_PI / 180.0;
        best_ang_rad[2 * b + 1] = gb[b]->angles[best_ai[b]].second * M_PI / 180.0;
        best_u[b] = gb[b]->uid[best_li[b] * gb[b]->nA() + best_ai[b]];
    }
    std::vector<long long> best_per_tp(n_tp);
    {
        const std::vector<u64>* m[4] = {&mask(0, best_u[0]), &mask(1, best_u[1]), &mask(2, best_u[2]), &mask(3, best_u[3])};
        for (int j = 0; j < n_tp; ++j)
            best_per_tp[j] = (long long)popcount_at_least_k_range(min_sensors, m, store.tp_bit_offset[j], store.tp_bit_offset[j + 1]);
    }

    // ---- write tables --------------------------------------------------------------------
    {
        std::ofstream f(sweep_dir + "/single_boom_options.csv");
        f << "boom,length_km,polar_deg,azimuth_deg,avg_debris_seen_by_this_sensor\n";
        for (int b = 0; b < 4; ++b) {
            const BoomGrid& g = *gb[b];
            for (int raw = 0; raw < g.nL() * g.nA(); ++raw) {
                int u = g.uid[raw];
                f << b + 1 << "," << g.lengths[raw / g.nA()] << "," << g.angles[raw % g.nA()].first << ","
                  << g.angles[raw % g.nA()].second << "," << avg(single[b][u]) << "\n";
            }
        }
    }
    {
        std::stable_sort(evaluated.begin(), evaluated.end(), [](const Evaluated& x, const Evaluated& y) {
            return x.value != y.value ? x.value > y.value : x.raw_index < y.raw_index;
        });
        std::ofstream f(sweep_dir + "/top_configs.csv");
        f << "rank,avg_detections";
        for (int b = 1; b <= 4; ++b) f << ",L" << b << "_km,polar" << b << "_deg,azimuth" << b << "_deg";
        f << "\n";
        for (int r = 0; r < (int)evaluated.size() && r < top_n; ++r) {
            const auto& ev = evaluated[r];
            f << r + 1 << "," << avg(ev.value);
            for (int b = 0; b < 4; ++b)
                f << "," << gb[b]->lengths[ev.li[b]] << "," << gb[b]->angles[ev.ai[b]].first << ","
                  << gb[b]->angles[ev.ai[b]].second;
            f << "\n";
        }
    }

    auto write_best_json = [&](const std::vector<long long>* rerun_counts, const std::string& note) {
        pt::ptree j;
        j.put("sweep_dir", sweep_dir);
        j.put("avg_detections_per_time_point", avg(best_value));
        j.put("total_detections", best_value);
        j.put("num_time_points", n_tp);
        j.put("debris_per_time_point", (long long)num_samples * num_headings);
        j.put("detection_fraction", double(best_value) / std::max<long long>(1, total_debris));
        j.put("same_config_all_booms", same_all);
        j.put("min_sensors_per_detection", min_sensors);
        j.put("configurations_in_grid", raw_counter);
        pt::ptree booms;
        for (int b = 0; b < 4; ++b) {
            pt::ptree bt;
            bt.put("boom", b + 1);
            bt.put("length_km", best_L[b]);
            bt.put("polar_deg", gb[b]->angles[best_ai[b]].first);
            bt.put("azimuth_deg", gb[b]->angles[best_ai[b]].second);
            Eigen::Vector3d c = geom.get_corner_BF(b);
            Eigen::Vector3d s = geom.sensor_position_BF(b, best_L[b], best_ang_rad[2 * b], best_ang_rad[2 * b + 1]);
            pt::ptree cn, sn;
            for (int k = 0; k < 3; ++k) {
                pt::ptree v; v.put("", c[k]); cn.push_back({"", v});
                pt::ptree w; w.put("", s[k]); sn.push_back({"", w});
            }
            bt.add_child("corner_BF_km", cn);
            bt.add_child("sensor_BF_km", sn);
            bt.put("avg_debris_seen_by_this_sensor", avg(single[b][best_u[b]]));
            booms.push_back({"", bt});
        }
        j.add_child("booms", booms);
        pt::ptree per;
        for (int k = 0; k < n_tp; ++k) {
            pt::ptree r;
            r.put("time_s", times(k));
            r.put("detections", best_per_tp[k]);
            if (rerun_counts) r.put("detections_rerun", (*rerun_counts)[k]);
            per.push_back({"", r});
        }
        j.add_child("per_time_point", per);
        if (!note.empty()) j.put("best_case_check", note);
        pt::write_json(sweep_dir + "/best_config.json", j);
    };
    write_best_json(nullptr, "");

    {
        std::ostringstream o;
        o << "\n=== BEST CONFIGURATION ===\n"
          << "Average detections per time point (seen by >= " << min_sensors << " sensors): " << avg(best_value) << "  (" << best_value << " over "
          << n_tp << " time points, " << std::setprecision(4)
          << 100.0 * best_value / std::max<long long>(1, total_debris) << "% of debris)\n";
        for (int b = 0; b < 4; ++b)
            o << "  Boom " << b + 1 << ": length " << fmt(best_L[b]) << " km, polar " << fmt(gb[b]->angles[best_ai[b]].first)
              << " deg, azimuth " << fmt(gb[b]->angles[best_ai[b]].second) << " deg  (its sensor sees avg "
              << fmt(avg(single[b][best_u[b]])) << ")\n";
        say(o.str());
    }

    // ---- best case: regular simulation with the usual output folders ----------------------
    if (write_best_case) {
        say("\nRe-running the best configuration with the normal simulation (writes Debris_*/Sim_* into " +
            sweep_dir + ")\n");
        std::vector<long long> rerun(n_tp, 0);
        long long mismatched = 0;
        for (int j = 0; j < n_tp; ++j) {
            Eigen::Vector3d r_prop = orbit_table.row(j).segment<3>(8);
            Eigen::Vector3d v_prop = orbit_table.row(j).segment<3>(11);
            Orbit o;
            o.set_cartesian(r_prop, v_prop);
            o.set_mu(0);
            Satellite sat;
            sat.set_orbit(o);
            sat.set_boom_config(best_L, best_ang_rad);
            sat.set_soliton_params(soliton_params);
            sat.set_debris_seed(seed, (u64)j);
            sat.set_output_root(sweep_dir);
            sat.set_min_sensors_per_detection(min_sensors);
            std::ostringstream tag;
            tag << "tp" << std::setw(3) << std::setfill('0') << j;
            sat.set_run_tag(tag.str());
            rerun[j] = sat.detection_sim(num_samples, search_radius, final_time, num_headings);
            if (rerun[j] != best_per_tp[j]) ++mismatched;
        }
        std::string note = mismatched == 0
            ? "OK: re-run detections match the sweep at every time point"
            : "WARNING: re-run detections differ from the sweep at " + std::to_string(mismatched) + " time point(s)";
        write_best_json(&rerun, note);
        say("Best-case check: " + note + "\n");
    }

    say("\nTotal time: " + fmt(seconds_since(t_start) / 60.0, 4) + " min\n");
    say("Results: " + sweep_dir + "/best_config.json, top_configs.csv, single_boom_options.csv, sweep_log.txt\n");
    std::cout << "SWEEP_DIR=" << sweep_dir << "\n";
    return 0;
}
