#pragma once

#include "profile.hpp"

#include <cstdint>
#include <vector>

namespace cairn {

enum class PPScoreType {
    HHLogOdds = 0,   // Soding (2005): (1/lam) * ln( sum_a p_q(a) * p_t(a) / bg(a) )
    Compass   = 1,   // Sadreyev & Grishin (2003): 0.5 * (p_q . log(p_t/bg) + p_t . log(p_q/bg)) / lam
    FFAS      = 2,   // Rychlewski et al. (2000): scaled sum_a (p_q(a)-bg(a))*(p_t(a)-bg(a))/bg(a)
};

struct PPParams {
    PPScoreType score_type = PPScoreType::HHLogOdds;
    double gap_open = 11.0;
    double gap_ext = 1.0;
    double comp_w = 0.5;
    int comp_mode = 1;            // 0=off, 1=global profile centering, 2=aligned-segment post-hoc, 3=comp1 + excess aligned-segment guard
    bool pos_only_bias = false;   // if true, only subtract positive compositional bias (no bonus)
    bool use_ps_gaps = false;     // position-specific gap open penalty using gap_occ
    double ps_gap_floor = 0.5;    // min multiplier for gapped loop columns
    bool compute_forward = false;
    double forward_temp_mult = 1.0;
    double pp_sharpness = 1.0;
    bool use_avx2_fma = false;
};

struct PPResult {
    double viterbi = 0.0;
    double forward = 0.0;
    double comp_bias = 0.0;
    int q_start = 0, q_end = 0, t_start = 0, t_end = 0;
    double q_neff_aln = 0.0;      // mean effective profile depth over aligned query segment (0 if unavailable)
    double t_neff_aln = 0.0;      // mean effective profile depth over aligned target segment (0 if unavailable)
};

// Runtime check for AVX2 + FMA support.
bool cpu_has_avx2_fma();

// Reusable workspace for fast profile-profile alignment (avoids per-pair allocations).
struct PPWorkspace {
    std::vector<float> qw;      // padded to 24 floats per column
    std::vector<float> tw;      // padded to 24 floats per column
    std::vector<float> q_lo;    // padded log-odds for Compass
    std::vector<float> t_lo;    // padded log-odds for Compass
    std::vector<float> bias_q;
    std::vector<float> bias_t;
    std::vector<float> H, E;
    std::vector<int> Hq, Ht, Eq, Et;
    std::vector<float> lM, lE;
    std::vector<uint8_t> bt;
};

// Fast profile-profile local alignment (score + endpoints + optional Forward).
PPResult pp_align_score(const Profile& q,
                        const Profile& t,
                        const MatrixModel& model,
                        const PPParams& params,
                        PPWorkspace& ws);

// Fast profile-profile local alignment with traceback (fills q_to_t).
PPResult pp_align_trace(const Profile& q,
                        const Profile& t,
                        const MatrixModel& model,
                        const PPParams& params,
                        PPWorkspace& ws,
                        std::vector<int>& q_to_t);

// Build a consensus sequence from a profile (highest log-odds residue per column)
// for blazing-fast AVX2 int16 pre-screening of target profiles.
std::vector<uint8_t> profile_consensus(const Profile& p, const MatrixModel& model);

} // namespace cairn
