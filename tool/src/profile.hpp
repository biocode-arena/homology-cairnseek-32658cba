#pragma once

#include "align.hpp"
#include "fasta.hpp"
#include "matrix.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cairn {

struct Profile {
    int len = 0;
    double global_neff = 1.0;
    // Per-column AA probability distribution over 0..19 (sum to 1).
    std::vector<float> probs;       // size = len * 20
    // Per-column log-odds scores relative to background (in nats).
    std::vector<float> log_odds;    // size = len * 20
    // Per-column effective independent count.
    std::vector<float> neff;        // size = len
    // Scaled integer PSSM for fast SW / striped16 (size = len * 21).
    std::vector<int16_t> pssm;
    // Per-column gap open/extend multipliers (default 1.0) — optional.
    std::vector<float> gap_occ;     // fraction of non-gap observations (1.0 = core)
    // Average column probability across profile (for bias centering).
    std::array<double, kAlphaSize> avg_prob{};
};

struct RecruitedAln {
    uint32_t target_idx = 0;
    double evalue = 1.0;
    // For each query position i in [0..qlen-1], aligned target position >= 0 or -1.
    std::vector<int> q_to_t;
};

struct ProfileParams {
    double beta_pseudo = 10.0;     // pseudocount weight (Altschul et al., 1997)
    double id_cluster = 0.80;      // sequence identity threshold for redundancy weighting
    int score_scale = 4;           // integer fixed-point scaling for pssm
    bool use_local_bias = false;
    int bias_window = 20;
    double bias_strength = 0.0;
    bool use_henikoff = true;
    int min_aln_cols = 20;         // minimum aligned columns to recruit a hit
    double max_seq_id = 0.99;      // allow close homologs; weighting handles redundancy
    double min_entropy = 1.8;      // reject low-complexity recruited segments
};

// Transition probability matrix P(a | b) derived from a SubMatrix and background bg.
struct MatrixModel {
    std::array<double, kAlphaSize> bg{};
    std::array<std::array<double, kAlphaSize>, kAlphaSize> cond{}; // cond[b][a] = P(a | b)
    std::array<std::array<double, kAlphaSize>, kAlphaSize> log_odds{}; // ln(P(a|b)/bg[a])
    double lambda = 0.3176;
    double gapped_lambda = 0.267;
};

MatrixModel build_matrix_model(const SubMatrix& mat);

// Build a singleton Profile from a sequence (reduces to mat scores when global_neff = 1).
Profile build_singleton_profile(const Sequence& seq,
                                const MatrixModel& model,
                                const ProfileParams& params);

// Build a Profile from a seed sequence plus recruited local alignments against db.
// Uses strictly aligned local columns only (multi-domain safe), redundancy weighting
// (optional Henikoff position weights), and matrix-induced pseudocounts.
Profile build_profile_from_alignments(const Sequence& seed,
                                      const std::vector<Sequence>& db,
                                      const std::vector<RecruitedAln>& alns,
                                      const MatrixModel& model,
                                      const ProfileParams& params);

// Profile-to-profile local affine-gap SW (HHsearch-style log-sum-odds column scoring,
// Soding 2005) with optional compositional bias centering:
//   S(i,j) = (1/lam) * ln( sum_a p_q(i,a) * p_t(j,a) / bg[a] ) - comp_w * bias_corr
// If use_forward is true, also computes log-sum-exp Forward local score (in raw units).
struct ProfAlignScore {
    double viterbi = 0.0;
    double forward = 0.0;
    double comp_bias = 0.0;
    int q_start = 0, q_end = 0, t_start = 0, t_end = 0;
};

// Fast profile-profile Viterbi (and optional Forward) alignment.
// comp_mode:
//   0 = raw HH log-odds
//   1 = subtract global-profile expected score (bar_p_q vs p_t[j] + p_q[i] vs bar_p_t - bar_p_q vs bar_p_t)
//   2 = subtract aligned-segment expected score post-hoc (multi-domain safe!)
//   3 = dot-product / log-odds blend using single-seq exactness when neff == 1
ProfAlignScore align_profile_profile(const Profile& q,
                                     const Profile& t,
                                     const MatrixModel& model,
                                     double gap_open,
                                     double gap_ext,
                                     double comp_w,
                                     int comp_mode,
                                     bool compute_forward,
                                     double forward_temp_mult = 1.0,
                                     bool use_neff_boost = false,
                                     double pp_sharpness = 1.0);

// Fast profile-sequence Forward local alignment (log-sum-exp) given a float/int16 PSSM.
double forward_local_pssm(const int16_t* pssm, int qlen,
                          const uint8_t* t, int tlen,
                          double gap_open, double gap_ext,
                          double inv_temp);

} // namespace cairn
