#pragma once

#include "align.hpp"
#include "fasta.hpp"
#include "matrix.hpp"
#include "pp_align.hpp"
#include "profile.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cairn {

struct CalibResult {
    double lambda = 0.267;
    double K = 0.041;
    double H = 0.140;
};

// Smooth bilinear 2D (neff_q, neff_t) calibration model for profile-profile E-values.
// Interpolates (lambda, ln K) between (shallow x shallow), (shallow x deep), and (deep x deep).
struct BinnedCalib2D {
    CalibResult ss; // shallow x shallow
    CalibResult sd; // shallow x deep (symmetric)
    CalibResult dd; // deep x deep
    double log_deep_neff = 1.6; // ln(mean_deep_neff)

    CalibResult interpolate(double neff_q, double neff_t) const;
};

// Empirically calibrate gapped Karlin-Altschul (lambda, K, H) for a SubMatrix + GapParams.
CalibResult calibrate_gapped_ka(const SubMatrix& mat,
                                const GapParams& gap,
                                int seq_len = 250,
                                int num_pairs = 600,
                                uint32_t seed = 20261219u);

// Estimate length-adjusted E-value and bit score for a single hit.
double compute_pair_evalue(double raw_score,
                           int qlen,
                           int tlen,
                           size_t n_db,
                           const CalibResult& kp,
                           double& bitscore_out);

// Empirically calibrate (lambda, K) for profile-profile pairs drawn from (group_a x group_b)
// using deterministic column-shuffled profiles to preserve AA composition and profile depth.
CalibResult calibrate_pp_ka(const std::vector<Profile>& group_a,
                            const std::vector<Profile>& group_b,
                            const MatrixModel& model,
                            const PPParams& ppp,
                            const CalibResult& base_kp,
                            int num_pairs = 300,
                            uint32_t seed = 20261221u);

// Build a smooth 2D calibration model across shallow (neff <= 1.1) and deep (neff >= 2.0) profiles.
BinnedCalib2D calibrate_pp_2d(const std::vector<Profile>& proflist,
                              const MatrixModel& model,
                              const PPParams& ppp,
                              const CalibResult& base_kp,
                              int num_pairs_per_cell = 300,
                              uint32_t seed = 20261221u);

} // namespace cairn
