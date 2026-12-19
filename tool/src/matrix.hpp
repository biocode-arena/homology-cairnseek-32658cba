#pragma once

#include "fasta.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cairn {

struct KarlinParams {
    double lambda = 0.267;
    double K = 0.041;
    double H = 0.140;
    double ungapped_lambda = 0.3176;
    double ungapped_H = 0.4012;
};

struct SubMatrix {
    // Integer scores indexed [a][b] for 0..20.
    std::array<std::array<int8_t, kAlphabetTotal>, kAlphabetTotal> s{};
    // Database empirical amino acid frequencies over 0..19 (smoothed).
    std::array<double, kAlphaSize> bg{};
    // Implied background frequencies of the BLOSUM62 matrix itself (solved if needed).
    std::array<double, kAlphaSize> mat_bg{};
    KarlinParams kp;
};

// Build BLOSUM62 (Henikoff & Henikoff, 1992) matrix and compute background + Karlin-Altschul stats.
SubMatrix make_blosum62(const std::vector<Sequence>& db);

// Solve Karlin-Altschul ungapped lambda and relative entropy H for a 20x20 matrix and background p.
bool solve_ungapped_karlin(const std::array<std::array<int8_t, kAlphabetTotal>, kAlphabetTotal>& s,
                           const std::array<double, kAlphaSize>& p,
                           double& lambda_out,
                           double& H_out);

} // namespace cairn
