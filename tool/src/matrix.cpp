#include "matrix.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cairn {

namespace {

// Standard NCBI BLOSUM62 matrix (Henikoff & Henikoff, 1992, PNAS 89:10915-10919)
// Order: A R N D C Q E G H I L K M F P S T W Y V
constexpr int8_t kBlosum62[20][20] = {
    /* A */ { 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0},
    /* R */ {-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3},
    /* N */ {-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3},
    /* D */ {-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3},
    /* C */ { 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1},
    /* Q */ {-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2},
    /* E */ {-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2},
    /* G */ { 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3},
    /* H */ {-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3},
    /* I */ {-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3},
    /* L */ {-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1},
    /* K */ {-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2},
    /* M */ {-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1},
    /* F */ {-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1},
    /* P */ {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2},
    /* S */ { 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2},
    /* T */ { 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0},
    /* W */ {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3},
    /* Y */ {-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1},
    /* V */ { 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4}
};

} // namespace

bool solve_ungapped_karlin(const std::array<std::array<int8_t, kAlphabetTotal>, kAlphabetTotal>& s,
                           const std::array<double, kAlphaSize>& p,
                           double& lambda_out,
                           double& H_out) {
    // Check negative expected score and existence of positive entry.
    double expected = 0.0;
    int max_s = -128;
    for (int i = 0; i < kAlphaSize; ++i) {
        for (int j = 0; j < kAlphaSize; ++j) {
            expected += p[i] * p[j] * s[i][j];
            if (s[i][j] > max_s) max_s = s[i][j];
        }
    }
    if (expected >= 0.0 || max_s <= 0) {
        return false;
    }

    auto eval_f = [&](double lam, double& f, double& df) {
        f = -1.0;
        df = 0.0;
        for (int i = 0; i < kAlphaSize; ++i) {
            for (int j = 0; j < kAlphaSize; ++j) {
                double pij = p[i] * p[j];
                double term = pij * std::exp(lam * s[i][j]);
                f += term;
                df += s[i][j] * term;
            }
        }
    };

    // Bracket root (f(0) = 0, f'(0) < 0, f(+inf) -> +inf).
    double lo = 1e-6;
    double hi = 1.0;
    for (int k = 0; k < 40; ++k) {
        double f = 0.0, df = 0.0;
        eval_f(hi, f, df);
        if (f > 0.0) break;
        hi *= 1.5;
    }
    double lam = 0.32;
    if (lam < lo || lam > hi) lam = 0.5 * (lo + hi);

    for (int iter = 0; iter < 80; ++iter) {
        double f = 0.0, df = 0.0;
        eval_f(lam, f, df);
        if (std::fabs(f) < 1e-13) break;
        if (f < 0.0) lo = lam;
        else hi = lam;
        double next = (df > 0.0) ? (lam - f / df) : 0.5 * (lo + hi);
        if (next <= lo || next >= hi || !std::isfinite(next)) {
            next = 0.5 * (lo + hi);
        }
        lam = next;
    }

    double H = 0.0;
    for (int i = 0; i < kAlphaSize; ++i) {
        for (int j = 0; j < kAlphaSize; ++j) {
            double term = p[i] * p[j] * std::exp(lam * s[i][j]);
            H += term * (lam * s[i][j]);
        }
    }
    if (!(lam > 0.0 && H > 0.0 && std::isfinite(lam) && std::isfinite(H))) {
        return false;
    }
    lambda_out = lam;
    H_out = H;
    return true;
}

SubMatrix make_blosum62(const std::vector<Sequence>& db) {
    SubMatrix m;
    for (int i = 0; i < kAlphaSize; ++i) {
        for (int j = 0; j < kAlphaSize; ++j) {
            if (kBlosum62[i][j] != kBlosum62[j][i]) {
                throw std::logic_error("BLOSUM62 symmetry check failed");
            }
            m.s[i][j] = kBlosum62[i][j];
        }
        m.s[i][kUnknownAA] = -1;
        m.s[kUnknownAA][i] = -1;
    }
    m.s[kUnknownAA][kUnknownAA] = -1;

    // Empirical database frequencies with Laplace smoothing.
    std::array<double, kAlphaSize> counts{};
    counts.fill(1.0);
    double total = static_cast<double>(kAlphaSize);
    for (const auto& rec : db) {
        for (uint8_t a : rec.seq) {
            if (a < kAlphaSize) {
                counts[a] += 1.0;
                total += 1.0;
            }
        }
    }
    for (int i = 0; i < kAlphaSize; ++i) {
        m.bg[i] = counts[i] / total;
        m.mat_bg[i] = 1.0 / kAlphaSize;
    }

    double u_lam = 0.3176, u_H = 0.4012;
    if (solve_ungapped_karlin(m.s, m.bg, u_lam, u_H)) {
        m.kp.ungapped_lambda = u_lam;
        m.kp.ungapped_H = u_H;
    }

    // Standard gapped BLOSUM62 (gap open 11, gap extend 1) Karlin-Altschul baseline (Altschul et al., 1997).
    // Will be refined with empirical calibration in later iterations.
    m.kp.lambda = 0.267;
    m.kp.K = 0.041;
    m.kp.H = 0.140;
    return m;
}

} // namespace cairn
