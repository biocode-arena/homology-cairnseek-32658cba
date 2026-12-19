#include "compbias.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cairn {

void compute_matrix_probs(SubMatrix& mat) {
    // Use database empirical background p (already smoothed in make_blosum62),
    // and ensure lambda solves sum_{i,j} p_i p_j exp(lam * s_ij) = 1.
    double lam = mat.kp.ungapped_lambda;
    double H = mat.kp.ungapped_H;
    if (solve_ungapped_karlin(mat.s, mat.bg, lam, H)) {
        mat.kp.ungapped_lambda = lam;
        mat.kp.ungapped_H = H;
    }
    // Check mat_bg as implied marginal of exp(lam * s_ij) (normalized to sum 1).
    std::array<double, kAlphaSize> q{};
    q.fill(1.0 / kAlphaSize);
    // Iterative proportional fitting (Sinkhorn) on symmetric matrix exp(lam * s_ij)
    // to obtain implied background frequencies q consistent with BLOSUM62 scores.
    std::array<std::array<double, kAlphaSize>, kAlphaSize> E{};
    for (int i = 0; i < kAlphaSize; ++i) {
        for (int j = 0; j < kAlphaSize; ++j) {
            E[i][j] = std::exp(lam * mat.s[i][j]);
        }
    }
    // Solve sum_j E[i][j] * q[j] = 1 (Altschul et al., 2005 linear system via damped fixed-point).
    // Actually using DB empirical bg is already well-matched for general proteins; keep mat.mat_bg = implied
    // marginal from E * q = 1 if positive, else fallback to mat.bg.
    std::array<double, kAlphaSize> u{};
    u.fill(1.0 / kAlphaSize);
    for (int iter = 0; iter < 50; ++iter) {
        double max_chg = 0.0;
        for (int i = 0; i < kAlphaSize; ++i) {
            double row_sum = 0.0;
            for (int j = 0; j < kAlphaSize; ++j) row_sum += E[i][j] * u[j];
            if (row_sum > 1e-12) {
                double nu = 0.5 * u[i] + 0.5 * (u[i] / row_sum);
                max_chg = std::max(max_chg, std::fabs(nu - u[i]));
                u[i] = nu;
            }
        }
        if (max_chg < 1e-10) break;
    }
    double sum_u = 0.0;
    for (int i = 0; i < kAlphaSize; ++i) sum_u += u[i];
    if (sum_u > 0.0 && std::isfinite(sum_u)) {
        for (int i = 0; i < kAlphaSize; ++i) mat.mat_bg[i] = std::max(1e-4, u[i] / sum_u);
    } else {
        mat.mat_bg = mat.bg;
    }
}

SubMatrix derive_scaled_matrix(const SubMatrix& base, double power_t) {
    if (std::fabs(power_t - 1.0) < 1e-9) {
        return base;
    }
    // Construct transition matrix T[i][j] = P(j | i) = bg[j] * exp(u_lam * s_ij),
    // normalize rows, and raise to integer/fractional power via eigendecomposition
    // or repeated squaring + linear interpolation for symmetric positive-definite scaling.
    const int N = kAlphaSize;
    std::array<double, kAlphaSize> p = base.bg;
    std::array<std::array<double, kAlphaSize>, kAlphaSize> P{}; // joint P_ij
    double tot = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            P[i][j] = p[i] * p[j] * std::exp(base.kp.ungapped_lambda * base.s[i][j]);
            tot += P[i][j];
        }
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) P[i][j] /= tot;
    }
    // Symmetrize marginal so row sums = p_sym.
    std::array<double, kAlphaSize> ps{};
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int j = 0; j < N; ++j) s += P[i][j];
        ps[i] = std::max(1e-6, s);
    }
    // Build symmetric matrix A = D^{-1/2} P D^{-1/2} whose eigenvalues lie in (-1, 1].
    std::array<std::array<double, kAlphaSize>, kAlphaSize> A{};
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i][j] = P[i][j] / std::sqrt(ps[i] * ps[j]);
        }
    }
    // Jacobi eigendecomposition of symmetric 20x20 matrix A.
    std::array<std::array<double, kAlphaSize>, kAlphaSize> V{};
    for (int i = 0; i < N; ++i) V[i][i] = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0;
        for (int r = 0; r < N - 1; ++r) {
            for (int c = r + 1; c < N; ++c) {
                double arc = A[r][c];
                off += arc * arc;
                if (std::fabs(arc) < 1e-14) continue;
                double diff = A[c][c] - A[r][r];
                double t_val;
                if (std::fabs(arc) < std::fabs(diff) * 1e-16) {
                    t_val = arc / diff;
                } else {
                    double phi = diff / (2.0 * arc);
                    t_val = 1.0 / (std::fabs(phi) + std::sqrt(phi * phi + 1.0));
                    if (phi < 0.0) t_val = -t_val;
                }
                double cs = 1.0 / std::sqrt(1.0 + t_val * t_val);
                double sn = t_val * cs;
                double tau = sn / (1.0 + cs);
                A[r][r] -= t_val * arc;
                A[c][c] += t_val * arc;
                A[r][c] = A[c][r] = 0.0;
                for (int k = 0; k < N; ++k) {
                    if (k != r && k != c) {
                        double akr = A[k][r], akc = A[k][c];
                        A[k][r] = A[r][k] = akr - sn * (akc + tau * akr);
                        A[k][c] = A[c][k] = akc + sn * (akr - tau * akc);
                    }
                    double vkr = V[k][r], vkc = V[k][c];
                    V[k][r] = vkr - sn * (vkc + tau * vkr);
                    V[k][c] = vkc + sn * (vkr - tau * vkc);
                }
            }
        }
        if (off < 1e-24) break;
    }

    // Reconstruct A^t = V diag(max(eps, eig_k)^t) V^T.
    SubMatrix out = base;
    std::array<std::array<double, kAlphaSize>, kAlphaSize> Pt{};
    double target_scale = base.kp.ungapped_lambda; // preserve approximate bit scale (1/3 bit units)
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double val = 0.0;
            for (int k = 0; k < N; ++k) {
                double ev = std::max(1e-6, A[k][k]);
                val += V[i][k] * V[j][k] * std::pow(ev, power_t);
            }
            Pt[i][j] = std::max(1e-12, val / std::sqrt(ps[i] * ps[j]));
        }
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double raw = std::log(Pt[i][j]) / target_scale;
            int iv = static_cast<int>(std::llround(raw));
            iv = std::clamp(iv, -12, 15);
            out.s[i][j] = static_cast<int8_t>(iv);
        }
    }
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            int8_t sym = static_cast<int8_t>(std::lround(0.5 * (out.s[i][j] + out.s[j][i])));
            out.s[i][j] = out.s[j][i] = sym;
        }
        out.s[i][kUnknownAA] = out.s[kUnknownAA][i] = -1;
    }
    out.s[kUnknownAA][kUnknownAA] = -1;
    double ul = target_scale, uh = 0.3;
    if (solve_ungapped_karlin(out.s, out.bg, ul, uh)) {
        out.kp.ungapped_lambda = ul;
        out.kp.ungapped_H = uh;
    }
    return out;
}

void build_seq_pssm(const uint8_t* seq, int len,
                    const SubMatrix& mat,
                    int scale,
                    int window,
                    double bias_strength,
                    int mode,
                    std::vector<int16_t>& pssm_out) {
    pssm_out.assign(static_cast<size_t>(len) * kAlphabetTotal, 0);
    if (len <= 0) return;

    const double fscale = static_cast<double>(scale);
    if (mode == 0 || bias_strength <= 0.0) {
        for (int i = 0; i < len; ++i) {
            int16_t* row = pssm_out.data() + static_cast<size_t>(i) * kAlphabetTotal;
            uint8_t qi = seq[i];
            for (int a = 0; a < kAlphabetTotal; ++a) {
                row[a] = static_cast<int16_t>(mat.s[qi][a] * scale);
            }
        }
        return;
    }

    // Background expected score for target residue a against database composition.
    std::array<double, kAlphaSize> bg_mean{};
    for (int a = 0; a < kAlphaSize; ++a) {
        double sum = 0.0;
        for (int b = 0; b < kAlphaSize; ++b) {
            sum += mat.bg[b] * mat.s[b][a];
        }
        bg_mean[a] = sum;
    }

    // Prefix sums of residue counts over standard 20 amino acids for O(20*L) window bias.
    std::vector<std::array<int, kAlphaSize>> pref(len + 1);
    pref[0].fill(0);
    for (int i = 0; i < len; ++i) {
        pref[i + 1] = pref[i];
        if (seq[i] < kAlphaSize) {
            pref[i + 1][seq[i]] += 1;
        }
    }

    const double lam = mat.kp.ungapped_lambda;
    for (int i = 0; i < len; ++i) {
        int l = std::max(0, i - window);
        int r = std::min(len, i + window + 1);
        int wlen = 0;
        std::array<int, kAlphaSize> cnt{};
        for (int b = 0; b < kAlphaSize; ++b) {
            cnt[b] = pref[r][b] - pref[l][b];
            wlen += cnt[b];
        }
        uint8_t qi = seq[i];
        int16_t* row = pssm_out.data() + static_cast<size_t>(i) * kAlphabetTotal;
        if (wlen <= 0 || qi >= kAlphaSize) {
            for (int a = 0; a < kAlphabetTotal; ++a) {
                row[a] = static_cast<int16_t>(mat.s[qi][a] * scale);
            }
            continue;
        }

        if (mode == 1) {
            // MMseqs2-style scalar per-position bias: mean score of qi against its local neighborhood
            // relative to background mean.
            double loc_sum = 0.0;
            for (int b = 0; b < kAlphaSize; ++b) {
                loc_sum += cnt[b] * mat.s[qi][b];
            }
            double bias = (loc_sum / wlen) - bg_mean[qi];
            double adj = bias_strength * bias;
            for (int a = 0; a < kAlphaSize; ++a) {
                double val = (static_cast<double>(mat.s[qi][a]) - adj) * fscale;
                row[a] = static_cast<int16_t>(std::clamp<int>(static_cast<int>(std::llround(val)), -127 * scale, 127 * scale));
            }
            row[kUnknownAA] = static_cast<int16_t>(-scale);
        } else if (mode == 2) {
            // Per-target-residue local expected-score subtraction (window profile centering).
            for (int a = 0; a < kAlphaSize; ++a) {
                double loc_sum = 0.0;
                for (int b = 0; b < kAlphaSize; ++b) {
                    loc_sum += cnt[b] * mat.s[b][a];
                }
                double bias = (loc_sum / wlen) - bg_mean[a];
                double val = (static_cast<double>(mat.s[qi][a]) - bias_strength * bias) * fscale;
                row[a] = static_cast<int16_t>(std::clamp<int>(static_cast<int>(std::llround(val)), -127 * scale, 127 * scale));
            }
            row[kUnknownAA] = static_cast<int16_t>(-scale);
        } else {
            // Mode 3: Bayesian local composition log-odds adjustment.
            // Smooth local frequencies with prior weight M = 20 toward DB background.
            const double prior_m = 20.0;
            for (int a = 0; a < kAlphaSize; ++a) {
                double f_loc = (cnt[a] + prior_m * mat.bg[a]) / (wlen + prior_m);
                double bias = std::log(f_loc / mat.bg[a]) / lam;
                double val = (static_cast<double>(mat.s[qi][a]) - bias_strength * bias) * fscale;
                row[a] = static_cast<int16_t>(std::clamp<int>(static_cast<int>(std::llround(val)), -127 * scale, 127 * scale));
            }
            row[kUnknownAA] = static_cast<int16_t>(-scale);
        }
    }
}

std::vector<uint8_t> compute_low_complexity_mask(const uint8_t* seq, int len,
                                                 int window,
                                                 double entropy_thresh) {
    std::vector<uint8_t> mask(len, 0);
    if (len < window) return mask;
    std::array<int, kAlphaSize> cnt{};
    int valid = 0;
    auto push = [&](uint8_t a) {
        if (a < kAlphaSize) { ++cnt[a]; ++valid; }
    };
    auto pop = [&](uint8_t a) {
        if (a < kAlphaSize) { --cnt[a]; --valid; }
    };
    for (int i = 0; i < window; ++i) push(seq[i]);
    auto check_mark = [&](int start) {
        if (valid < 6) return;
        double h = 0.0;
        double inv = 1.0 / valid;
        for (int b = 0; b < kAlphaSize; ++b) {
            if (cnt[b] > 0) {
                double p = cnt[b] * inv;
                h -= p * std::log2(p);
            }
        }
        if (h < entropy_thresh) {
            for (int k = start; k < start + window; ++k) mask[k] = 1;
        }
    };
    check_mark(0);
    for (int i = window; i < len; ++i) {
        pop(seq[i - window]);
        push(seq[i]);
        check_mark(i - window + 1);
    }
    return mask;
}

double compute_null2_bias(const int16_t* q_pssm, int qlen,
                          const uint8_t* t, int tlen,
                          const std::vector<int>& q_to_t,
                          const SubMatrix& mat,
                          double eff_lambda,
                          int scale,
                          double alpha_prior) {
    // HMMER3-style null2 correction (Eddy, 2008):
    // From the aligned columns of the query PSSM, compute the average emission
    // odds ratio q_null2(a) / bg(a) = (1/L) sum_k exp(lam * s_k(a)).
    // Then evaluate how strongly the aligned target residues match that biased
    // column-average composition (sum_k log(q_null2(t_k) / bg(t_k))).
    (void)qlen;
    (void)tlen;
    std::array<double, kAlphaSize> sum_odds{};
    int n_aln = 0;
    const double lam_scaled = eff_lambda / static_cast<double>(scale);
    for (size_t i = 0; i < q_to_t.size(); ++i) {
        int j = q_to_t[i];
        if (j < 0) continue;
        const int16_t* row = q_pssm + i * kAlphabetTotal;
        // Normalize column implied target distribution over 0..19.
        double max_z = -1e30;
        double z[kAlphaSize];
        for (int a = 0; a < kAlphaSize; ++a) {
            double v = std::log(mat.bg[a]) + lam_scaled * row[a];
            z[a] = v;
            if (v > max_z) max_z = v;
        }
        double denom = 0.0;
        for (int a = 0; a < kAlphaSize; ++a) denom += std::exp(z[a] - max_z);
        double log_denom = max_z + std::log(denom);
        for (int a = 0; a < kAlphaSize; ++a) {
            double p_emit = std::exp(z[a] - log_denom);
            sum_odds[a] += p_emit / mat.bg[a];
        }
        ++n_aln;
    }
    if (n_aln < 4) return 0.0;

    std::array<double, kAlphaSize> q_over_bg{};
    for (int a = 0; a < kAlphaSize; ++a) {
        // Light shrinkage toward 1.0 (background) for stability on short alignments.
        q_over_bg[a] = (sum_odds[a] + alpha_prior) / (n_aln + alpha_prior);
    }

    double bias_nats = 0.0;
    for (size_t i = 0; i < q_to_t.size(); ++i) {
        int j = q_to_t[i];
        if (j < 0) continue;
        uint8_t tj = t[j];
        if (tj < kAlphaSize) {
            bias_nats += std::log(q_over_bg[tj]);
        }
    }
    // Wait: also check symmetric direction (if target is biased and matches a biased query region),
    // already captured since q_over_bg[tj] > 1 whenever query expects tj more often than DB background!
    // HMMER3 mixture null model penalty in nats: max(0, bias_nats) (Eddy 2008 / HMMER3).
    if (bias_nats <= 0.0) return 0.0;
    // Convert nats back to scaled raw score units.
    return bias_nats / lam_scaled;
}

} // namespace cairn
