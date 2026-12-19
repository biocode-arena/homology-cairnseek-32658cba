#include "stats.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <random>

namespace cairn {

namespace {

constexpr double kLn2 = 0.69314718055994530942;
constexpr double kPi = 3.14159265358979323846;

bool fit_gumbel(std::vector<double>& scores, double& lambda_out, double& mu_out) {
    if (scores.size() < 40) return false;
    std::sort(scores.begin(), scores.end());
    size_t n = static_cast<size_t>(scores.size() * 0.98);
    if (n < 30) n = scores.size();

    double mean = 0.0;
    for (size_t i = 0; i < n; ++i) mean += scores[i];
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = scores[i] - mean;
        var += d * d;
    }
    var /= static_cast<double>(n);
    if (!(var > 1e-6)) return false;

    double beta = std::sqrt(6.0 * var) / kPi;
    if (!(beta > 1e-4)) return false;
    double lam = 1.0 / beta;

    for (int iter = 0; iter < 30; ++iter) {
        double max_ax = -1e30;
        for (size_t i = 0; i < n; ++i) {
            double ax = -lam * scores[i];
            if (ax > max_ax) max_ax = ax;
        }
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double w = std::exp(-lam * scores[i] - max_ax);
            s0 += w;
            s1 += w * scores[i];
            s2 += w * scores[i] * scores[i];
        }
        if (!(s0 > 0.0)) break;
        double e1 = s1 / s0;
        double e2 = s2 / s0 - e1 * e1;
        double f = (1.0 / lam) - mean + e1;
        double df = -(1.0 / (lam * lam)) - e2;
        if (!(std::fabs(df) > 1e-12)) break;
        double step = f / df;
        double next = lam - step;
        if (next <= 0.05 || next >= 2.5 || !std::isfinite(next)) break;
        lam = next;
        if (std::fabs(step) < 1e-5) break;
    }

    double max_ax = -1e30;
    for (size_t i = 0; i < n; ++i) {
        double ax = -lam * scores[i];
        if (ax > max_ax) max_ax = ax;
    }
    double s0 = 0.0;
    for (size_t i = 0; i < n; ++i) s0 += std::exp(-lam * scores[i] - max_ax);
    if (!(s0 > 0.0)) return false;
    double mu = -(max_ax + std::log(s0 / static_cast<double>(n))) / lam;
    if (!(lam > 0.05 && lam < 2.5 && std::isfinite(lam) && std::isfinite(mu))) return false;
    lambda_out = lam;
    mu_out = mu;
    return true;
}

Profile shuffle_profile(const Profile& src, std::mt19937& rng) {
    Profile out = src;
    if (src.len <= 1) return out;
    std::vector<int> perm(src.len);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0; i < src.len; ++i) {
        int s = perm[i];
        std::copy_n(src.probs.data() + static_cast<size_t>(s) * kAlphaSize,
                    kAlphaSize, out.probs.data() + static_cast<size_t>(i) * kAlphaSize);
        std::copy_n(src.log_odds.data() + static_cast<size_t>(s) * kAlphaSize,
                    kAlphaSize, out.log_odds.data() + static_cast<size_t>(i) * kAlphaSize);
        out.neff[i] = src.neff[s];
        out.gap_occ[i] = src.gap_occ[s];
    }
    return out;
}

} // namespace

CalibResult BinnedCalib2D::interpolate(double neff_q, double neff_t) const {
    double denom = std::max(0.3, log_deep_neff);
    double u = std::clamp(std::log(std::max(1.0, neff_q)) / denom, 0.0, 1.0);
    double v = std::clamp(std::log(std::max(1.0, neff_t)) / denom, 0.0, 1.0);
    // Symmetric bilinear weights on [0,1]^2:
    //   (0,0) -> ss,  (1,0) & (0,1) -> sd,  (1,1) -> dd
    double w_ss = (1.0 - u) * (1.0 - v);
    double w_sd = u * (1.0 - v) + (1.0 - u) * v;
    double w_dd = u * v;

    CalibResult out;
    out.lambda = w_ss * ss.lambda + w_sd * sd.lambda + w_dd * dd.lambda;
    double logK = w_ss * std::log(std::max(1e-12, ss.K))
                + w_sd * std::log(std::max(1e-12, sd.K))
                + w_dd * std::log(std::max(1e-12, dd.K));
    out.K = std::exp(logK);
    out.H = w_ss * ss.H + w_sd * sd.H + w_dd * dd.H;
    return out;
}

CalibResult calibrate_gapped_ka(const SubMatrix& mat,
                                const GapParams& gap,
                                int seq_len,
                                int num_pairs,
                                uint32_t seed) {
    CalibResult res;
    res.lambda = mat.kp.lambda;
    res.K = mat.kp.K;
    res.H = mat.kp.H;

    std::mt19937 rng(seed);
    std::array<double, kAlphaSize> cdf{};
    double acc = 0.0;
    for (int a = 0; a < kAlphaSize; ++a) {
        acc += mat.bg[a];
        cdf[a] = acc;
    }
    cdf[kAlphaSize - 1] = 1.0;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    auto sample_seq = [&](std::vector<uint8_t>& out) {
        out.resize(seq_len);
        for (int i = 0; i < seq_len; ++i) {
            double r = u(rng);
            uint8_t aa = 0;
            while (aa < kAlphaSize - 1 && r > cdf[aa]) ++aa;
            out[i] = aa;
        }
    };

    const bool use_avx2 = cpu_has_avx2();
    AlignWorkspace ws;
    StripedProfile16 sprof;
    std::vector<uint8_t> qa, ta;
    std::vector<double> scores;
    scores.reserve(num_pairs);

    for (int k = 0; k < num_pairs; ++k) {
        sample_seq(qa);
        sample_seq(ta);
        build_striped_profile_seq(qa.data(), seq_len, mat, 1, sprof);
        int32_t sc = sw_local_striped16(sprof, ta.data(), seq_len, gap, ws, use_avx2);
        if (sc == std::numeric_limits<int32_t>::max()) {
            sc = sw_local_score(qa.data(), seq_len, ta.data(), seq_len, mat, gap, ws);
        }
        scores.push_back(static_cast<double>(sc));
    }

    double lam = 0.0, mu = 0.0;
    if (!fit_gumbel(scores, lam, mu)) return res;

    double H_est = std::clamp(mat.kp.H * (lam / std::max(0.05, mat.kp.lambda)), 0.05, 0.8);
    double K_est = mat.kp.K;
    for (int it = 0; it < 5; ++it) {
        double edge = std::max(0.0, std::log(std::max(1e-12, K_est * seq_len * seq_len)) / H_est);
        double eff = std::max(10.0, static_cast<double>(seq_len) - edge);
        K_est = std::exp(lam * mu) / (eff * eff);
        K_est = std::clamp(K_est, 1e-4, 1.0);
    }
    res.lambda = lam;
    res.K = K_est;
    res.H = H_est;
    return res;
}

double compute_pair_evalue(double raw_score,
                           int qlen,
                           int tlen,
                           size_t n_db,
                           const CalibResult& kp,
                           double& bitscore_out) {
    double logK = std::log(std::max(1e-12, kp.K));
    bitscore_out = (kp.lambda * raw_score - logK) / kLn2;
    if (!std::isfinite(bitscore_out)) bitscore_out = 0.0;

    double mn = static_cast<double>(qlen) * static_cast<double>(tlen);
    double edge = (mn > 0.0 && kp.H > 0.0) ? std::max(0.0, std::log(std::max(1e-12, kp.K * mn)) / kp.H) : 0.0;
    double m_eff = std::max(1.0, static_cast<double>(qlen) - edge);
    double t_eff = std::max(1.0, static_cast<double>(tlen) - edge);
    double log_mult = logK + std::log(m_eff) + std::log(t_eff) + std::log(static_cast<double>(std::max<size_t>(1, n_db)));
    double log_ev = log_mult - kp.lambda * raw_score;
    if (log_ev < -740.0) return 0.0;
    if (log_ev > 700.0) return std::exp(700.0);
    double ev = std::exp(log_ev);
    return (std::isfinite(ev) && ev >= 0.0) ? ev : 0.0;
}

CalibResult calibrate_pp_ka(const std::vector<Profile>& group_a,
                            const std::vector<Profile>& group_b,
                            const MatrixModel& model,
                            const PPParams& ppp,
                            const CalibResult& base_kp,
                            int num_pairs,
                            uint32_t seed) {
    CalibResult res = base_kp;
    if (group_a.empty() || group_b.empty()) return res;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> da(0, group_a.size() - 1);
    std::uniform_int_distribution<size_t> db(0, group_b.size() - 1);
    PPWorkspace ws;
    std::vector<double> raw_s, log_mn, adj_scores;
    raw_s.reserve(num_pairs);
    log_mn.reserve(num_pairs);
    PPParams no_fwd = ppp;
    no_fwd.compute_forward = false;

    for (int tries = 0; tries < num_pairs * 4 && static_cast<int>(raw_s.size()) < num_pairs; ++tries) {
        const Profile& qp = group_a[da(rng)];
        const Profile& dp = group_b[db(rng)];
        if (qp.len < 45 || dp.len < 45 || qp.len > 550 || dp.len > 550) continue;
        Profile sq = shuffle_profile(qp, rng);
        Profile st = shuffle_profile(dp, rng);
        PPResult r = pp_align_score(sq, st, model, no_fwd, ws);
        if (r.viterbi <= 0.0) continue;
        double mn = static_cast<double>(sq.len) * static_cast<double>(st.len);
        double edge = std::max(0.0, std::log(std::max(1e-12, base_kp.K * mn)) / std::max(0.05, base_kp.H));
        double me = std::max(10.0, sq.len - edge);
        double te = std::max(10.0, st.len - edge);
        raw_s.push_back(r.viterbi);
        log_mn.push_back(std::log(me * te));
    }
    if (raw_s.size() < 60) return res;

    double lam = base_kp.lambda;
    double K = base_kp.K;
    for (int iter = 0; iter < 6; ++iter) {
        adj_scores.clear();
        for (size_t i = 0; i < raw_s.size(); ++i) {
            adj_scores.push_back(raw_s[i] - (log_mn[i] - std::log(10000.0)) / lam);
        }
        double nlam = 0.0, mu = 0.0;
        if (!fit_gumbel(adj_scores, nlam, mu)) break;
        lam = 0.5 * lam + 0.5 * nlam;
        K = std::clamp(std::exp(lam * mu) / 10000.0, 1e-4, 1.0);
    }
    res.lambda = std::clamp(lam, 0.08, 1.2);
    res.K = std::clamp(K, 1e-4, 1.0);
    res.H = std::clamp(base_kp.H * (res.lambda / std::max(0.05, base_kp.lambda)), 0.05, 0.8);
    return res;
}

BinnedCalib2D calibrate_pp_2d(const std::vector<Profile>& proflist,
                              const MatrixModel& model,
                              const PPParams& ppp,
                              const CalibResult& base_kp,
                              int num_pairs_per_cell,
                              uint32_t seed) {
    // Subsample deterministically up to 500 per bucket to avoid copying huge profile lists.
    std::vector<Profile> s_bin, d_bin;
    double sum_log_d = 0.0;
    size_t cnt_d = 0;
    for (const auto& p : proflist) {
        if (p.len < 45 || p.len > 550) continue;
        if (p.global_neff <= 1.08) {
            if (s_bin.size() < 400) s_bin.push_back(p);
        } else if (p.global_neff >= 2.0) {
            if (d_bin.size() < 400) d_bin.push_back(p);
            sum_log_d += std::log(p.global_neff);
            ++cnt_d;
        }
    }
    BinnedCalib2D bc;
    bc.ss = base_kp;
    bc.sd = base_kp;
    bc.dd = base_kp;
    if (s_bin.size() >= 20) {
        bc.ss = calibrate_pp_ka(s_bin, s_bin, model, ppp, base_kp, num_pairs_per_cell, seed);
    }
    if (d_bin.size() >= 20) {
        bc.log_deep_neff = std::max(0.7, sum_log_d / static_cast<double>(cnt_d));
        bc.dd = calibrate_pp_ka(d_bin, d_bin, model, ppp, base_kp, num_pairs_per_cell, seed + 19u);
        if (s_bin.size() >= 20) {
            bc.sd = calibrate_pp_ka(s_bin, d_bin, model, ppp, base_kp, num_pairs_per_cell, seed + 37u);
        } else {
            bc.sd = bc.dd;
        }
    } else {
        bc.sd = bc.ss;
        bc.dd = bc.ss;
    }
    return bc;
}

} // namespace cairn
