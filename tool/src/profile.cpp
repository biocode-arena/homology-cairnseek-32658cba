#include "profile.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>

namespace cairn {

namespace {

inline double log_add_exp(double a, double b) {
    if (a < -1e20) return b;
    if (b < -1e20) return a;
    if (a > b) return a + std::log1p(std::exp(b - a));
    return b + std::log1p(std::exp(a - b));
}

// Fast IEEE-754 float natural log (~3e-4 relative accuracy, branchless).
inline float fast_logf(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    bits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m = 0.0f;
    std::memcpy(&m, &bits, sizeof(m));
    // Cubic minimax approximation of ln(m) on [1, 2].
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float lnm = 2.0f * t * (1.0f + t2 * (0.3333333f + t2 * 0.205f));
    return lnm + static_cast<float>(exp) * 0.69314718f;
}

inline float fast_log_add_expf(float a, float b) {
    float hi = (a > b) ? a : b;
    float diff = (a > b) ? (b - a) : (a - b);
    if (diff < -14.0f) return hi;
    return hi + std::log1p(std::exp(diff));
}

// Check Shannon entropy (in bits) of aligned seed residues to avoid recruiting low-complexity segments.
bool passes_complexity_check(const uint8_t* seq, const std::vector<int>& q_to_t, int min_cols, double min_ent) {
    std::array<int, kAlphaSize> cnt{};
    int n = 0;
    for (size_t i = 0; i < q_to_t.size(); ++i) {
        if (q_to_t[i] >= 0 && seq[i] < kAlphaSize) {
            ++cnt[seq[i]];
            ++n;
        }
    }
    if (n < min_cols) return false;
    double h = 0.0;
    double inv = 1.0 / n;
    for (int a = 0; a < kAlphaSize; ++a) {
        if (cnt[a] > 0) {
            double p = cnt[a] * inv;
            h -= p * std::log2(p);
        }
    }
    return h >= min_ent;
}

} // namespace

MatrixModel build_matrix_model(const SubMatrix& mat) {
    MatrixModel mm;
    mm.bg = mat.bg;
    mm.lambda = mat.kp.ungapped_lambda;
    mm.gapped_lambda = mat.kp.lambda;

    // Derive target conditional distribution P(a | b) = bg[a] * exp(lam * s_ba) normalized over a.
    for (int b = 0; b < kAlphaSize; ++b) {
        double sum = 0.0;
        for (int a = 0; a < kAlphaSize; ++a) {
            double v = mm.bg[a] * std::exp(mm.lambda * mat.s[b][a]);
            mm.cond[b][a] = v;
            sum += v;
        }
        if (sum > 0.0) {
            for (int a = 0; a < kAlphaSize; ++a) {
                mm.cond[b][a] /= sum;
                mm.log_odds[b][a] = std::log(std::max(1e-12, mm.cond[b][a] / mm.bg[a]));
            }
        }
    }
    return mm;
}

Profile build_singleton_profile(const Sequence& seq,
                                const MatrixModel& model,
                                const ProfileParams& params) {
    Profile prof;
    prof.len = static_cast<int>(seq.seq.size());
    prof.global_neff = 1.0;
    prof.probs.assign(static_cast<size_t>(prof.len) * kAlphaSize, 0.0f);
    prof.log_odds.assign(static_cast<size_t>(prof.len) * kAlphaSize, 0.0f);
    prof.neff.assign(prof.len, 1.0f);
    prof.gap_occ.assign(prof.len, 1.0f);
    prof.pssm.assign(static_cast<size_t>(prof.len) * kAlphabetTotal, 0);
    prof.avg_prob.fill(0.0);

    const double fscale = static_cast<double>(params.score_scale);
    for (int i = 0; i < prof.len; ++i) {
        uint8_t qi = seq.seq[i];
        float* pr = prof.probs.data() + static_cast<size_t>(i) * kAlphaSize;
        float* lo = prof.log_odds.data() + static_cast<size_t>(i) * kAlphaSize;
        int16_t* ps = prof.pssm.data() + static_cast<size_t>(i) * kAlphabetTotal;
        if (qi < kAlphaSize) {
            for (int a = 0; a < kAlphaSize; ++a) {
                pr[a] = static_cast<float>(model.cond[qi][a]);
                lo[a] = static_cast<float>(model.log_odds[qi][a]);
                ps[a] = static_cast<int16_t>(std::clamp<int>(
                    static_cast<int>(std::llround((model.log_odds[qi][a] / model.lambda) * fscale)),
                    -127 * params.score_scale, 127 * params.score_scale));
                prof.avg_prob[a] += pr[a];
            }
        } else {
            for (int a = 0; a < kAlphaSize; ++a) {
                pr[a] = static_cast<float>(model.bg[a]);
                lo[a] = 0.0f;
                ps[a] = static_cast<int16_t>(-params.score_scale);
                prof.avg_prob[a] += pr[a];
            }
        }
        ps[kUnknownAA] = static_cast<int16_t>(-params.score_scale);
    }
    if (prof.len > 0) {
        for (int a = 0; a < kAlphaSize; ++a) prof.avg_prob[a] /= prof.len;
    } else {
        prof.avg_prob = model.bg;
    }
    return prof;
}

Profile build_profile_from_alignments(const Sequence& seed,
                                      const std::vector<Sequence>& db,
                                      const std::vector<RecruitedAln>& alns,
                                      const MatrixModel& model,
                                      const ProfileParams& params) {
    const int L = static_cast<int>(seed.seq.size());
    // Filter alignments for complexity & minimum aligned columns; deduplicate deterministically.
    std::vector<const RecruitedAln*> valid;
    valid.reserve(alns.size());
    for (const auto& a : alns) {
        if (static_cast<int>(a.q_to_t.size()) != L) continue;
        if (!passes_complexity_check(seed.seq.data(), a.q_to_t, params.min_aln_cols, params.min_entropy)) {
            continue;
        }
        // Also check target aligned segment complexity.
        const auto& tseq = db[a.target_idx].seq;
        std::array<int, kAlphaSize> tcnt{};
        int tn = 0;
        for (int i = 0; i < L; ++i) {
            int j = a.q_to_t[i];
            if (j >= 0 && j < static_cast<int>(tseq.size()) && tseq[j] < kAlphaSize) {
                ++tcnt[tseq[j]];
                ++tn;
            }
        }
        if (tn < params.min_aln_cols) continue;
        double th = 0.0, tinv = 1.0 / tn;
        for (int c = 0; c < kAlphaSize; ++c) {
            if (tcnt[c] > 0) { double p = tcnt[c] * tinv; th -= p * std::log2(p); }
        }
        if (th < params.min_entropy) continue;
        valid.push_back(&a);
    }

    if (valid.empty()) {
        return build_singleton_profile(seed, model, params);
    }

    // Sort deterministically by target id (or index) for reproducibility.
    std::sort(valid.begin(), valid.end(), [&](const RecruitedAln* x, const RecruitedAln* y) {
        return db[x->target_idx].id < db[y->target_idx].id;
    });

    const int M = static_cast<int>(valid.size()) + 1; // index 0 = seed
    // Compute pairwise identity-based redundancy weights (HHsearch/UniRef style) AND
    // optional Henikoff position-based sequence weights.
    auto get_res = [&](int m, int i) -> uint8_t {
        if (m == 0) return seed.seq[i];
        int j = valid[m - 1]->q_to_t[i];
        if (j < 0) return 255; // gap / unaligned
        uint8_t aa = db[valid[m - 1]->target_idx].seq[j];
        return (aa < kAlphaSize) ? aa : 255;
    };

    // Simple cluster-count weight per sequence against all others overlapping >= 15 cols.
    std::vector<double> seq_w(M, 1.0);
    if (M <= 400) {
        std::vector<double> cluster_sz(M, 1.0);
        for (int a = 0; a < M; ++a) {
            for (int b = a + 1; b < M; ++b) {
                int same = 0, both = 0;
                for (int i = 0; i < L; ++i) {
                    uint8_t ra = get_res(a, i);
                    uint8_t rb = get_res(b, i);
                    if (ra < kAlphaSize && rb < kAlphaSize) {
                        ++both;
                        if (ra == rb) ++same;
                    }
                }
                if (both >= 15 && static_cast<double>(same) / both >= params.id_cluster) {
                    cluster_sz[a] += 1.0;
                    cluster_sz[b] += 1.0;
                }
            }
        }
        for (int a = 0; a < M; ++a) seq_w[a] = 1.0 / cluster_sz[a];
    }

    // Per-column Henikoff weighting + effective count computation.
    std::vector<double> col_w_sum(L, 0.0);
    std::vector<double> col_neff(L, 1.0);
    std::vector<std::array<double, kAlphaSize>> col_cnt(L);
    for (int i = 0; i < L; ++i) col_cnt[i].fill(0.0);

    // Compute per-column residue counts and distinct residue count r_i.
    std::vector<std::array<double, kAlphaSize>> raw_w(L);
    for (int i = 0; i < L; ++i) raw_w[i].fill(0.0);
    std::vector<int> col_nseq(L, 0);
    for (int i = 0; i < L; ++i) {
        for (int m = 0; m < M; ++m) {
            uint8_t aa = get_res(m, i);
            if (aa < kAlphaSize) {
                raw_w[i][aa] += seq_w[m];
                col_nseq[i] += 1;
            }
        }
    }

    if (params.use_henikoff) {
        // Compute Henikoff weights strictly over columns aligned by >=2 sequences.
        std::vector<double> h_w(M, 0.0);
        std::vector<int> h_cols(M, 0);
        for (int i = 0; i < L; ++i) {
            if (col_nseq[i] < 2) continue;
            int r_i = 0;
            std::array<int, kAlphaSize> c_i{};
            for (int m = 0; m < M; ++m) {
                uint8_t aa = get_res(m, i);
                if (aa < kAlphaSize) {
                    if (c_i[aa] == 0) ++r_i;
                    ++c_i[aa];
                }
            }
            if (r_i <= 1) continue;
            for (int m = 0; m < M; ++m) {
                uint8_t aa = get_res(m, i);
                if (aa < kAlphaSize) {
                    h_w[m] += 1.0 / (static_cast<double>(r_i) * c_i[aa]);
                    ++h_cols[m];
                }
            }
        }
        // Blend cluster-redundancy weight with Henikoff diversity weight, keeping seed well anchored.
        double max_hw = 0.0;
        for (int m = 0; m < M; ++m) {
            if (h_cols[m] > 0) {
                h_w[m] /= h_cols[m];
                max_hw = std::max(max_hw, h_w[m]);
            }
        }
        if (max_hw > 0.0) {
            for (int m = 0; m < M; ++m) {
                double hw_norm = (h_cols[m] > 0) ? (h_w[m] / max_hw) : 1.0;
                seq_w[m] = seq_w[m] * (0.5 + 0.5 * hw_norm);
            }
        }
    }

    // Re-accumulate column weighted counts and effective independent sequence counts.
    // Effective count at column i: sum of redundancy-adjusted weights (capped by diversity!).
    double sum_neff = 0.0;
    int cnt_cov = 0;
    for (int i = 0; i < L; ++i) {
        double wtot = 0.0;
        int n_distinct = 0;
        for (int m = 0; m < M; ++m) {
            uint8_t aa = get_res(m, i);
            if (aa < kAlphaSize) {
                // Slightly upweight seed (m==0) if few homologs so motif stays anchored.
                double wm = (m == 0) ? std::max(seq_w[0], 0.5) : seq_w[m];
                col_cnt[i][aa] += wm;
                wtot += wm;
            }
        }
        // Estimate independent count using Shannon diversity / cluster weight sum.
        for (int a = 0; a < kAlphaSize; ++a) {
            if (col_cnt[i][a] > 0.0) ++n_distinct;
        }
        col_w_sum[i] = wtot;
        // Effective count: number of cluster-weighted sequences covering column i.
        double eff_n = 0.0;
        for (int m = 0; m < M; ++m) {
            uint8_t aa = get_res(m, i);
            if (aa < kAlphaSize) eff_n += seq_w[m];
        }
        col_neff[i] = std::max(1.0, eff_n);
        if (col_nseq[i] >= 2) {
            sum_neff += col_neff[i];
            ++cnt_cov;
        }
        (void)n_distinct;
    }

    Profile prof;
    prof.len = L;
    prof.global_neff = (cnt_cov > 0) ? (sum_neff / cnt_cov) : 1.0;
    prof.probs.assign(static_cast<size_t>(L) * kAlphaSize, 0.0f);
    prof.log_odds.assign(static_cast<size_t>(L) * kAlphaSize, 0.0f);
    prof.neff.assign(L, 1.0f);
    prof.gap_occ.assign(L, 1.0f);
    prof.pssm.assign(static_cast<size_t>(L) * kAlphabetTotal, 0);
    prof.avg_prob.fill(0.0);

    const double fscale = static_cast<double>(params.score_scale);
    for (int i = 0; i < L; ++i) {
        float* pr = prof.probs.data() + static_cast<size_t>(i) * kAlphaSize;
        float* lo = prof.log_odds.data() + static_cast<size_t>(i) * kAlphaSize;
        int16_t* ps = prof.pssm.data() + static_cast<size_t>(i) * kAlphabetTotal;
        prof.neff[i] = static_cast<float>(col_neff[i]);
        prof.gap_occ[i] = static_cast<float>(col_nseq[i]) / static_cast<float>(M);

        if (col_nseq[i] <= 1 || col_w_sum[i] <= 0.0) {
            uint8_t qi = seed.seq[i];
            if (qi < kAlphaSize) {
                for (int a = 0; a < kAlphaSize; ++a) {
                    pr[a] = static_cast<float>(model.cond[qi][a]);
                    lo[a] = static_cast<float>(model.log_odds[qi][a]);
                    ps[a] = static_cast<int16_t>(std::clamp<int>(
                        static_cast<int>(std::llround((model.log_odds[qi][a] / model.lambda) * fscale)),
                        -127 * params.score_scale, 127 * params.score_scale));
                    prof.avg_prob[a] += pr[a];
                }
            } else {
                for (int a = 0; a < kAlphaSize; ++a) {
                    pr[a] = static_cast<float>(model.bg[a]);
                    lo[a] = 0.0f;
                    ps[a] = static_cast<int16_t>(-params.score_scale);
                    prof.avg_prob[a] += pr[a];
                }
            }
            ps[kUnknownAA] = static_cast<int16_t>(-params.score_scale);
            continue;
        }

        // Empirical frequency f_obs.
        std::array<double, kAlphaSize> f_obs{};
        for (int a = 0; a < kAlphaSize; ++a) {
            f_obs[a] = col_cnt[i][a] / col_w_sum[i];
        }
        // Matrix-induced target-frequency pseudocounts (Altschul et al., 1997):
        // g_a = sum_b f_obs[b] * P(a | b).
        std::array<double, kAlphaSize> g{};
        g.fill(0.0);
        for (int b = 0; b < kAlphaSize; ++b) {
            if (f_obs[b] <= 0.0) continue;
            for (int a = 0; a < kAlphaSize; ++a) {
                g[a] += f_obs[b] * model.cond[b][a];
            }
        }
        // Smooth transition from singleton (alpha=0 => pure matrix cond) to deep profile.
        double alpha = std::max(0.0, col_neff[i] - 1.0);
        double beta = params.beta_pseudo;
        double denom = alpha + beta;
        for (int a = 0; a < kAlphaSize; ++a) {
            double p = (alpha * f_obs[a] + beta * g[a]) / denom;
            p = std::max(1e-7, p);
            pr[a] = static_cast<float>(p);
            double l = std::log(p / model.bg[a]);
            lo[a] = static_cast<float>(l);
            ps[a] = static_cast<int16_t>(std::clamp<int>(
                static_cast<int>(std::llround((l / model.lambda) * fscale)),
                -127 * params.score_scale, 127 * params.score_scale));
            prof.avg_prob[a] += p;
        }
        ps[kUnknownAA] = static_cast<int16_t>(-params.score_scale);
    }
    if (L > 0) {
        for (int a = 0; a < kAlphaSize; ++a) prof.avg_prob[a] /= L;
    } else {
        prof.avg_prob = model.bg;
    }
    return prof;
}

ProfAlignScore align_profile_profile(const Profile& q,
                                     const Profile& t,
                                     const MatrixModel& model,
                                     double gap_open,
                                     double gap_ext,
                                     double comp_w,
                                     int comp_mode,
                                     bool compute_forward,
                                     double forward_temp_mult,
                                     bool use_neff_boost,
                                     double pp_sharpness) {
    ProfAlignScore out;
    const int ql = q.len;
    const int tl = t.len;
    if (ql <= 0 || tl <= 0) return out;

    const float inv_lam = static_cast<float>(1.0 / model.lambda);
    const float sharp = static_cast<float>(pp_sharpness);
    const float cw = static_cast<float>(comp_w);
    // Precompute 1/bg[a] and profile-averaged bias terms.
    float inv_bg[kAlphaSize];
    for (int a = 0; a < kAlphaSize; ++a) inv_bg[a] = static_cast<float>(1.0 / model.bg[a]);

    // Precompute query and target composition correction vectors against the partner's average profile.
    std::vector<float> bias_q(ql, 0.0f), bias_t(tl, 0.0f);
    float bias_0 = 0.0f;
    if (comp_mode == 1 && comp_w > 0.0) {
        double s0 = 0.0;
        for (int a = 0; a < kAlphaSize; ++a) s0 += q.avg_prob[a] * t.avg_prob[a] * inv_bg[a];
        bias_0 = static_cast<float>(std::log(std::max(1e-12, s0))) * inv_lam;
        for (int i = 0; i < ql; ++i) {
            const float* pq = q.probs.data() + static_cast<size_t>(i) * kAlphaSize;
            double s = 0.0;
            for (int a = 0; a < kAlphaSize; ++a) s += pq[a] * t.avg_prob[a] * inv_bg[a];
            bias_q[i] = static_cast<float>(std::log(std::max(1e-12, s))) * inv_lam;
        }
        for (int j = 0; j < tl; ++j) {
            const float* pt = t.probs.data() + static_cast<size_t>(j) * kAlphaSize;
            double s = 0.0;
            for (int a = 0; a < kAlphaSize; ++a) s += pt[a] * q.avg_prob[a] * inv_bg[a];
            bias_t[j] = static_cast<float>(std::log(std::max(1e-12, s))) * inv_lam;
        }
    }

    // Pre-scale q[i][a] / bg[a] for faster inner dot product.
    std::vector<float> qw(static_cast<size_t>(ql) * kAlphaSize);
    for (int i = 0; i < ql; ++i) {
        const float* pq = q.probs.data() + static_cast<size_t>(i) * kAlphaSize;
        float* dst = qw.data() + static_cast<size_t>(i) * kAlphaSize;
        for (int a = 0; a < kAlphaSize; ++a) {
            dst[a] = pq[a] * inv_bg[a];
        }
    }
    (void)use_neff_boost;

    const float g_oe = static_cast<float>(gap_open + gap_ext);
    const float g_e = static_cast<float>(gap_ext);
    constexpr float kNegF = -1e20f;

    std::vector<float> H(ql + 1, 0.0f), E(ql + 1, kNegF);
    std::vector<int> Hq(ql + 1, 0), Ht(ql + 1, 0), Eq(ql + 1, 0), Et(ql + 1, 0);

    // Optional Forward log-sum-exp DP state.
    const float T = static_cast<float>((1.0 / model.gapped_lambda) * forward_temp_mult);
    const float inv_T = 1.0f / T;
    const float log_goe = -g_oe * inv_T;
    const float log_ge = -g_e * inv_T;
    std::vector<float> lM, lE;
    float log_Z = kNegF;
    if (compute_forward) {
        lM.assign(ql + 1, kNegF);
        lE.assign(ql + 1, kNegF);
    }

    float best = 0.0f;
    const bool use_c1 = (comp_mode == 1 && cw > 0.0f);
    for (int j = 0; j < tl; ++j) {
        const float* pt = t.probs.data() + static_cast<size_t>(j) * kAlphaSize;
        const float bt_adj = use_c1 ? (cw * (bias_t[j] - bias_0)) : 0.0f;

        float h_diag = 0.0f;
        int sq_d = 0, st_d = 0;
        float F = kNegF;
        int fq = 0, ft = 0;

        float lm_diag = kNegF, le_diag = kNegF, lf_diag = kNegF;
        float lF = kNegF;

        for (int i = 0; i < ql; ++i) {
            const float* qwi = qw.data() + static_cast<size_t>(i) * kAlphaSize;
            float dot = 0.0f;
            for (int a = 0; a < kAlphaSize; ++a) dot += qwi[a] * pt[a];
            float s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
            if (use_c1) {
                s -= cw * bias_q[i] + bt_adj;
            }

            // Viterbi Gotoh
            float h_up = H[i + 1];
            float e_open = h_up - g_oe;
            float e_ext = E[i + 1] - g_e;
            if (e_ext >= e_open) {
                E[i + 1] = e_ext;
            } else {
                E[i + 1] = e_open;
                Eq[i + 1] = Hq[i + 1];
                Et[i + 1] = Ht[i + 1];
            }
            float f_open = H[i] - g_oe;
            float f_ext = F - g_e;
            if (f_ext >= f_open) {
                F = f_ext;
            } else {
                F = f_open;
                fq = Hq[i];
                ft = Ht[i];
            }

            float h = h_diag + s;
            int sq = sq_d, st = st_d;
            if (h_diag == 0.0f) { sq = i; st = j; }
            if (E[i + 1] > h) { h = E[i + 1]; sq = Eq[i + 1]; st = Et[i + 1]; }
            if (F > h) { h = F; sq = fq; st = ft; }
            if (h <= 0.0f) { h = 0.0f; sq = i + 1; st = j + 1; }

            h_diag = h_up;
            sq_d = Hq[i + 1];
            st_d = Ht[i + 1];
            H[i + 1] = h;
            Hq[i + 1] = sq;
            Ht[i + 1] = st;

            if (h > best) {
                best = h;
                out.q_start = sq;
                out.q_end = i;
                out.t_start = st;
                out.t_end = j;
            }

            if (compute_forward) {
                float lm_up = lM[i + 1];
                float le_up = lE[i + 1];
                float prev_sum = fast_log_add_expf(0.0f, fast_log_add_expf(lm_diag, fast_log_add_expf(le_diag, lf_diag)));
                float lm_cur = s * inv_T + prev_sum;
                float le_cur = fast_log_add_expf(lm_up + log_goe, le_up + log_ge);
                float lf_cur = fast_log_add_expf(fast_log_add_expf(lM[i], lE[i]) + log_goe, lF + log_ge);

                lm_diag = lm_up;
                le_diag = le_up;
                lf_diag = lF;
                lM[i + 1] = lm_cur;
                lE[i + 1] = le_cur;
                lF = lf_cur;
                log_Z = fast_log_add_expf(log_Z, lm_cur);
            }
        }
    }

    // Post-hoc multi-domain-safe aligned-segment compositional bias centering (comp_mode == 2).
    double vscore = static_cast<double>(best);
    if (comp_mode == 2 && comp_w > 0.0 && best > 0.0f && out.q_end >= out.q_start && out.t_end >= out.t_start) {
        std::array<double, kAlphaSize> fq{}, ft{};
        int sq_len = out.q_end - out.q_start + 1;
        int st_len = out.t_end - out.t_start + 1;
        for (int i = out.q_start; i <= out.q_end; ++i) {
            const float* pq = q.probs.data() + static_cast<size_t>(i) * kAlphaSize;
            for (int a = 0; a < kAlphaSize; ++a) fq[a] += pq[a];
        }
        for (int j = out.t_start; j <= out.t_end; ++j) {
            const float* pt = t.probs.data() + static_cast<size_t>(j) * kAlphaSize;
            for (int a = 0; a < kAlphaSize; ++a) ft[a] += pt[a];
        }
        for (int a = 0; a < kAlphaSize; ++a) { fq[a] /= sq_len; ft[a] /= st_len; }
        double s0 = 0.0;
        for (int a = 0; a < kAlphaSize; ++a) s0 += fq[a] * ft[a] * inv_bg[a];
        double per_col_bias = std::log(std::max(1e-12, s0)) * inv_lam;
        if (per_col_bias > 0.0) {
            double aln_len = 0.5 * (sq_len + st_len);
            out.comp_bias = aln_len * per_col_bias;
            vscore = std::max(0.0, vscore - comp_w * out.comp_bias);
        }
    }

    out.viterbi = vscore;
    if (compute_forward && log_Z > -1e15f) {
        // Normalize log partition function by sequence length product so Forward is on comparable scale.
        double norm_log_z = static_cast<double>(log_Z) - std::log(static_cast<double>(ql) * static_cast<double>(tl));
        out.forward = std::max(0.0, static_cast<double>(T) * norm_log_z - (comp_mode == 2 ? comp_w * out.comp_bias : 0.0));
    }
    return out;
}

double forward_local_pssm(const int16_t* pssm, int qlen,
                          const uint8_t* t, int tlen,
                          double gap_open, double gap_ext,
                          double inv_temp) {
    if (qlen <= 0 || tlen <= 0) return 0.0;
    const double log_goe = -(gap_open + gap_ext) * inv_temp;
    const double log_ge = -gap_ext * inv_temp;
    constexpr double kNeg = -1e30;
    std::vector<double> lM(qlen + 1, kNeg), lE(qlen + 1, kNeg);
    double log_Z = kNeg;

    for (int j = 0; j < tlen; ++j) {
        const uint8_t tj = t[j];
        double lm_d = kNeg, le_d = kNeg, lf_d = kNeg;
        double lF = kNeg;
        for (int i = 0; i < qlen; ++i) {
            double s = static_cast<double>(pssm[static_cast<size_t>(i) * kAlphabetTotal + tj]);
            double lm_up = lM[i + 1];
            double le_up = lE[i + 1];
            double prev_sum = log_add_exp(0.0, log_add_exp(lm_d, log_add_exp(le_d, lf_d)));
            double lm_cur = s * inv_temp + prev_sum;
            double le_cur = log_add_exp(lm_up + log_goe, le_up + log_ge);
            double lf_cur = log_add_exp(log_add_exp(lM[i], lE[i]) + log_goe, lF + log_ge);

            lm_d = lm_up;
            le_d = le_up;
            lf_d = lF;
            lM[i + 1] = lm_cur;
            lE[i + 1] = le_cur;
            lF = lf_cur;
            log_Z = log_add_exp(log_Z, lm_cur);
        }
    }
    return (log_Z > -1e20) ? (log_Z / inv_temp) : 0.0;
}

} // namespace cairn
