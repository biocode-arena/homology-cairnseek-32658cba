#include "pp_align.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define CAIRN_PP_X86 1
#endif

namespace cairn {

namespace {

constexpr int kPadAlpha = 24; // 3 x 8 floats for AVX2

inline float fast_logf(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    bits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m = 0.0f;
    std::memcpy(&m, &bits, sizeof(m));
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

inline float dot24_scalar(const float* a, const float* b) {
    float s = 0.0f;
    for (int k = 0; k < kAlphaSize; ++k) s += a[k] * b[k];
    return s;
}

#ifdef CAIRN_PP_X86
__attribute__((target("avx2,fma")))
inline float hsum256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    __m128 s2 = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, sh));
}

__attribute__((target("avx2,fma")))
inline float dot24_avx2(const float* a, const float* b) {
    __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8), acc);
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16), acc);
    return hsum256(acc);
}

__attribute__((target("avx2,fma")))
PPResult pp_align_core_avx2(const Profile& q, const Profile& t,
                            const MatrixModel& model, const PPParams& params,
                            PPWorkspace& ws) {
    PPResult out;
    const int ql = q.len, tl = t.len;
    const float inv_lam = static_cast<float>(1.0 / model.lambda);
    const float sharp = static_cast<float>(params.pp_sharpness);
    const float cw = static_cast<float>(params.comp_w);
    const bool use_c1 = ((params.comp_mode == 1 || params.comp_mode == 3) && cw > 0.0f);
    const bool pos_only = params.pos_only_bias;
    const bool use_ps = params.use_ps_gaps;
    const float ps_floor = static_cast<float>(params.ps_gap_floor);
    const float g_oe_base = static_cast<float>(params.gap_open + params.gap_ext);
    const float g_o_base = static_cast<float>(params.gap_open);
    const float g_e = static_cast<float>(params.gap_ext);
    const bool is_hh = (params.score_type == PPScoreType::HHLogOdds);
    const bool is_comp = (params.score_type == PPScoreType::Compass);

    constexpr float kNegF = -1e20f;
    ws.H.assign(ql + 1, 0.0f);
    ws.E.assign(ql + 1, kNegF);
    const bool need_coords = (params.comp_mode == 2);
    if (need_coords) {
        ws.Hq.assign(ql + 1, 0);
        ws.Ht.assign(ql + 1, 0);
        ws.Eq.assign(ql + 1, 0);
        ws.Et.assign(ql + 1, 0);
    }

    const float T = static_cast<float>((1.0 / model.gapped_lambda) * params.forward_temp_mult);
    const float inv_T = 1.0f / T;
    const float log_goe = -g_oe_base * inv_T;
    const float log_ge = -g_e * inv_T;
    float log_Z = kNegF;
    if (params.compute_forward) {
        ws.lM.assign(ql + 1, kNegF);
        ws.lE.assign(ql + 1, kNegF);
    }

    const float bias_0 = use_c1 ? ws.bias_q[ql] : 0.0f;
    float best = 0.0f;

    // Fast score-only path: for comp_mode=3, only compute exact endpoints + excess local bias later
    // in main.cpp (or pp_align_score wrapper) when raw score is strong enough to matter.
    if (!need_coords && !params.compute_forward && is_hh && !use_ps) {
        float* H = ws.H.data();
        float* E = ws.E.data();
        const float* qw_base = ws.qw.data();
        const float* bq = ws.bias_q.data();
        for (int j = 0; j < tl; ++j) {
            const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
            const float bt = use_c1 ? ws.bias_t[j] : 0.0f;
            float h_diag = 0.0f, F = kNegF;
            for (int i = 0; i < ql; ++i) {
                float dot = dot24_avx2(qw_base + static_cast<size_t>(i) * kPadAlpha, twj);
                float s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
                if (use_c1) {
                    float b = bq[i] + bt - bias_0;
                    if (pos_only && b < 0.0f) b = 0.0f;
                    s -= cw * b;
                }
                float h_up = H[i + 1];
                float e_cur = std::max(h_up - g_oe_base, E[i + 1] - g_e);
                E[i + 1] = e_cur;
                F = std::max(H[i] - g_oe_base, F - g_e);
                float h = h_diag + s;
                if (e_cur > h) h = e_cur;
                if (F > h) h = F;
                if (h < 0.0f) h = 0.0f;
                h_diag = h_up;
                H[i + 1] = h;
                if (h > best) { best = h; out.q_end = i; out.t_end = j; }
            }
        }
        out.viterbi = best;
        return out;
    }

    if (!need_coords && !params.compute_forward && is_hh && use_ps) {
        float* H = ws.H.data();
        float* E = ws.E.data();
        const float* qw_base = ws.qw.data();
        const float* bq = ws.bias_q.data();
        const float* qgo = q.gap_occ.data();
        for (int j = 0; j < tl; ++j) {
            const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
            const float bt = use_c1 ? ws.bias_t[j] : 0.0f;
            const float go_t = ps_floor + (1.0f - ps_floor) * t.gap_occ[j];
            float h_diag = 0.0f, F = kNegF;
            for (int i = 0; i < ql; ++i) {
                float dot = dot24_avx2(qw_base + static_cast<size_t>(i) * kPadAlpha, twj);
                float s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
                if (use_c1) {
                    float b = bq[i] + bt - bias_0;
                    if (pos_only && b < 0.0f) b = 0.0f;
                    s -= cw * b;
                }
                const float g_oe = g_o_base * (0.5f * (ps_floor + (1.0f - ps_floor) * qgo[i] + go_t)) + g_e;
                float h_up = H[i + 1];
                float e_cur = std::max(h_up - g_oe, E[i + 1] - g_e);
                E[i + 1] = e_cur;
                F = std::max(H[i] - g_oe, F - g_e);
                float h = h_diag + s;
                if (e_cur > h) h = e_cur;
                if (F > h) h = F;
                if (h < 0.0f) h = 0.0f;
                h_diag = h_up;
                H[i + 1] = h;
                if (h > best) { best = h; out.q_end = i; out.t_end = j; }
            }
        }
        out.viterbi = best;
        return out;
    }
    for (int j = 0; j < tl; ++j) {
        const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
        const float* tloj = is_comp ? (ws.t_lo.data() + static_cast<size_t>(j) * kPadAlpha) : nullptr;
        const float bt = use_c1 ? ws.bias_t[j] : 0.0f;
        const float go_t = use_ps ? (ps_floor + (1.0f - ps_floor) * t.gap_occ[j]) : 1.0f;

        float h_diag = 0.0f;
        int sq_d = 0, st_d = 0;
        float F = kNegF;
        int fq = 0, ft = 0;

        float lm_d = kNegF, le_d = kNegF, lf_d = kNegF, lF = kNegF;

        for (int i = 0; i < ql; ++i) {
            const float* qwi = ws.qw.data() + static_cast<size_t>(i) * kPadAlpha;
            float s;
            if (is_hh) {
                float dot = dot24_avx2(qwi, twj);
                s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
            } else if (is_comp) {
                const float* qloi = ws.q_lo.data() + static_cast<size_t>(i) * kPadAlpha;
                s = 0.5f * (dot24_avx2(qwi, tloj) + dot24_avx2(twj, qloi)) * inv_lam * sharp;
            } else {
                // FFAS standardized dot product scaled roughly to BLOSUM units
                s = dot24_avx2(qwi, twj) * (inv_lam * 0.5f * sharp);
            }
            if (use_c1) {
                float b = ws.bias_q[i] + bt - bias_0;
                if (pos_only && b < 0.0f) b = 0.0f;
                s -= cw * b;
            }

            const float g_oe = use_ps ? (g_o_base * (0.5f * (ps_floor + (1.0f - ps_floor) * q.gap_occ[i] + go_t)) + g_e) : g_oe_base;

            float h_up = ws.H[i + 1];
            float e_open = h_up - g_oe;
            float e_ext = ws.E[i + 1] - g_e;
            if (e_ext >= e_open) {
                ws.E[i + 1] = e_ext;
            } else {
                ws.E[i + 1] = e_open;
                ws.Eq[i + 1] = ws.Hq[i + 1];
                ws.Et[i + 1] = ws.Ht[i + 1];
            }
            float f_open = ws.H[i] - g_oe;
            float f_ext = F - g_e;
            if (f_ext >= f_open) {
                F = f_ext;
            } else {
                F = f_open;
                fq = ws.Hq[i];
                ft = ws.Ht[i];
            }

            float h = h_diag + s;
            int sq = sq_d, st = st_d;
            if (h_diag == 0.0f) { sq = i; st = j; }
            if (ws.E[i + 1] > h) { h = ws.E[i + 1]; sq = ws.Eq[i + 1]; st = ws.Et[i + 1]; }
            if (F > h) { h = F; sq = fq; st = ft; }
            if (h <= 0.0f) { h = 0.0f; sq = i + 1; st = j + 1; }

            h_diag = h_up;
            sq_d = ws.Hq[i + 1];
            st_d = ws.Ht[i + 1];
            ws.H[i + 1] = h;
            ws.Hq[i + 1] = sq;
            ws.Ht[i + 1] = st;

            if (h > best) {
                best = h;
                out.q_start = sq; out.q_end = i;
                out.t_start = st; out.t_end = j;
            }
            if (params.compute_forward) {
                float lm_up = ws.lM[i + 1], le_up = ws.lE[i + 1];
                float prev_sum = fast_log_add_expf(0.0f, fast_log_add_expf(lm_d, fast_log_add_expf(le_d, lf_d)));
                float lm_cur = s * inv_T + prev_sum;
                float le_cur = fast_log_add_expf(lm_up + log_goe, le_up + log_ge);
                float lf_cur = fast_log_add_expf(fast_log_add_expf(ws.lM[i], ws.lE[i]) + log_goe, lF + log_ge);
                lm_d = lm_up; le_d = le_up; lf_d = lF;
                ws.lM[i + 1] = lm_cur; ws.lE[i + 1] = le_cur; lF = lf_cur;
                log_Z = fast_log_add_expf(log_Z, lm_cur);
            }
        }
    }
    out.viterbi = best;
    if (params.compute_forward && log_Z > -1e15f) {
        double norm_z = static_cast<double>(log_Z) - std::log(static_cast<double>(ql) * static_cast<double>(tl));
        out.forward = std::max(0.0, static_cast<double>(T) * norm_z);
    }
    return out;
}
#endif

void prepare_buffers(const Profile& q, const Profile& t,
                     const MatrixModel& model, const PPParams& params,
                     PPWorkspace& ws) {
    const int ql = q.len, tl = t.len;
    const float inv_lam = static_cast<float>(1.0 / model.lambda);
    float inv_bg[kAlphaSize];
    for (int a = 0; a < kAlphaSize; ++a) inv_bg[a] = static_cast<float>(1.0 / model.bg[a]);

    ws.qw.assign(static_cast<size_t>(ql) * kPadAlpha, 0.0f);
    ws.tw.assign(static_cast<size_t>(tl) * kPadAlpha, 0.0f);

    if (params.score_type == PPScoreType::HHLogOdds) {
        for (int i = 0; i < ql; ++i) {
            const float* pq = q.probs.data() + static_cast<size_t>(i) * kAlphaSize;
            float* dst = ws.qw.data() + static_cast<size_t>(i) * kPadAlpha;
            for (int a = 0; a < kAlphaSize; ++a) dst[a] = pq[a] * inv_bg[a];
        }
        for (int j = 0; j < tl; ++j) {
            const float* pt = t.probs.data() + static_cast<size_t>(j) * kAlphaSize;
            float* dst = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
            for (int a = 0; a < kAlphaSize; ++a) dst[a] = pt[a];
        }
    } else if (params.score_type == PPScoreType::Compass) {
        ws.q_lo.assign(static_cast<size_t>(ql) * kPadAlpha, 0.0f);
        ws.t_lo.assign(static_cast<size_t>(tl) * kPadAlpha, 0.0f);
        for (int i = 0; i < ql; ++i) {
            const float* pq = q.probs.data() + static_cast<size_t>(i) * kAlphaSize;
            const float* lq = q.log_odds.data() + static_cast<size_t>(i) * kAlphaSize;
            float* dw = ws.qw.data() + static_cast<size_t>(i) * kPadAlpha;
            float* dl = ws.q_lo.data() + static_cast<size_t>(i) * kPadAlpha;
            for (int a = 0; a < kAlphaSize; ++a) { dw[a] = pq[a]; dl[a] = lq[a]; }
        }
        for (int j = 0; j < tl; ++j) {
            const float* pt = t.probs.data() + static_cast<size_t>(j) * kAlphaSize;
            const float* lt = t.log_odds.data() + static_cast<size_t>(j) * kAlphaSize;
            float* dw = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
            float* dl = ws.t_lo.data() + static_cast<size_t>(j) * kPadAlpha;
            for (int a = 0; a < kAlphaSize; ++a) { dw[a] = pt[a]; dl[a] = lt[a]; }
        }
    } else {
        // FFAS: (p - bg) / sqrt(bg)
        float inv_sqrt_bg[kAlphaSize];
        for (int a = 0; a < kAlphaSize; ++a) inv_sqrt_bg[a] = 1.0f / std::sqrt(static_cast<float>(model.bg[a]));
        for (int i = 0; i < ql; ++i) {
            const float* pq = q.probs.data() + static_cast<size_t>(i) * kAlphaSize;
            float* dst = ws.qw.data() + static_cast<size_t>(i) * kPadAlpha;
            for (int a = 0; a < kAlphaSize; ++a) dst[a] = (pq[a] - static_cast<float>(model.bg[a])) * inv_sqrt_bg[a];
        }
        for (int j = 0; j < tl; ++j) {
            const float* pt = t.probs.data() + static_cast<size_t>(j) * kAlphaSize;
            float* dst = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
            for (int a = 0; a < kAlphaSize; ++a) dst[a] = (pt[a] - static_cast<float>(model.bg[a])) * inv_sqrt_bg[a];
        }
    }

    if ((params.comp_mode == 1 || params.comp_mode == 3) && params.comp_w > 0.0) {
        ws.bias_q.assign(ql + 1, 0.0f);
        ws.bias_t.assign(tl, 0.0f);
        double s0 = 0.0;
        for (int a = 0; a < kAlphaSize; ++a) s0 += q.avg_prob[a] * t.avg_prob[a] * inv_bg[a];
        ws.bias_q[ql] = static_cast<float>(std::log(std::max(1e-12, s0))) * inv_lam;
        for (int i = 0; i < ql; ++i) {
            const float* pq = q.probs.data() + static_cast<size_t>(i) * kAlphaSize;
            double s = 0.0;
            for (int a = 0; a < kAlphaSize; ++a) s += pq[a] * t.avg_prob[a] * inv_bg[a];
            ws.bias_q[i] = static_cast<float>(std::log(std::max(1e-12, s))) * inv_lam;
        }
        for (int j = 0; j < tl; ++j) {
            const float* pt = t.probs.data() + static_cast<size_t>(j) * kAlphaSize;
            double s = 0.0;
            for (int a = 0; a < kAlphaSize; ++a) s += pt[a] * q.avg_prob[a] * inv_bg[a];
            ws.bias_t[j] = static_cast<float>(std::log(std::max(1e-12, s))) * inv_lam;
        }
    }
}

void apply_comp_mode2(const Profile& q, const Profile& t, const MatrixModel& model,
                      const PPParams& params, PPResult& out) {
    if (out.q_end >= out.q_start && out.t_end >= out.t_start &&
        out.q_end < q.len && out.t_end < t.len) {
        double snq = 0.0, snt = 0.0;
        int lq = out.q_end - out.q_start + 1;
        int lt = out.t_end - out.t_start + 1;
        for (int i = out.q_start; i <= out.q_end; ++i) snq += q.neff[i];
        for (int j = out.t_start; j <= out.t_end; ++j) snt += t.neff[j];
        out.q_neff_aln = snq / lq;
        out.t_neff_aln = snt / lt;
    }
    if ((params.comp_mode != 2 && params.comp_mode != 3) || params.comp_w <= 0.0 || out.viterbi <= 0.0 ||
        out.q_end < out.q_start || out.t_end < out.t_start) return;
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
    for (int a = 0; a < kAlphaSize; ++a) s0 += fq[a] * ft[a] / model.bg[a];
    double per_col = std::log(std::max(1e-12, s0)) / model.lambda;
    if (per_col > 0.0) {
        if (params.comp_mode == 3) {
            // Hybrid multi-domain guard: subtract only the excess positive local-segment bias
            // beyond the global profile centering already subtracted during DP.
            double sg = 0.0;
            for (int a = 0; a < kAlphaSize; ++a) sg += q.avg_prob[a] * t.avg_prob[a] / model.bg[a];
            double global_col = std::max(0.0, std::log(std::max(1e-12, sg)) / model.lambda);
            double excess = std::max(0.0, per_col - global_col);
            if (excess > 0.0) {
                out.comp_bias = 0.5 * (sq_len + st_len) * excess;
                out.viterbi = std::max(0.0, out.viterbi - params.comp_w * out.comp_bias);
                if (params.compute_forward) {
                    out.forward = std::max(0.0, out.forward - params.comp_w * out.comp_bias);
                }
            }
        } else {
            out.comp_bias = 0.5 * (sq_len + st_len) * per_col;
            out.viterbi = std::max(0.0, out.viterbi - params.comp_w * out.comp_bias);
            if (params.compute_forward) {
                out.forward = std::max(0.0, out.forward - params.comp_w * out.comp_bias);
            }
        }
    }
}

} // namespace

bool cpu_has_avx2_fma() {
#ifdef CAIRN_PP_X86
    return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0;
#else
    return false;
#endif
}

PPResult pp_align_score(const Profile& q,
                        const Profile& t,
                        const MatrixModel& model,
                        const PPParams& params,
                        PPWorkspace& ws) {
    PPResult out;
    if (q.len <= 0 || t.len <= 0) return out;
    prepare_buffers(q, t, model, params, ws);

#ifdef CAIRN_PP_X86
    if (params.use_avx2_fma) {
        out = pp_align_core_avx2(q, t, model, params, ws);
        apply_comp_mode2(q, t, model, params, out);
        return out;
    }
#endif

    // Portable scalar fallback
    const int ql = q.len, tl = t.len;
    const float inv_lam = static_cast<float>(1.0 / model.lambda);
    const float sharp = static_cast<float>(params.pp_sharpness);
    const float cw = static_cast<float>(params.comp_w);
    const bool use_c1 = ((params.comp_mode == 1 || params.comp_mode == 3) && cw > 0.0f);
    const bool pos_only = params.pos_only_bias;
    const bool use_ps = params.use_ps_gaps;
    const float ps_floor = static_cast<float>(params.ps_gap_floor);
    const float g_oe_base = static_cast<float>(params.gap_open + params.gap_ext);
    const float g_o_base = static_cast<float>(params.gap_open);
    const float g_e = static_cast<float>(params.gap_ext);
    const bool is_hh = (params.score_type == PPScoreType::HHLogOdds);
    const bool is_comp = (params.score_type == PPScoreType::Compass);

    constexpr float kNegF = -1e20f;
    ws.H.assign(ql + 1, 0.0f);
    ws.E.assign(ql + 1, kNegF);
    const bool need_coords = (params.comp_mode == 2);
    if (need_coords) {
        ws.Hq.assign(ql + 1, 0);
        ws.Ht.assign(ql + 1, 0);
        ws.Eq.assign(ql + 1, 0);
        ws.Et.assign(ql + 1, 0);
    }

    const float T = static_cast<float>((1.0 / model.gapped_lambda) * params.forward_temp_mult);
    const float inv_T = 1.0f / T;
    const float log_goe = -g_oe_base * inv_T;
    const float log_ge = -g_e * inv_T;
    float log_Z = kNegF;
    if (params.compute_forward) {
        ws.lM.assign(ql + 1, kNegF);
        ws.lE.assign(ql + 1, kNegF);
    }

    const float bias_0 = use_c1 ? ws.bias_q[ql] : 0.0f;
    float best = 0.0f;

    // Fast score-only path (no endpoint tracking arrays) for HHLogOdds Viterbi (scalar fallback).
    if (!need_coords && !params.compute_forward && is_hh && !use_ps) {
        float* H = ws.H.data();
        float* E = ws.E.data();
        const float* qw_base = ws.qw.data();
        const float* bq = ws.bias_q.data();
        for (int j = 0; j < tl; ++j) {
            const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
            const float bt = use_c1 ? ws.bias_t[j] : 0.0f;
            float h_diag = 0.0f, F = kNegF;
            for (int i = 0; i < ql; ++i) {
                float dot = dot24_scalar(qw_base + static_cast<size_t>(i) * kPadAlpha, twj);
                float s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
                if (use_c1) {
                    float b = bq[i] + bt - bias_0;
                    if (pos_only && b < 0.0f) b = 0.0f;
                    s -= cw * b;
                }
                float h_up = H[i + 1];
                float e_cur = std::max(h_up - g_oe_base, E[i + 1] - g_e);
                E[i + 1] = e_cur;
                F = std::max(H[i] - g_oe_base, F - g_e);
                float h = h_diag + s;
                if (e_cur > h) h = e_cur;
                if (F > h) h = F;
                if (h < 0.0f) h = 0.0f;
                h_diag = h_up;
                H[i + 1] = h;
                if (h > best) { best = h; out.q_end = i; out.t_end = j; }
            }
        }
        out.viterbi = best;
        return out;
    }

    if (!need_coords && !params.compute_forward && is_hh && use_ps) {
        float* H = ws.H.data();
        float* E = ws.E.data();
        const float* qw_base = ws.qw.data();
        const float* bq = ws.bias_q.data();
        const float* qgo = q.gap_occ.data();
        for (int j = 0; j < tl; ++j) {
            const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
            const float bt = use_c1 ? ws.bias_t[j] : 0.0f;
            const float go_t = ps_floor + (1.0f - ps_floor) * t.gap_occ[j];
            float h_diag = 0.0f, F = kNegF;
            for (int i = 0; i < ql; ++i) {
                float dot = dot24_scalar(qw_base + static_cast<size_t>(i) * kPadAlpha, twj);
                float s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
                if (use_c1) {
                    float b = bq[i] + bt - bias_0;
                    if (pos_only && b < 0.0f) b = 0.0f;
                    s -= cw * b;
                }
                const float g_oe = g_o_base * (0.5f * (ps_floor + (1.0f - ps_floor) * qgo[i] + go_t)) + g_e;
                float h_up = H[i + 1];
                float e_cur = std::max(h_up - g_oe, E[i + 1] - g_e);
                E[i + 1] = e_cur;
                F = std::max(H[i] - g_oe, F - g_e);
                float h = h_diag + s;
                if (e_cur > h) h = e_cur;
                if (F > h) h = F;
                if (h < 0.0f) h = 0.0f;
                h_diag = h_up;
                H[i + 1] = h;
                if (h > best) { best = h; out.q_end = i; out.t_end = j; }
            }
        }
        out.viterbi = best;
        return out;
    }
    for (int j = 0; j < tl; ++j) {
        const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
        const float* tloj = is_comp ? (ws.t_lo.data() + static_cast<size_t>(j) * kPadAlpha) : nullptr;
        const float bt = use_c1 ? ws.bias_t[j] : 0.0f;
        const float go_t = use_ps ? (ps_floor + (1.0f - ps_floor) * t.gap_occ[j]) : 1.0f;

        float h_diag = 0.0f;
        int sq_d = 0, st_d = 0;
        float F = kNegF;
        int fq = 0, ft = 0;
        float lm_d = kNegF, le_d = kNegF, lf_d = kNegF, lF = kNegF;

        for (int i = 0; i < ql; ++i) {
            const float* qwi = ws.qw.data() + static_cast<size_t>(i) * kPadAlpha;
            float s;
            if (is_hh) {
                float dot = dot24_scalar(qwi, twj);
                s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
            } else if (is_comp) {
                const float* qloi = ws.q_lo.data() + static_cast<size_t>(i) * kPadAlpha;
                s = 0.5f * (dot24_scalar(qwi, tloj) + dot24_scalar(twj, qloi)) * inv_lam * sharp;
            } else {
                s = dot24_scalar(qwi, twj) * (inv_lam * 0.5f * sharp);
            }
            if (use_c1) {
                float b = ws.bias_q[i] + bt - bias_0;
                if (pos_only && b < 0.0f) b = 0.0f;
                s -= cw * b;
            }

            const float g_oe = use_ps ? (g_o_base * (0.5f * (ps_floor + (1.0f - ps_floor) * q.gap_occ[i] + go_t)) + g_e) : g_oe_base;
            float h_up = ws.H[i + 1];
            float e_open = h_up - g_oe;
            float e_ext = ws.E[i + 1] - g_e;
            if (e_ext >= e_open) ws.E[i + 1] = e_ext;
            else { ws.E[i + 1] = e_open; ws.Eq[i + 1] = ws.Hq[i + 1]; ws.Et[i + 1] = ws.Ht[i + 1]; }
            float f_open = ws.H[i] - g_oe;
            float f_ext = F - g_e;
            if (f_ext >= f_open) F = f_ext;
            else { F = f_open; fq = ws.Hq[i]; ft = ws.Ht[i]; }

            float h = h_diag + s;
            int sq = sq_d, st = st_d;
            if (h_diag == 0.0f) { sq = i; st = j; }
            if (ws.E[i + 1] > h) { h = ws.E[i + 1]; sq = ws.Eq[i + 1]; st = ws.Et[i + 1]; }
            if (F > h) { h = F; sq = fq; st = ft; }
            if (h <= 0.0f) { h = 0.0f; sq = i + 1; st = j + 1; }

            h_diag = h_up; sq_d = ws.Hq[i + 1]; st_d = ws.Ht[i + 1];
            ws.H[i + 1] = h; ws.Hq[i + 1] = sq; ws.Ht[i + 1] = st;
            if (h > best) {
                best = h;
                out.q_start = sq; out.q_end = i;
                out.t_start = st; out.t_end = j;
            }
            if (params.compute_forward) {
                float lm_up = ws.lM[i + 1], le_up = ws.lE[i + 1];
                float prev_sum = fast_log_add_expf(0.0f, fast_log_add_expf(lm_d, fast_log_add_expf(le_d, lf_d)));
                float lm_cur = s * inv_T + prev_sum;
                float le_cur = fast_log_add_expf(lm_up + log_goe, le_up + log_ge);
                float lf_cur = fast_log_add_expf(fast_log_add_expf(ws.lM[i], ws.lE[i]) + log_goe, lF + log_ge);
                lm_d = lm_up; le_d = le_up; lf_d = lF;
                ws.lM[i + 1] = lm_cur; ws.lE[i + 1] = le_cur; lF = lf_cur;
                log_Z = fast_log_add_expf(log_Z, lm_cur);
            }
        }
    }
    out.viterbi = best;
    if (params.compute_forward && log_Z > -1e15f) {
        double norm_z = static_cast<double>(log_Z) - std::log(static_cast<double>(ql) * static_cast<double>(tl));
        out.forward = std::max(0.0, static_cast<double>(T) * norm_z);
    }
    apply_comp_mode2(q, t, model, params, out);
    return out;
}

PPResult pp_align_trace(const Profile& q,
                        const Profile& t,
                        const MatrixModel& model,
                        const PPParams& params,
                        PPWorkspace& ws,
                        std::vector<int>& q_to_t) {
    q_to_t.assign(q.len, -1);
    PPParams no_fwd = params;
    no_fwd.compute_forward = false;
    PPResult res = pp_align_score(q, t, model, no_fwd, ws);
    if (res.viterbi <= 0.0) return res;
    // Ensure start/end coordinates exist (fast score-only path only records q_end/t_end).
    if (params.comp_mode != 2 && params.comp_mode != 3) {
        const int ql = q.len;
        const float inv_lam = static_cast<float>(1.0 / model.lambda);
        const float sharp = static_cast<float>(params.pp_sharpness);
        const float cw = static_cast<float>(params.comp_w);
        const bool use_c1 = ((params.comp_mode == 1 || params.comp_mode == 3) && cw > 0.0f);
        const bool pos_only = params.pos_only_bias;
        const bool use_ps = params.use_ps_gaps;
        const float ps_floor = static_cast<float>(params.ps_gap_floor);
        const float g_oe_base = static_cast<float>(params.gap_open + params.gap_ext);
        const float g_o_base = static_cast<float>(params.gap_open);
        const float g_e = static_cast<float>(params.gap_ext);
        const float bias_0 = use_c1 ? ws.bias_q[ql] : 0.0f;
        const bool is_hh = (params.score_type == PPScoreType::HHLogOdds);
        const bool is_comp = (params.score_type == PPScoreType::Compass);
        constexpr float kNegF = -1e20f;
        // Traceback only up to (res.q_end, res.t_end) — faster than full matrix!
        const int max_q = res.q_end + 1;
        const int max_t = res.t_end + 1;
        const size_t stride = static_cast<size_t>(max_q + 1);
        ws.bt.assign(static_cast<size_t>(max_t + 1) * stride, 0);
        ws.H.assign(max_q + 1, 0.0f);
        ws.E.assign(max_q + 1, kNegF);
        for (int j = 0; j < max_t; ++j) {
            const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
            const float* tloj = is_comp ? (ws.t_lo.data() + static_cast<size_t>(j) * kPadAlpha) : nullptr;
            const float bt = use_c1 ? ws.bias_t[j] : 0.0f;
            const float go_t = use_ps ? (ps_floor + (1.0f - ps_floor) * t.gap_occ[j]) : 1.0f;
            uint8_t* bt_row = ws.bt.data() + static_cast<size_t>(j + 1) * stride;
            float h_diag = 0.0f, F = kNegF;
            for (int i = 0; i < max_q; ++i) {
                const float* qwi = ws.qw.data() + static_cast<size_t>(i) * kPadAlpha;
                float s;
                if (is_hh) {
                    float dot = dot24_scalar(qwi, twj);
                    s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
                } else if (is_comp) {
                    const float* qloi = ws.q_lo.data() + static_cast<size_t>(i) * kPadAlpha;
                    s = 0.5f * (dot24_scalar(qwi, tloj) + dot24_scalar(twj, qloi)) * inv_lam * sharp;
                } else {
                    s = dot24_scalar(qwi, twj) * (inv_lam * 0.5f * sharp);
                }
                if (use_c1) {
                    float b = ws.bias_q[i] + bt - bias_0;
                    if (pos_only && b < 0.0f) b = 0.0f;
                    s -= cw * b;
                }
                const float g_oe = use_ps ? (g_o_base * (0.5f * (ps_floor + (1.0f - ps_floor) * q.gap_occ[i] + go_t)) + g_e) : g_oe_base;
                uint8_t code = 0;
                float h_up = ws.H[i + 1];
                float e_open = h_up - g_oe, e_ext = ws.E[i + 1] - g_e;
                float e_cur = (e_ext >= e_open) ? (code |= 4u, e_ext) : e_open;
                ws.E[i + 1] = e_cur;
                float f_open = ws.H[i] - g_oe, f_ext = F - g_e;
                F = (f_ext >= f_open) ? (code |= 8u, f_ext) : f_open;
                float h = h_diag + s;
                uint8_t msrc = 1u;
                if (e_cur > h) { h = e_cur; msrc = 2u; }
                if (F > h) { h = F; msrc = 3u; }
                if (h <= 0.0f) { h = 0.0f; msrc = 0u; }
                bt_row[i + 1] = static_cast<uint8_t>(code | msrc);
                h_diag = h_up;
                ws.H[i + 1] = h;
            }
        }
        int ii = max_q, jj = max_t, state = 0;
        res.q_start = max_q - 1; res.t_start = max_t - 1;
        while (ii > 0 && jj > 0) {
            uint8_t code = ws.bt[static_cast<size_t>(jj) * stride + ii];
            if (state == 0) {
                uint8_t msrc = code & 3u;
                if (msrc == 0) break;
                if (msrc == 1) {
                    q_to_t[ii - 1] = jj - 1;
                    res.q_start = ii - 1; res.t_start = jj - 1;
                    --ii; --jj;
                } else if (msrc == 2) state = 1;
                else state = 2;
            } else if (state == 1) {
                if ((code & 4u) == 0) state = 0;
                --jj;
            } else {
                if ((code & 8u) == 0) state = 0;
                --ii;
            }
        }
        // Multi-domain bridge trimming: remove any aligned sub-region whose surrounding
        // local window has non-positive average substitution score (prevents alignment
        // bleeding across inter-domain linkers into unrelated partner domains).
        if (res.q_end >= res.q_start && res.t_end >= res.t_start) {
            std::vector<float> col_sc(q_to_t.size(), 0.0f);
            std::vector<uint8_t> aligned(q_to_t.size(), 0);
            int prev_j = -1;
            for (int i = res.q_start; i <= res.q_end; ++i) {
                int j = q_to_t[i];
                if (j < 0) {
                    col_sc[i] = -g_e;
                    continue;
                }
                const float* qwi = ws.qw.data() + static_cast<size_t>(i) * kPadAlpha;
                const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
                float s = 0.0f;
                if (is_hh) {
                    float dot = dot24_scalar(qwi, twj);
                    s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
                } else if (is_comp) {
                    const float* qloi = ws.q_lo.data() + static_cast<size_t>(i) * kPadAlpha;
                    const float* tloj = ws.t_lo.data() + static_cast<size_t>(j) * kPadAlpha;
                    s = 0.5f * (dot24_scalar(qwi, tloj) + dot24_scalar(twj, qloi)) * inv_lam * sharp;
                } else {
                    s = dot24_scalar(qwi, twj) * (inv_lam * 0.5f * sharp);
                }
                if (use_c1) {
                    float b = ws.bias_q[i] + ws.bias_t[j] - bias_0;
                    if (pos_only && b < 0.0f) b = 0.0f;
                    s -= cw * b;
                }
                if (prev_j >= 0 && j > prev_j + 1) {
                    // Charge target-gap penalty to the re-entry column for bridge detection.
                    s -= std::min(15.0f, g_o_base + g_e * static_cast<float>(j - prev_j - 1));
                }
                col_sc[i] = s;
                aligned[i] = 1;
                prev_j = j;
            }
            // Compute prefix sums of col_sc over [res.q_start..res.q_end] and keep only positions
            // covered by at least one 19-column window with positive mean score (> 0.15).
            constexpr int kWinHalf = 9;
            const int len_span = res.q_end - res.q_start + 1;
            std::vector<float> pref(len_span + 1, 0.0f);
            for (int k = 0; k < len_span; ++k) pref[k + 1] = pref[k] + col_sc[res.q_start + k];
            const int w = std::min(len_span, 2 * kWinHalf + 1);
            if (w >= 8) {
                std::vector<int> good_diff(len_span + 1, 0);
                for (int s_idx = 0; s_idx + w <= len_span; ++s_idx) {
                    float avg = (pref[s_idx + w] - pref[s_idx]) / static_cast<float>(w);
                    if (avg > 0.15f) {
                        good_diff[s_idx] += 1;
                        good_diff[s_idx + w] -= 1;
                    }
                }
                int active = 0;
                for (int k = 0; k < len_span; ++k) {
                    active += good_diff[k];
                    if (active <= 0 && aligned[res.q_start + k]) {
                        q_to_t[res.q_start + k] = -1;
                    }
                }
            }
            // Also populate aligned-segment stats and hybrid excess bias!
            apply_comp_mode2(q, t, model, params, res);
        }
        return res;
    }
    if (res.q_end < res.q_start || res.t_end < res.t_start) return res;

    // prepare_buffers was already called by pp_align_score.
    const int sub_q = res.q_end - res.q_start + 1;
    const int sub_t = res.t_end - res.t_start + 1;
    const size_t stride = static_cast<size_t>(sub_q + 1);
    ws.bt.assign(static_cast<size_t>(sub_t + 1) * stride, 0);
    ws.H.assign(sub_q + 1, 0.0f);
    constexpr float kNegF = -1e20f;
    ws.E.assign(sub_q + 1, kNegF);

    const float inv_lam = static_cast<float>(1.0 / model.lambda);
    const float sharp = static_cast<float>(params.pp_sharpness);
    const float cw = static_cast<float>(params.comp_w);
    const bool use_c1 = ((params.comp_mode == 1 || params.comp_mode == 3) && cw > 0.0f);
    const bool pos_only = params.pos_only_bias;
    const bool use_ps = params.use_ps_gaps;
    const float ps_floor = static_cast<float>(params.ps_gap_floor);
    const float g_oe_base = static_cast<float>(params.gap_open + params.gap_ext);
    const float g_o_base = static_cast<float>(params.gap_open);
    const float g_e = static_cast<float>(params.gap_ext);
    const float bias_0 = use_c1 ? ws.bias_q[q.len] : 0.0f;
    const bool is_hh = (params.score_type == PPScoreType::HHLogOdds);
    const bool is_comp = (params.score_type == PPScoreType::Compass);

    for (int jj = 0; jj < sub_t; ++jj) {
        const int j = res.t_start + jj;
        const float* twj = ws.tw.data() + static_cast<size_t>(j) * kPadAlpha;
        const float* tloj = is_comp ? (ws.t_lo.data() + static_cast<size_t>(j) * kPadAlpha) : nullptr;
        const float bt = use_c1 ? ws.bias_t[j] : 0.0f;
        const float go_t = use_ps ? (ps_floor + (1.0f - ps_floor) * t.gap_occ[j]) : 1.0f;
        uint8_t* bt_row = ws.bt.data() + static_cast<size_t>(jj + 1) * stride;
        float h_diag = 0.0f, F = kNegF;
        for (int ii = 0; ii < sub_q; ++ii) {
            const int i = res.q_start + ii;
            const float* qwi = ws.qw.data() + static_cast<size_t>(i) * kPadAlpha;
            float s;
            if (is_hh) {
                float dot = dot24_scalar(qwi, twj);
                s = sharp * fast_logf(dot > 1e-12f ? dot : 1e-12f) * inv_lam;
            } else if (is_comp) {
                const float* qloi = ws.q_lo.data() + static_cast<size_t>(i) * kPadAlpha;
                s = 0.5f * (dot24_scalar(qwi, tloj) + dot24_scalar(twj, qloi)) * inv_lam * sharp;
            } else {
                s = dot24_scalar(qwi, twj) * (inv_lam * 0.5f * sharp);
            }
            if (use_c1) {
                float b = ws.bias_q[i] + bt - bias_0;
                if (pos_only && b < 0.0f) b = 0.0f;
                s -= cw * b;
            }
            const float g_oe = use_ps ? (g_o_base * (0.5f * (ps_floor + (1.0f - ps_floor) * q.gap_occ[i] + go_t)) + g_e) : g_oe_base;
            uint8_t code = 0;
            float h_up = ws.H[ii + 1];
            float e_open = h_up - g_oe, e_ext = ws.E[ii + 1] - g_e;
            float e_cur;
            if (e_ext >= e_open) { e_cur = e_ext; code |= 4u; }
            else { e_cur = e_open; }
            ws.E[ii + 1] = e_cur;
            float f_open = ws.H[ii] - g_oe, f_ext = F - g_e;
            if (f_ext >= f_open) { F = f_ext; code |= 8u; }
            else { F = f_open; }
            float h = h_diag + s;
            uint8_t msrc = 1u;
            if (e_cur > h) { h = e_cur; msrc = 2u; }
            if (F > h) { h = F; msrc = 3u; }
            if (h <= 0.0f) { h = 0.0f; msrc = 0u; }
            bt_row[ii + 1] = static_cast<uint8_t>(code | msrc);
            h_diag = h_up;
            ws.H[ii + 1] = h;
        }
    }

    int ii = sub_q, jj = sub_t, state = 0;
    while (ii > 0 && jj > 0) {
        uint8_t code = ws.bt[static_cast<size_t>(jj) * stride + ii];
        if (state == 0) {
            uint8_t msrc = code & 3u;
            if (msrc == 0) break;
            if (msrc == 1) { q_to_t[res.q_start + ii - 1] = res.t_start + jj - 1; --ii; --jj; }
            else if (msrc == 2) state = 1;
            else state = 2;
        } else if (state == 1) {
            if ((code & 4u) == 0) state = 0;
            --jj;
        } else {
            if ((code & 8u) == 0) state = 0;
            --ii;
        }
    }
    return res;
}

std::vector<uint8_t> profile_consensus(const Profile& p, const MatrixModel& model) {
    (void)model;
    std::vector<uint8_t> cons(p.len, kUnknownAA);
    for (int i = 0; i < p.len; ++i) {
        const float* lo = p.log_odds.data() + static_cast<size_t>(i) * kAlphaSize;
        int best_a = 0;
        float best_v = lo[0];
        for (int a = 1; a < kAlphaSize; ++a) {
            if (lo[a] > best_v) { best_v = lo[a]; best_a = a; }
        }
        cons[i] = static_cast<uint8_t>(best_a);
    }
    return cons;
}

} // namespace cairn
