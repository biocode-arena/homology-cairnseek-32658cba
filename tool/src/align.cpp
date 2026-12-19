#include "align.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define CAIRN_X86_64 1
#endif

namespace cairn {

namespace {

constexpr int32_t kNegInf32 = -100000000;
constexpr int16_t kSatThreshold = 30000;

int16_t* align32_ptr(std::vector<int16_t>& buf, size_t n_elems) {
    buf.resize(n_elems + 16);
    uintptr_t addr = reinterpret_cast<uintptr_t>(buf.data());
    uintptr_t aligned = (addr + 31u) & ~uintptr_t(31u);
    return reinterpret_cast<int16_t*>(aligned);
}

#ifdef CAIRN_X86_64
__attribute__((target("avx2")))
inline __m256i shift_left_1_epi16(__m256i v) {
    __m256i carry = _mm256_permute2x128_si256(v, v, 0x08);
    return _mm256_alignr_epi8(v, carry, 14);
}

__attribute__((target("avx2")))
int32_t sw_striped16_avx2(const StripedProfile16& prof,
                          const uint8_t* t, int tlen,
                          const GapParams& gap,
                          AlignWorkspace& ws) {
    const int seg_len = prof.seg_len;
    ws.ensure_striped(seg_len);

    __m256i* pvHLoad = reinterpret_cast<__m256i*>(ws.vHLoad);
    __m256i* pvHStore = reinterpret_cast<__m256i*>(ws.vHStore);
    __m256i* pvE = reinterpret_cast<__m256i*>(ws.vE);

    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapOE = _mm256_set1_epi16(static_cast<int16_t>(gap.open + gap.extend));
    const __m256i vGapE = _mm256_set1_epi16(static_cast<int16_t>(gap.extend));
    __m256i vMaxScore = vZero;

    for (int i = 0; i < seg_len; ++i) {
        _mm256_store_si256(pvHStore + i, vZero);
        _mm256_store_si256(pvE + i, vZero);
    }

    const int16_t* prof_base = prof.data;
    const int prof_stride = seg_len * 16;

    for (int j = 0; j < tlen; ++j) {
        std::swap(pvHLoad, pvHStore);
        const __m256i* pvP = reinterpret_cast<const __m256i*>(prof_base + static_cast<size_t>(t[j]) * prof_stride);

        __m256i vF = vZero;
        __m256i vH = _mm256_load_si256(pvHLoad + seg_len - 1);
        vH = shift_left_1_epi16(vH);

        for (int i = 0; i < seg_len; ++i) {
            vH = _mm256_adds_epi16(vH, _mm256_load_si256(pvP + i));
            vH = _mm256_max_epi16(vH, vZero);

            __m256i vEcur = _mm256_load_si256(pvE + i);
            vH = _mm256_max_epi16(vH, vEcur);
            vH = _mm256_max_epi16(vH, vF);
            vMaxScore = _mm256_max_epi16(vMaxScore, vH);

            _mm256_store_si256(pvHStore + i, vH);

            __m256i vHopen = _mm256_subs_epu16(vH, vGapOE);
            vEcur = _mm256_subs_epu16(vEcur, vGapE);
            vEcur = _mm256_max_epi16(vEcur, vHopen);
            _mm256_store_si256(pvE + i, vEcur);

            vF = _mm256_subs_epu16(vF, vGapE);
            vF = _mm256_max_epi16(vF, vHopen);

            vH = _mm256_load_si256(pvHLoad + i);
        }

        // Lazy-F loop
        for (int k = 0; k < 16; ++k) {
            vF = shift_left_1_epi16(vF);
            bool stopped = false;
            for (int i = 0; i < seg_len; ++i) {
                __m256i vHcur = _mm256_load_si256(pvHStore + i);
                __m256i vHopen = _mm256_subs_epu16(vHcur, vGapOE);
                __m256i vCmp = _mm256_cmpgt_epi16(vF, vHopen);
                if (_mm256_testz_si256(vCmp, vCmp)) {
                    stopped = true;
                    break;
                }
                vHcur = _mm256_max_epi16(vHcur, vF);
                vMaxScore = _mm256_max_epi16(vMaxScore, vHcur);
                _mm256_store_si256(pvHStore + i, vHcur);
                // Keep pvE exact if the wrapped F-gap raised H enough to open a better E-gap.
                __m256i vFopen = _mm256_subs_epu16(vF, vGapOE);
                __m256i vEcur = _mm256_load_si256(pvE + i);
                _mm256_store_si256(pvE + i, _mm256_max_epi16(vEcur, vFopen));
                vF = _mm256_subs_epu16(vF, vGapE);
            }
            if (stopped) break;
        }
    }

    int16_t tmp[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), vMaxScore);
    int16_t best = 0;
    for (int k = 0; k < 16; ++k) {
        if (tmp[k] > best) best = tmp[k];
    }
    if (best >= kSatThreshold) {
        return std::numeric_limits<int32_t>::max();
    }
    return best;
}
#endif

} // namespace

bool cpu_has_avx2() {
#ifdef CAIRN_X86_64
    return __builtin_cpu_supports("avx2") != 0;
#else
    return false;
#endif
}

void StripedProfile16::allocate(int qlen_, int alpha_) {
    qlen = qlen_;
    alpha = alpha_;
    seg_len = (qlen + 15) / 16;
    if (seg_len < 1) seg_len = 1;
    data = align32_ptr(data_raw, static_cast<size_t>(alpha) * seg_len * 16);
}

void AlignWorkspace::ensure_striped(int seg_len) {
    if (seg_len > seg_cap) {
        seg_cap = seg_len;
        int16_t* base = align32_ptr(v_raw, static_cast<size_t>(3) * seg_cap * 16);
        vHLoad = base;
        vHStore = base + static_cast<size_t>(seg_cap) * 16;
        vE = base + static_cast<size_t>(2) * seg_cap * 16;
    }
}

void build_striped_profile_seq(const uint8_t* q, int qlen,
                               const SubMatrix& mat,
                               int scale,
                               StripedProfile16& prof) {
    prof.allocate(qlen, kAlphabetTotal);
    const int seg_len = prof.seg_len;
    const int16_t pad_val = static_cast<int16_t>(-100 * scale);
    for (int a = 0; a < kAlphabetTotal; ++a) {
        int16_t* dst = prof.data + static_cast<size_t>(a) * seg_len * 16;
        for (int i = 0; i < seg_len; ++i) {
            int pos = i;
            for (int lane = 0; lane < 16; ++lane) {
                if (pos < qlen) {
                    dst[i * 16 + lane] = static_cast<int16_t>(mat.s[q[pos]][a] * scale);
                } else {
                    dst[i * 16 + lane] = pad_val;
                }
                pos += seg_len;
            }
        }
    }
}

void build_striped_profile_pssm(const int16_t* pssm, int qlen,
                                StripedProfile16& prof) {
    prof.allocate(qlen, kAlphabetTotal);
    const int seg_len = prof.seg_len;
    const int16_t pad_val = -2000;
    for (int a = 0; a < kAlphabetTotal; ++a) {
        int16_t* dst = prof.data + static_cast<size_t>(a) * seg_len * 16;
        for (int i = 0; i < seg_len; ++i) {
            int pos = i;
            for (int lane = 0; lane < 16; ++lane) {
                if (pos < qlen) {
                    dst[i * 16 + lane] = pssm[static_cast<size_t>(pos) * kAlphabetTotal + a];
                } else {
                    dst[i * 16 + lane] = pad_val;
                }
                pos += seg_len;
            }
        }
    }
}

int32_t sw_local_score(const uint8_t* q, int qlen,
                       const uint8_t* t, int tlen,
                       const SubMatrix& mat,
                       const GapParams& gap,
                       AlignWorkspace& ws) {
    if (qlen <= 0 || tlen <= 0) return 0;

    const int32_t g_open_ext = gap.open + gap.extend;
    const int32_t g_ext = gap.extend;

    if (static_cast<int>(ws.H.size()) < qlen + 1) {
        ws.H.resize(qlen + 1);
        ws.E.resize(qlen + 1);
    }
    int32_t* H = ws.H.data();
    int32_t* E = ws.E.data();
    for (int i = 0; i <= qlen; ++i) {
        H[i] = 0;
        E[i] = kNegInf32;
    }

    int32_t best = 0;
    for (int j = 0; j < tlen; ++j) {
        const uint8_t tj = t[j];
        int32_t h_diag = 0;
        int32_t F = kNegInf32;
        for (int i = 0; i < qlen; ++i) {
            const int32_t h_up = H[i + 1];
            const int32_t e_open = h_up - g_open_ext;
            const int32_t e_ext = E[i + 1] - g_ext;
            const int32_t e_cur = (e_open > e_ext) ? e_open : e_ext;
            E[i + 1] = e_cur;

            const int32_t h_left = H[i];
            const int32_t f_open = h_left - g_open_ext;
            const int32_t f_ext = F - g_ext;
            F = (f_open > f_ext) ? f_open : f_ext;

            int32_t h = h_diag + mat.s[q[i]][tj];
            if (e_cur > h) h = e_cur;
            if (F > h) h = F;
            if (h < 0) h = 0;

            h_diag = h_up;
            H[i + 1] = h;
            if (h > best) best = h;
        }
    }
    return best;
}

int32_t sw_local_pssm_scalar(const int16_t* pssm, int qlen,
                             const uint8_t* t, int tlen,
                             const GapParams& gap,
                             AlignWorkspace& ws) {
    if (qlen <= 0 || tlen <= 0) return 0;

    const int32_t g_open_ext = gap.open + gap.extend;
    const int32_t g_ext = gap.extend;

    if (static_cast<int>(ws.H.size()) < qlen + 1) {
        ws.H.resize(qlen + 1);
        ws.E.resize(qlen + 1);
    }
    int32_t* H = ws.H.data();
    int32_t* E = ws.E.data();
    for (int i = 0; i <= qlen; ++i) {
        H[i] = 0;
        E[i] = kNegInf32;
    }

    int32_t best = 0;
    for (int j = 0; j < tlen; ++j) {
        const uint8_t tj = t[j];
        int32_t h_diag = 0;
        int32_t F = kNegInf32;
        for (int i = 0; i < qlen; ++i) {
            const int32_t h_up = H[i + 1];
            const int32_t e_open = h_up - g_open_ext;
            const int32_t e_ext = E[i + 1] - g_ext;
            const int32_t e_cur = (e_open > e_ext) ? e_open : e_ext;
            E[i + 1] = e_cur;

            const int32_t h_left = H[i];
            const int32_t f_open = h_left - g_open_ext;
            const int32_t f_ext = F - g_ext;
            F = (f_open > f_ext) ? f_open : f_ext;

            int32_t h = h_diag + static_cast<int32_t>(pssm[static_cast<size_t>(i) * kAlphabetTotal + tj]);
            if (e_cur > h) h = e_cur;
            if (F > h) h = F;
            if (h < 0) h = 0;

            h_diag = h_up;
            H[i + 1] = h;
            if (h > best) best = h;
        }
    }
    return best;
}

int32_t sw_local_striped16(const StripedProfile16& prof,
                           const uint8_t* t, int tlen,
                           const GapParams& gap,
                           AlignWorkspace& ws,
                           bool use_avx2) {
    if (prof.qlen <= 0 || tlen <= 0) return 0;
#ifdef CAIRN_X86_64
    if (use_avx2) {
        return sw_striped16_avx2(prof, t, tlen, gap, ws);
    }
#else
    (void)use_avx2;
#endif
    // Scalar fallback using striped profile layout.
    const int qlen = prof.qlen;
    const int seg_len = prof.seg_len;
    const int32_t g_open_ext = gap.open + gap.extend;
    const int32_t g_ext = gap.extend;
    if (static_cast<int>(ws.H.size()) < qlen + 1) {
        ws.H.resize(qlen + 1);
        ws.E.resize(qlen + 1);
    }
    int32_t* H = ws.H.data();
    int32_t* E = ws.E.data();
    for (int i = 0; i <= qlen; ++i) {
        H[i] = 0;
        E[i] = kNegInf32;
    }
    int32_t best = 0;
    for (int j = 0; j < tlen; ++j) {
        const int16_t* p = prof.data + static_cast<size_t>(t[j]) * seg_len * 16;
        int32_t h_diag = 0;
        int32_t F = kNegInf32;
        for (int i = 0; i < qlen; ++i) {
            int lane = i / seg_len;
            int s = i % seg_len;
            const int32_t h_up = H[i + 1];
            const int32_t e_cur = std::max(h_up - g_open_ext, E[i + 1] - g_ext);
            E[i + 1] = e_cur;
            F = std::max(H[i] - g_open_ext, F - g_ext);
            int32_t h = h_diag + p[s * 16 + lane];
            if (e_cur > h) h = e_cur;
            if (F > h) h = F;
            if (h < 0) h = 0;
            h_diag = h_up;
            H[i + 1] = h;
            if (h > best) best = h;
        }
    }
    return best;
}

AlignResult sw_local_pssm_endpoints(const int16_t* pssm, int qlen,
                                    const uint8_t* t, int tlen,
                                    const GapParams& gap) {
    AlignResult res;
    if (qlen <= 0 || tlen <= 0) return res;
    const int32_t g_open_ext = gap.open + gap.extend;
    const int32_t g_ext = gap.extend;

    std::vector<int32_t> H(qlen + 1, 0), E(qlen + 1, kNegInf32);
    std::vector<int32_t> Hq(qlen + 1, 0), Ht(qlen + 1, 0);
    std::vector<int32_t> Eq(qlen + 1, 0), Et(qlen + 1, 0);

    for (int j = 0; j < tlen; ++j) {
        const uint8_t tj = t[j];
        int32_t h_diag = 0, sq_diag = 0, st_diag = 0;
        int32_t F = kNegInf32, fq = 0, ft = 0;
        for (int i = 0; i < qlen; ++i) {
            const int32_t h_up = H[i + 1];
            const int32_t e_open = h_up - g_open_ext;
            const int32_t e_ext = E[i + 1] - g_ext;
            if (e_ext >= e_open) {
                E[i + 1] = e_ext;
            } else {
                E[i + 1] = e_open;
                Eq[i + 1] = Hq[i + 1];
                Et[i + 1] = Ht[i + 1];
            }

            const int32_t f_open = H[i] - g_open_ext;
            const int32_t f_ext = F - g_ext;
            if (f_ext >= f_open) {
                F = f_ext;
            } else {
                F = f_open;
                fq = Hq[i];
                ft = Ht[i];
            }

            int32_t h = h_diag + static_cast<int32_t>(pssm[static_cast<size_t>(i) * kAlphabetTotal + tj]);
            int32_t sq = sq_diag;
            int32_t st = st_diag;
            if (h_diag == 0) {
                sq = i;
                st = j;
            }
            if (E[i + 1] > h) {
                h = E[i + 1];
                sq = Eq[i + 1];
                st = Et[i + 1];
            }
            if (F > h) {
                h = F;
                sq = fq;
                st = ft;
            }
            if (h <= 0) {
                h = 0;
                sq = i + 1;
                st = j + 1;
            }

            h_diag = h_up;
            sq_diag = Hq[i + 1];
            st_diag = Ht[i + 1];
            H[i + 1] = h;
            Hq[i + 1] = sq;
            Ht[i + 1] = st;

            if (h > res.score) {
                res.score = h;
                res.q_start = sq;
                res.q_end = i;
                res.t_start = st;
                res.t_end = j;
            }
        }
    }
    return res;
}

AlignResult sw_local_pssm_align(const int16_t* pssm, int qlen,
                                const uint8_t* t, int tlen,
                                const GapParams& gap,
                                std::vector<int>& q_aligned_to_t) {
    AlignResult res;
    q_aligned_to_t.assign(qlen, -1);
    if (qlen <= 0 || tlen <= 0) return res;

    // First find exact endpoints so traceback only covers the local window.
    res = sw_local_pssm_endpoints(pssm, qlen, t, tlen, gap);
    if (res.score <= 0) return res;

    const int sub_q = res.q_end - res.q_start + 1;
    const int sub_t = res.t_end - res.t_start + 1;
    const int32_t g_open_ext = gap.open + gap.extend;
    const int32_t g_ext = gap.extend;

    // Traceback bits per cell:
    // bits 0..1: M choice (0=stop, 1=diag, 2=E, 3=F)
    // bit 2: E came from E_ext (1) else H_open (0)
    // bit 3: F came from F_ext (1) else H_open (0)
    const size_t stride = static_cast<size_t>(sub_q + 1);
    std::vector<uint8_t> bt(static_cast<size_t>(sub_t + 1) * stride, 0);
    std::vector<int32_t> H(sub_q + 1, 0), E(sub_q + 1, kNegInf32);

    for (int jj = 0; jj < sub_t; ++jj) {
        const int j = res.t_start + jj;
        const uint8_t tj = t[j];
        uint8_t* bt_row = bt.data() + static_cast<size_t>(jj + 1) * stride;
        int32_t h_diag = 0;
        int32_t F = kNegInf32;
        for (int ii = 0; ii < sub_q; ++ii) {
            const int i = res.q_start + ii;
            uint8_t code = 0;

            const int32_t h_up = H[ii + 1];
            const int32_t e_open = h_up - g_open_ext;
            const int32_t e_ext = E[ii + 1] - g_ext;
            int32_t e_cur;
            if (e_ext >= e_open) {
                e_cur = e_ext;
                code |= 4u;
            } else {
                e_cur = e_open;
            }
            E[ii + 1] = e_cur;

            const int32_t h_left = H[ii];
            const int32_t f_open = h_left - g_open_ext;
            const int32_t f_ext = F - g_ext;
            if (f_ext >= f_open) {
                F = f_ext;
                code |= 8u;
            } else {
                F = f_open;
            }

            int32_t h = h_diag + static_cast<int32_t>(pssm[static_cast<size_t>(i) * kAlphabetTotal + tj]);
            uint8_t msrc = 1u;
            if (e_cur > h) {
                h = e_cur;
                msrc = 2u;
            }
            if (F > h) {
                h = F;
                msrc = 3u;
            }
            if (h <= 0) {
                h = 0;
                msrc = 0u;
            }
            bt_row[ii + 1] = static_cast<uint8_t>(code | msrc);

            h_diag = h_up;
            H[ii + 1] = h;
        }
    }

    int ii = sub_q;
    int jj = sub_t;
    int state = 0; // 0 = H, 1 = E, 2 = F
    while (ii > 0 && jj > 0) {
        uint8_t code = bt[static_cast<size_t>(jj) * stride + ii];
        if (state == 0) {
            uint8_t msrc = code & 3u;
            if (msrc == 0) break;
            if (msrc == 1) {
                q_aligned_to_t[res.q_start + ii - 1] = res.t_start + jj - 1;
                --ii;
                --jj;
            } else if (msrc == 2) {
                state = 1;
            } else {
                state = 2;
            }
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

} // namespace cairn
