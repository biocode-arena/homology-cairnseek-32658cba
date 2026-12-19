#include "prefilter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace cairn {

namespace {

inline bool is_low_comp_4mer(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    // Reject homopolymers (AAAA) and 3-of-4 identical repeats only? Keep 3-of-4 allowed, reject 4 identical.
    return (a == b && b == c && c == d);
}

inline uint32_t encode_4mer(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return ((static_cast<uint32_t>(a) * 20u + b) * 20u + c) * 20u + d;
}

} // namespace

void KmerIndex::build(const std::vector<Sequence>& db) {
    num_targets_ = db.size();
    offsets_.assign(kBuckets + 1, 0);
    id_to_idx_.clear();
    id_to_idx_.reserve(db.size() * 2 + 16);
    for (size_t ti = 0; ti < db.size(); ++ti) {
        id_to_idx_.emplace(db[ti].id, static_cast<uint32_t>(ti));
    }

    // Pass 1: count valid 4-mers per bucket.
    size_t total = 0;
    for (size_t ti = 0; ti < db.size(); ++ti) {
        const auto& s = db[ti].seq;
        if (s.size() < 4) continue;
        for (size_t i = 0; i + 4 <= s.size(); ++i) {
            uint8_t a = s[i], b = s[i + 1], c = s[i + 2], d = s[i + 3];
            if (a >= kAlpha || b >= kAlpha || c >= kAlpha || d >= kAlpha) continue;
            if (is_low_comp_4mer(a, b, c, d)) continue;
            uint32_t h = encode_4mer(a, b, c, d);
            ++offsets_[h + 1];
            ++total;
        }
    }

    for (int b = 1; b <= kBuckets; ++b) {
        offsets_[b] += offsets_[b - 1];
    }
    mean_bucket_ = std::max<size_t>(1, total / kBuckets);

    // Pass 2: fill postings (cursor copy of offsets_).
    std::vector<uint32_t> cursor(offsets_.begin(), offsets_.begin() + kBuckets);
    postings_.resize(total);
    for (size_t ti = 0; ti < db.size(); ++ti) {
        const auto& s = db[ti].seq;
        if (s.size() < 4) continue;
        for (size_t i = 0; i + 4 <= s.size(); ++i) {
            uint8_t a = s[i], b = s[i + 1], c = s[i + 2], d = s[i + 3];
            if (a >= kAlpha || b >= kAlpha || c >= kAlpha || d >= kAlpha) continue;
            if (is_low_comp_4mer(a, b, c, d)) continue;
            uint32_t h = encode_4mer(a, b, c, d);
            postings_[cursor[h]++] = {static_cast<uint32_t>(ti), static_cast<uint32_t>(i)};
        }
    }
}

void KmerIndex::ensure_ws(PrefilterWorkspace& ws) const {
    if (ws.seen.size() < num_targets_) {
        ws.seen.assign(num_targets_, 0);
        ws.best_score.assign(num_targets_, 0);
        ws.last_diag.assign(num_targets_, std::numeric_limits<int32_t>::min());
        ws.diag_acc.assign(num_targets_, 0);
        ws.diag_hits.assign(num_targets_, 0);
    }
    ws.touched.clear();
}

void KmerIndex::score_bucket(uint32_t hash, int qpos, int kscore, uint32_t self_idx,
                             int max_bucket, PrefilterWorkspace& ws) const {
    uint32_t beg = offsets_[hash];
    uint32_t end = offsets_[hash + 1];
    int sz = static_cast<int>(end - beg);
    if (sz <= 0 || sz > max_bucket) return;

    for (uint32_t p = beg; p < end; ++p) {
        uint32_t ti = postings_[p].target_idx;
        if (ti == self_idx) continue;
        int32_t diag = static_cast<int32_t>(postings_[p].pos) - qpos;
        if (!ws.seen[ti]) {
            ws.seen[ti] = 1;
            ws.touched.push_back(ti);
            ws.last_diag[ti] = diag;
            ws.diag_acc[ti] = kscore;
            ws.best_score[ti] = kscore;
            ws.diag_hits[ti] = 1;
        } else {
            // Same/nearby diagonal (+-2 for tiny indels) boosts score!
            if (std::abs(diag - ws.last_diag[ti]) <= 2) {
                ws.diag_acc[ti] += kscore;
                ws.diag_hits[ti] += 1;
                if (ws.diag_acc[ti] > ws.best_score[ti]) {
                    ws.best_score[ti] = ws.diag_acc[ti];
                }
            } else {
                ws.last_diag[ti] = diag;
                ws.diag_acc[ti] = kscore;
                // Keep track of max diagonal hits via best_score; small boost for second distinct diagonal
                ws.best_score[ti] += (kscore / 4);
                ws.diag_hits[ti] += 1;
            }
        }
    }
}

void KmerIndex::finalize(int max_candidates, int min_diag_hits,
                         PrefilterWorkspace& ws, std::vector<uint32_t>& out_targets) const {
    out_targets.clear();
    // Filter by min_diag_hits and collect (score, ti).
    std::vector<std::pair<int32_t, uint32_t>> cand;
    cand.reserve(ws.touched.size());
    for (uint32_t ti : ws.touched) {
        if (ws.diag_hits[ti] >= min_diag_hits) {
            cand.emplace_back(ws.best_score[ti], ti);
        }
    }
    // If min_diag_hits filtered too aggressively, fall back to all touched.
    if (static_cast<int>(cand.size()) < std::min<int>(max_candidates / 4, static_cast<int>(ws.touched.size())) &&
        min_diag_hits > 1) {
        cand.clear();
        for (uint32_t ti : ws.touched) {
            cand.emplace_back(ws.best_score[ti], ti);
        }
    }

    auto cmp = [](const std::pair<int32_t, uint32_t>& a, const std::pair<int32_t, uint32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    size_t keep = std::min<size_t>(cand.size(), static_cast<size_t>(max_candidates));
    if (cand.size() > keep) {
        std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(), cmp);
        cand.resize(keep);
    } else {
        std::sort(cand.begin(), cand.end(), cmp);
    }
    out_targets.reserve(keep);
    for (size_t i = 0; i < keep; ++i) out_targets.push_back(cand[i].second);
    // Deterministic ascending target index order (cache friendly during SW scan!).
    std::sort(out_targets.begin(), out_targets.end());

    // Reset touched workspace slots in O(|touched|).
    for (uint32_t ti : ws.touched) {
        ws.seen[ti] = 0;
        ws.best_score[ti] = 0;
        ws.last_diag[ti] = std::numeric_limits<int32_t>::min();
        ws.diag_acc[ti] = 0;
        ws.diag_hits[ti] = 0;
    }
    ws.touched.clear();
}

void KmerIndex::query_seq(const uint8_t* seq, int len,
                          const std::string& self_id,
                          const std::vector<Sequence>& db,
                          const SubMatrix& mat,
                          const PrefilterParams& params,
                          PrefilterWorkspace& ws,
                          std::vector<uint32_t>& out_targets) const {
    ensure_ws(ws);
    if (len < 4 || num_targets_ == 0) { out_targets.clear(); return; }

    uint32_t self_idx = std::numeric_limits<uint32_t>::max();
    if (!self_id.empty()) {
        auto it = id_to_idx_.find(self_id);
        if (it != id_to_idx_.end()) self_idx = it->second;
    }
    (void)db;
    const int max_bucket = std::max<int>(64, static_cast<int>(mean_bucket_ * params.max_bucket_factor));

    // Precompute sorted (score, aa) rows per amino acid for fast branch-and-bound.
    std::array<std::array<std::pair<int, uint8_t>, kAlpha>, kAlpha> sorted_rows{};
    for (int b = 0; b < kAlpha; ++b) {
        for (int a = 0; a < kAlpha; ++a) sorted_rows[b][a] = {mat.s[b][a], static_cast<uint8_t>(a)};
        std::sort(sorted_rows[b].begin(), sorted_rows[b].end(),
                  [](auto x, auto y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
    }

    const int T = params.kmer_thresh;
    const int max_nb = params.max_neighbors_per_pos;

    for (int i = 0; i + 4 <= len; ++i) {
        uint8_t r0 = seq[i], r1 = seq[i + 1], r2 = seq[i + 2], r3 = seq[i + 3];
        if (r0 >= kAlpha || r1 >= kAlpha || r2 >= kAlpha || r3 >= kAlpha) continue;
        if (is_low_comp_4mer(r0, r1, r2, r3)) continue;

        const auto& s0 = sorted_rows[r0];
        const auto& s1 = sorted_rows[r1];
        const auto& s2 = sorted_rows[r2];
        const auto& s3 = sorted_rows[r3];

        int max3 = s3[0].first;
        int max23 = s2[0].first + max3;
        int max123 = s1[0].first + max23;
        // Always include the exact self 4-mer even if its score < T.
        score_bucket(encode_4mer(r0, r1, r2, r3), i, mat.s[r0][r0] + mat.s[r1][r1] + mat.s[r2][r2] + mat.s[r3][r3],
                     self_idx, max_bucket, ws);

        int emitted = 1;
        for (int a0 = 0; a0 < kAlpha && emitted < max_nb; ++a0) {
            int sc0 = s0[a0].first;
            if (sc0 + max123 < T) break;
            for (int a1 = 0; a1 < kAlpha && emitted < max_nb; ++a1) {
                int sc01 = sc0 + s1[a1].first;
                if (sc01 + max23 < T) break;
                for (int a2 = 0; a2 < kAlpha && emitted < max_nb; ++a2) {
                    int sc012 = sc01 + s2[a2].first;
                    if (sc012 + max3 < T) break;
                    for (int a3 = 0; a3 < kAlpha && emitted < max_nb; ++a3) {
                        int sc = sc012 + s3[a3].first;
                        if (sc < T) break;
                        uint8_t c0 = s0[a0].second, c1 = s1[a1].second, c2 = s2[a2].second, c3 = s3[a3].second;
                        if (c0 == r0 && c1 == r1 && c2 == r2 && c3 == r3) continue;
                        if (is_low_comp_4mer(c0, c1, c2, c3)) continue;
                        score_bucket(encode_4mer(c0, c1, c2, c3), i, sc, self_idx, max_bucket, ws);
                        ++emitted;
                    }
                }
            }
        }
    }
    finalize(params.max_candidates, params.min_diag_hits, ws, out_targets);
}

void KmerIndex::query_pssm(const int16_t* pssm, int len, int scale,
                           const std::string& self_id,
                           const std::vector<Sequence>& db,
                           const PrefilterParams& params,
                           PrefilterWorkspace& ws,
                           std::vector<uint32_t>& out_targets) const {
    ensure_ws(ws);
    if (len < 4 || num_targets_ == 0) { out_targets.clear(); return; }

    uint32_t self_idx = std::numeric_limits<uint32_t>::max();
    if (!self_id.empty()) {
        auto it = id_to_idx_.find(self_id);
        if (it != id_to_idx_.end()) self_idx = it->second;
    }
    (void)db;
    const int max_bucket = std::max<int>(64, static_cast<int>(mean_bucket_ * params.max_bucket_factor));
    const int T = params.kmer_thresh * scale;
    const int max_nb = params.max_neighbors_per_pos;

    std::vector<std::array<std::pair<int, uint8_t>, kAlpha>> cols(len);
    for (int i = 0; i < len; ++i) {
        const int16_t* row = pssm + static_cast<size_t>(i) * kAlphabetTotal;
        for (int a = 0; a < kAlpha; ++a) cols[i][a] = {row[a], static_cast<uint8_t>(a)};
        std::sort(cols[i].begin(), cols[i].end(),
                  [](auto x, auto y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
    }

    for (int i = 0; i + 4 <= len; ++i) {
        const auto& s0 = cols[i];
        const auto& s1 = cols[i + 1];
        const auto& s2 = cols[i + 2];
        const auto& s3 = cols[i + 3];

        int max3 = s3[0].first;
        int max23 = s2[0].first + max3;
        int max123 = s1[0].first + max23;
        // Always probe consensus 4-mer.
        if (!is_low_comp_4mer(s0[0].second, s1[0].second, s2[0].second, s3[0].second)) {
            int cons_sc = (s0[0].first + s1[0].first + s2[0].first + s3[0].first) / std::max(1, scale);
            score_bucket(encode_4mer(s0[0].second, s1[0].second, s2[0].second, s3[0].second),
                         i, std::max(1, cons_sc), self_idx, max_bucket, ws);
        }

        int emitted = 1;
        for (int a0 = 0; a0 < kAlpha && emitted < max_nb; ++a0) {
            int sc0 = s0[a0].first;
            if (sc0 + max123 < T) break;
            for (int a1 = 0; a1 < kAlpha && emitted < max_nb; ++a1) {
                int sc01 = sc0 + s1[a1].first;
                if (sc01 + max23 < T) break;
                for (int a2 = 0; a2 < kAlpha && emitted < max_nb; ++a2) {
                    int sc012 = sc01 + s2[a2].first;
                    if (sc012 + max3 < T) break;
                    for (int a3 = 0; a3 < kAlpha && emitted < max_nb; ++a3) {
                        int sc = sc012 + s3[a3].first;
                        if (sc < T) break;
                        if (a0 == 0 && a1 == 0 && a2 == 0 && a3 == 0) continue;
                        uint8_t c0 = s0[a0].second, c1 = s1[a1].second, c2 = s2[a2].second, c3 = s3[a3].second;
                        if (is_low_comp_4mer(c0, c1, c2, c3)) continue;
                        score_bucket(encode_4mer(c0, c1, c2, c3), i, std::max(1, sc / std::max(1, scale)),
                                     self_idx, max_bucket, ws);
                        ++emitted;
                    }
                }
            }
        }
    }
    finalize(params.max_candidates, params.min_diag_hits, ws, out_targets);
}

} // namespace cairn
