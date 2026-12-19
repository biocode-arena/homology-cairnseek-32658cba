#include "align.hpp"
#include "compbias.hpp"
#include "fasta.hpp"
#include "matrix.hpp"
#include "pp_align.hpp"
#include "prefilter.hpp"
#include "profile.hpp"
#include "stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cairn {

namespace {

constexpr int kMaxHitsPerQuery = 4000;
constexpr double kOutputMaxEvalue = 100.0;
constexpr size_t kMinFallbackHits = 20;

struct Hit {
    uint32_t target_idx = 0;
    double evalue = 1e9;
    double bitscore = 0.0;
};

struct SearchConfig {
    double beta_pseudo = 4.0;
    double id_cluster = 0.80;
    int score_scale = 4;
    int min_aln_cols = 20;
    double min_entropy = 1.8;
    GapParams psi_gap{11, 1};
    double psi_null2_w = 1.0;
    double psi_recruit_ev = 1e-3;
    double pp_gap_open = 9.0;
    double pp_gap_ext = 0.5;
    double pp_comp_w_recruit = 0.7;
    double pp_comp_w_final = 0.7;
    int pp_comp_mode = 3; // global profile bias centering + aligned-segment excess guard (multi-domain safe)
    bool pp_ps_gaps = true;
    double pp_recruit_ev = 1e-3;
    int pp_rounds = 2;
    size_t final_pp_topk = 1200;
    size_t consensus_aug_topk = 400;
    size_t max_recruits_q = 160;
    size_t max_recruits_d = 128;
};

// Parallel helper running a deterministic strided loop over [0, n).
template <typename Fn>
void parallel_for_strided(size_t n, int threads, Fn&& fn) {
    int nw = std::min<int>(std::max(1, threads), static_cast<int>(n));
    if (nw <= 1 || n <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nw);
    for (int w = 0; w < nw; ++w) {
        pool.emplace_back([&, w, nw]() {
            for (size_t i = static_cast<size_t>(w); i < n; i += static_cast<size_t>(nw)) {
                fn(i, w);
            }
        });
    }
    for (auto& th : pool) th.join();
}

// Run profile-vs-db search for a subset of query indices `active_q` (or all if empty).
// When `use_prefilter` is true, queries `kidx` for candidate target indices.
void search_profiles_vs_db(const std::vector<Sequence>& qs,
                           const std::vector<Profile>& qprofs,
                           const std::vector<std::vector<RecruitedAln>>* q_prev_rec,
                           const std::vector<uint32_t>& active_q,
                           const std::vector<Sequence>& db,
                           const SubMatrix& mat,
                           const MatrixModel& model,
                           const ProfileParams& pparams,
                           const GapParams& gap_unscaled,
                           const CalibResult& kp,
                           double null2_w,
                           double recruit_ev,
                           const KmerIndex* kidx,
                           const PrefilterParams& pf_params,
                           bool is_singleton,
                           size_t refine_topk,
                           size_t keep_hits,
                           size_t max_recruits,
                           std::vector<std::vector<Hit>>& out_hits,
                           std::vector<std::vector<RecruitedAln>>* out_rec,
                           int threads) {
    const size_t n_tasks = active_q.size();
    const size_t nd = db.size();
    const bool use_avx2 = cpu_has_avx2();
    const int scale = pparams.score_scale;
    const GapParams g{gap_unscaled.open * scale, gap_unscaled.extend * scale};

    int nw = std::min<int>(std::max(1, threads), static_cast<int>(std::max<size_t>(1, n_tasks)));
    std::vector<AlignWorkspace> ws_vec(nw);
    std::vector<StripedProfile16> sp_vec(nw);
    std::vector<PrefilterWorkspace> pfw_vec(nw);
    std::vector<std::vector<uint32_t>> cands_vec(nw);
    std::vector<std::vector<int>> qt_vec(nw);

    auto run_one = [&](size_t task_idx, int wid) {
        uint32_t qi = active_q[task_idx];
        const auto& q = qs[qi];
        const auto& qp = qprofs[qi];
        const int qlen = qp.len;
        auto& ws = ws_vec[wid];
        auto& sprof = sp_vec[wid];
        auto& q_to_t = qt_vec[wid];
        auto& cands = cands_vec[wid];

        auto& hits = out_hits[qi];
        hits.clear();
        if (out_rec) (*out_rec)[qi].clear();
        if (qlen <= 0 || nd == 0) return;

        if (kidx != nullptr) {
            if (is_singleton) {
                kidx->query_seq(q.seq.data(), qlen, q.id, db, mat, pf_params, pfw_vec[wid], cands);
            } else {
                kidx->query_pssm(qp.pssm.data(), qlen, scale, q.id, db, pf_params, pfw_vec[wid], cands);
            }
            // Fallback for ultra-short or unusual queries that produce zero k-mer hits.
            if (cands.empty() && nd > 0) {
                size_t fb = std::min<size_t>(nd, 256);
                for (uint32_t ti = 0; ti < static_cast<uint32_t>(fb); ++ti) {
                    if (db[ti].id != q.id) cands.push_back(ti);
                }
            }
            hits.reserve(cands.size());
        } else {
            hits.reserve(nd);
        }

        build_striped_profile_pssm(qp.pssm.data(), qlen, sprof);

        auto score_target = [&](uint32_t ti) {
            const auto& t = db[ti];
            if (t.id == q.id) return;
            const int tlen = static_cast<int>(t.seq.size());
            if (tlen <= 0) return;
            int32_t raw_s = sw_local_striped16(sprof, t.seq.data(), tlen, g, ws, use_avx2);
            if (raw_s == std::numeric_limits<int32_t>::max()) {
                raw_s = sw_local_pssm_scalar(qp.pssm.data(), qlen, t.seq.data(), tlen, g, ws);
            }
            double bs = 0.0;
            double ev = compute_pair_evalue(static_cast<double>(raw_s) / scale, qlen, tlen, nd, kp, bs);
            hits.push_back({ti, ev, bs});
        };

        if (kidx != nullptr) {
            for (uint32_t ti : cands) score_target(ti);
        } else {
            for (uint32_t ti = 0; ti < static_cast<uint32_t>(nd); ++ti) score_target(ti);
        }

        if (hits.empty()) return;
        size_t topn = std::min(hits.size(), refine_topk);
        auto cmp_ev = [&](const Hit& a, const Hit& b) {
            if (a.evalue != b.evalue) return a.evalue < b.evalue;
            if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
            return db[a.target_idx].id < db[b.target_idx].id;
        };
        std::partial_sort(hits.begin(), hits.begin() + topn, hits.end(), cmp_ev);

        std::unordered_set<uint32_t> rec_set;
        if (q_prev_rec && !(*q_prev_rec)[qi].empty()) {
            rec_set.reserve((*q_prev_rec)[qi].size() * 2 + 4);
            for (const auto& a : (*q_prev_rec)[qi]) rec_set.insert(a.target_idx);
        }

    // Fast path: only run exact traceback + null2 when raw_ev could plausibly land near recruitment
    // or top results (since null2 >= 0 never decreases E-value).
    const double trace_ev_cap = out_rec ? std::max(recruit_ev * 20.0, 2.0) : 2.0;
    const size_t min_trace_k = std::min<size_t>(topn, out_rec ? 12 : 20);
    for (size_t k = 0; k < topn; ++k) {
        if (k >= min_trace_k && hits[k].evalue > trace_ev_cap) break;
        uint32_t ti = hits[k].target_idx;
        const auto& t = db[ti];
        const int tlen = static_cast<int>(t.seq.size());
        if (null2_w <= 0.0 && (!out_rec || hits[k].evalue > recruit_ev * 20.0)) continue;

        const Profile* use_qp = &qp;
        Profile loo_prof;
        if (rec_set.count(ti)) {
            std::vector<RecruitedAln> minus;
            minus.reserve((*q_prev_rec)[qi].size());
            for (const auto& a : (*q_prev_rec)[qi]) {
                if (a.target_idx != ti) minus.push_back(a);
            }
            loo_prof = build_profile_from_alignments(q, db, minus, model, pparams);
            use_qp = &loo_prof;
        }
        auto ar = sw_local_pssm_align(use_qp->pssm.data(), qlen, t.seq.data(), tlen, g, q_to_t);
        double n2 = (null2_w > 0.0)
            ? (compute_null2_bias(use_qp->pssm.data(), qlen, t.seq.data(), tlen, q_to_t, mat, kp.lambda, scale, 1.0) / scale)
            : 0.0;
        double eff = std::max(0.0, static_cast<double>(ar.score) / scale - null2_w * n2);
        double bs = 0.0;
        double ev = compute_pair_evalue(eff, qlen, tlen, nd, kp, bs);
        hits[k].evalue = ev;
        hits[k].bitscore = bs;
        if (out_rec && ev <= recruit_ev) {
            (*out_rec)[qi].push_back({ti, ev, q_to_t});
        }
    }
    if (out_rec && (*out_rec)[qi].size() > max_recruits) {
        auto& rv = (*out_rec)[qi];
        std::sort(rv.begin(), rv.end(), [&](const RecruitedAln& a, const RecruitedAln& b) {
            if (a.evalue != b.evalue) return a.evalue < b.evalue;
            return db[a.target_idx].id < db[b.target_idx].id;
        });
        rv.resize(max_recruits);
    }
    // Keep compact candidate list when keep_hits < hits.size() (saves huge memory on db-vs-db!).
    if (hits.size() > keep_hits) {
        std::partial_sort(hits.begin(), hits.begin() + keep_hits, hits.end(), cmp_ev);
        hits.resize(keep_hits);
    }
    };

    parallel_for_strided(n_tasks, nw, run_one);
}

// Fast profile-vs-consensus sequence screen using AVX2 striped SW to augment final PP candidates.
void augment_with_consensus(const std::vector<Sequence>& qs,
                            const std::vector<Profile>& qprofs,
                            const std::vector<Sequence>& db,
                            const std::vector<Sequence>& db_cons,
                            const GapParams& gap_unscaled,
                            const CalibResult& kp,
                            int scale,
                            size_t aug_topk,
                            std::vector<std::vector<Hit>>& hits_io,
                            int threads) {
    const size_t nq = qs.size(), nd = db.size();
    const bool use_avx2 = cpu_has_avx2();
    const GapParams g{gap_unscaled.open * scale, gap_unscaled.extend * scale};

    int nw = std::min<int>(std::max(1, threads), static_cast<int>(std::max<size_t>(1, nq)));
    std::vector<AlignWorkspace> ws_vec(nw);
    std::vector<StripedProfile16> sp_vec(nw);
    std::vector<std::vector<Hit>> ch_vec(nw);

    parallel_for_strided(nq, nw, [&](size_t qi, int wid) {
        const auto& qp = qprofs[qi];
        if (qp.len <= 0) return;
        auto& ws = ws_vec[wid];
        auto& sprof = sp_vec[wid];
        auto& ch = ch_vec[wid];
        build_striped_profile_pssm(qp.pssm.data(), qp.len, sprof);
        ch.clear();
        ch.reserve(nd);
        for (uint32_t ti = 0; ti < static_cast<uint32_t>(nd); ++ti) {
            if (db[ti].id == qs[qi].id) continue;
            const auto& cs = db_cons[ti].seq;
            if (cs.empty()) continue;
            int32_t raw_s = sw_local_striped16(sprof, cs.data(), static_cast<int>(cs.size()), g, ws, use_avx2);
            if (raw_s == std::numeric_limits<int32_t>::max()) {
                raw_s = sw_local_pssm_scalar(qp.pssm.data(), qp.len, cs.data(), static_cast<int>(cs.size()), g, ws);
            }
            double bs = 0.0;
            double ev = compute_pair_evalue(static_cast<double>(raw_s) / scale, qp.len, static_cast<int>(cs.size()), nd, kp, bs);
            ch.push_back({ti, ev, bs});
        }
        size_t keep = std::min(ch.size(), aug_topk);
        std::partial_sort(ch.begin(), ch.begin() + keep, ch.end(),
                          [&](const Hit& a, const Hit& b) {
                              if (a.evalue != b.evalue) return a.evalue < b.evalue;
                              if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
                              return db[a.target_idx].id < db[b.target_idx].id;
                          });
        std::unordered_set<uint32_t> present;
        auto& hq = hits_io[qi];
        // Pull consensus top hits to the front of hq by improving/marking them for final PP.
        size_t qtop = std::min(hq.size(), static_cast<size_t>(1000));
        std::partial_sort(hq.begin(), hq.begin() + qtop, hq.end(),
                          [&](const Hit& a, const Hit& b) {
                              if (a.evalue != b.evalue) return a.evalue < b.evalue;
                              if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
                              return db[a.target_idx].id < db[b.target_idx].id;
                          });
        present.reserve(qtop * 2 + 8);
        for (size_t k = 0; k < qtop; ++k) present.insert(hq[k].target_idx);
        std::unordered_map<uint32_t, size_t> pos_map;
        pos_map.reserve(hq.size() * 2 + 8);
        for (size_t k = 0; k < hq.size(); ++k) pos_map.emplace(hq[k].target_idx, k);
        for (size_t k = 0; k < keep; ++k) {
            uint32_t ti = ch[k].target_idx;
            if (present.count(ti)) continue;
            auto it = pos_map.find(ti);
            if (it != pos_map.end()) {
                // Slightly prioritize into the PP candidate window without altering final PP score.
                hq[it->second].evalue = std::min(hq[it->second].evalue, ch[k].evalue);
            } else {
                hq.push_back(ch[k]);
            }
        }
    });
}

// Run profile-profile alignment pass over `active_q`.
// Full leave-one-out (no cap on recruit list size) prevents circular self-inclusion contamination.
void run_pp_pass(const std::vector<Sequence>& qs,
                 const std::vector<Profile>& qprofs,
                 const std::vector<std::vector<RecruitedAln>>* q_recs,
                 const std::vector<uint32_t>& active_q,
                 const std::vector<Sequence>& db,
                 const std::vector<Profile>& dprofs,
                 const std::vector<std::vector<RecruitedAln>>* d_recs,
                 const std::vector<std::vector<Hit>>& in_hits,
                 const MatrixModel& model,
                 const ProfileParams& pparams,
                 const PPParams& ppp_score,
                 const PPParams& ppp_recruit,
                 const BinnedCalib2D& bc,
                 size_t max_cand,
                 double max_ev_trace,
                 double recruit_ev,
                 size_t max_recruits,
                 bool db_mode,
                 const std::vector<uint32_t>* extra_forced_cands,
                 std::vector<std::vector<Hit>>& out_hits,
                 std::vector<std::vector<RecruitedAln>>* out_rec,
                 int threads) {
    (void)extra_forced_cands;
    const size_t n_tasks = active_q.size();
    const size_t nd = db.size();
    int nw = std::min<int>(std::max(1, threads), static_cast<int>(std::max<size_t>(1, n_tasks)));
    std::vector<PPWorkspace> ws_vec(nw);
    std::vector<std::vector<int>> qt_vec(nw);

    parallel_for_strided(n_tasks, nw, [&](size_t task_idx, int wid) {
        uint32_t qi = active_q[task_idx];
        auto& hq = out_hits[qi];
        hq = in_hits[qi];
        if (out_rec) (*out_rec)[qi].clear();
        if (hq.empty()) return;

        auto cmp_ev = [&](const Hit& a, const Hit& b) {
            if (a.evalue != b.evalue) return a.evalue < b.evalue;
            if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
            return db[a.target_idx].id < db[b.target_idx].id;
        };
        size_t klim = std::min(hq.size(), max_cand);
        std::partial_sort(hq.begin(), hq.begin() + klim, hq.end(), cmp_ev);

        std::unordered_set<uint32_t> q_has;
        if (q_recs && !(*q_recs)[qi].empty()) {
            q_has.reserve((*q_recs)[qi].size() * 2 + 4);
            for (const auto& a : (*q_recs)[qi]) q_has.insert(a.target_idx);
        }

        auto& ws = ws_vec[wid];
        auto& q_to_t = qt_vec[wid];
        const std::string& qid = qs[qi].id;

        PPParams ppp_fast = ppp_score;
        if (ppp_fast.comp_mode == 3) ppp_fast.comp_mode = 1;
        // Build quick target-level bridge trimmer inside pp_align_trace when out_rec != nullptr.
        for (size_t k = 0; k < klim; ++k) {
            if (db_mode && hq[k].evalue > max_ev_trace && k >= 20) break;
            uint32_t ti = hq[k].target_idx;
            const Profile* pq = &qprofs[qi];
            const Profile* pt = &dprofs[ti];
            if (pq->len <= 0 || pt->len <= 0) continue;

            Profile ql_p, tl_p;
            if (q_has.count(ti)) {
                std::vector<RecruitedAln> minus;
                minus.reserve((*q_recs)[qi].size());
                for (const auto& a : (*q_recs)[qi]) {
                    if (a.target_idx != ti) minus.push_back(a);
                }
                ql_p = build_profile_from_alignments(qs[qi], db, minus, model, pparams);
                pq = &ql_p;
            }
            if (d_recs && !(*d_recs)[ti].empty()) {
                bool found = false;
                for (const auto& a : (*d_recs)[ti]) {
                    if (db[a.target_idx].id == qid) { found = true; break; }
                }
                if (found) {
                    std::vector<RecruitedAln> minus;
                    minus.reserve((*d_recs)[ti].size());
                    for (const auto& a : (*d_recs)[ti]) {
                        if (db[a.target_idx].id != qid) minus.push_back(a);
                    }
                    tl_p = build_profile_from_alignments(db[ti], db, minus, model, pparams);
                    pt = &tl_p;
                }
            }

            CalibResult kp = bc.interpolate(pq->global_neff, pt->global_neff);
            if (out_rec && hq[k].evalue <= max_ev_trace && (k < 10 || hq[k].evalue <= recruit_ev * 25.0)) {
                // Gate recruitment with stricter compositional bias + bridge trimming.
                PPResult r = pp_align_trace(*pq, *pt, model, ppp_recruit, ws, q_to_t);
                if (r.q_neff_aln > 0.0 && r.t_neff_aln > 0.0) {
                    kp = bc.interpolate(r.q_neff_aln, r.t_neff_aln);
                }
                double bs = 0.0;
                double ev = compute_pair_evalue(r.viterbi, pq->len, pt->len, nd, kp, bs);
                if (ev <= recruit_ev) {
                    (*out_rec)[qi].push_back({ti, ev, q_to_t});
                }
                if (ppp_score.comp_w != ppp_recruit.comp_w || ppp_score.comp_mode != ppp_recruit.comp_mode) {
                    PPResult rs = pp_align_trace(*pq, *pt, model, ppp_score, ws, q_to_t);
                    if (rs.q_neff_aln > 0.0 && rs.t_neff_aln > 0.0) {
                        kp = bc.interpolate(rs.q_neff_aln, rs.t_neff_aln);
                    }
                    ev = compute_pair_evalue(rs.viterbi, pq->len, pt->len, nd, kp, bs);
                }
                hq[k].evalue = ev;
                hq[k].bitscore = bs;
            } else {
                // Fast AVX2+FMA score-only pass first; only run coordinate-aware local excess
                // bias + aln_neff refinement on hits strong enough to enter the significant tail.
                PPResult r = pp_align_score(*pq, *pt, model, ppp_fast, ws);
                double bs = 0.0;
                double ev = compute_pair_evalue(r.viterbi, pq->len, pt->len, nd, kp, bs);
                if (ppp_score.comp_mode == 3 && ev <= 10.0) {
                    PPResult rc = pp_align_trace(*pq, *pt, model, ppp_score, ws, q_to_t);
                    if (rc.q_neff_aln > 0.0 && rc.t_neff_aln > 0.0) {
                        kp = bc.interpolate(rc.q_neff_aln, rc.t_neff_aln);
                    }
                    ev = compute_pair_evalue(rc.viterbi, pq->len, pt->len, nd, kp, bs);
                }
                hq[k].evalue = ev;
                hq[k].bitscore = bs;
            }
        }
        if (out_rec && (*out_rec)[qi].size() > max_recruits) {
            auto& rv = (*out_rec)[qi];
            std::sort(rv.begin(), rv.end(), [&](const RecruitedAln& a, const RecruitedAln& b) {
                if (a.evalue != b.evalue) return a.evalue < b.evalue;
                return db[a.target_idx].id < db[b.target_idx].id;
            });
            rv.resize(max_recruits);
        }
    });
}

struct FHit {
    uint32_t target_idx;
    double fmt_evalue;
    double fmt_bitscore;
};

void format_and_write_output(const std::string& out_path,
                             const std::vector<Sequence>& qs,
                             const std::vector<Sequence>& db,
                             const std::vector<std::vector<Hit>>& all_hits,
                             int threads) {
    const size_t nq = qs.size();
    std::vector<std::string> blocks(nq);

    parallel_for_strided(nq, threads, [&](size_t qi, int) {
        const auto& hits = all_hits[qi];
        if (hits.empty()) return;
        std::vector<FHit> fh;
        fh.reserve(hits.size());
        char buf[64];
        for (const auto& h : hits) {
            double ev = (std::isfinite(h.evalue) && h.evalue >= 0.0) ? h.evalue : 0.0;
            double bs = std::isfinite(h.bitscore) ? h.bitscore : 0.0;
            std::snprintf(buf, sizeof(buf), "%.6e", ev);
            double fe = std::strtod(buf, nullptr);
            if (!std::isfinite(fe) || fe < 0.0) fe = 0.0;
            std::snprintf(buf, sizeof(buf), "%.4f", bs);
            double fb = std::strtod(buf, nullptr);
            if (!std::isfinite(fb)) fb = 0.0;
            fh.push_back({h.target_idx, fe, fb});
        }
        std::sort(fh.begin(), fh.end(), [&](const FHit& a, const FHit& b) {
            if (a.fmt_evalue != b.fmt_evalue) return a.fmt_evalue < b.fmt_evalue;
            if (a.fmt_bitscore != b.fmt_bitscore) return a.fmt_bitscore > b.fmt_bitscore;
            return db[a.target_idx].id < db[b.target_idx].id;
        });

        // Deduplicate by target_idx defensively (sorted order preserves best hit if duplicate ever occurred).
        std::unordered_set<uint32_t> seen;
        seen.reserve(std::min<size_t>(fh.size(), kMaxHitsPerQuery) * 2 + 8);
        auto& blk = blocks[qi];
        blk.reserve(std::min<size_t>(fh.size(), kMaxHitsPerQuery) * 56);
        char lbuf[128];
        size_t emitted = 0;
        for (const auto& h : fh) {
            if (emitted >= kMaxHitsPerQuery) break;
            if (emitted >= kMinFallbackHits && h.fmt_evalue > kOutputMaxEvalue) break;
            if (!seen.insert(h.target_idx).second) continue;
            blk.append(qs[qi].id);
            blk.push_back('\t');
            blk.append(db[h.target_idx].id);
            int n = std::snprintf(lbuf, sizeof(lbuf), "\t%.6e\t%.4f\n", h.fmt_evalue, h.fmt_bitscore);
            blk.append(lbuf, static_cast<size_t>(n));
            ++emitted;
        }
    });

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("failed to open output file: " + out_path);
    }
    size_t total_bytes = 0;
    for (size_t qi = 0; qi < nq; ++qi) {
        if (!blocks[qi].empty()) {
            out.write(blocks[qi].data(), static_cast<std::streamsize>(blocks[qi].size()));
            total_bytes += blocks[qi].size();
        }
    }
    out.close();
    if (!out) {
        throw std::runtime_error("failed while writing output file: " + out_path);
    }
    if (total_bytes == 0) {
        throw std::runtime_error("no nonself hits generated");
    }
}

} // namespace

} // namespace cairn

int main(int argc, char** argv) {
    using namespace cairn;
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <queries.faa> <db.faa> <out.tsv> <threads>\n", argv[0]);
        return 2;
    }

    try {
        const std::string queries_path = argv[1];
        const std::string db_path = argv[2];
        const std::string out_path = argv[3];
        int threads = std::atoi(argv[4]);
        if (threads < 1) threads = 1;

        const auto queries = read_fasta(queries_path);
        const auto db = read_fasta(db_path);
        const size_t nq = queries.size();
        const size_t nd = db.size();

        SubMatrix mat = make_blosum62(db);
        compute_matrix_probs(mat);
        const MatrixModel model = build_matrix_model(mat);

        SearchConfig cfg;
        ProfileParams pparams;
        pparams.score_scale = cfg.score_scale;
        pparams.beta_pseudo = cfg.beta_pseudo;
        pparams.id_cluster = cfg.id_cluster;
        pparams.min_aln_cols = cfg.min_aln_cols;
        pparams.min_entropy = cfg.min_entropy;

        CalibResult ka_psi;
        ka_psi.lambda = mat.kp.lambda; // 0.267 (Altschul et al., 1997)
        ka_psi.K = mat.kp.K;           // 0.041
        ka_psi.H = mat.kp.H;           // 0.140

        const bool use_fma = cpu_has_avx2_fma();
        PPParams ppp_score;
        ppp_score.score_type = PPScoreType::HHLogOdds;
        ppp_score.gap_open = cfg.pp_gap_open;
        ppp_score.gap_ext = cfg.pp_gap_ext;
        ppp_score.comp_w = cfg.pp_comp_w_final;
        ppp_score.comp_mode = cfg.pp_comp_mode;
        ppp_score.use_ps_gaps = cfg.pp_ps_gaps;
        ppp_score.use_avx2_fma = use_fma;

        PPParams ppp_recruit = ppp_score;
        ppp_recruit.comp_w = cfg.pp_comp_w_recruit;

        // Decide adaptive prefilter and compute budget strictly from input sizes (deterministic).
        int64_t db_total_aa = 0;
        for (const auto& t : db) db_total_aa += static_cast<int64_t>(t.seq.size());
        const double q_dp_work = static_cast<double>(nq) * static_cast<double>(db_total_aa);
        const double d_dp_work = static_cast<double>(nd) * static_cast<double>(db_total_aa);
        const double pair_work = static_cast<double>(nq) * static_cast<double>(nd);
        const bool q_exact_sw = (q_dp_work <= 2.5e9);
        const bool d_exact_sw = (d_dp_work <= 1.6e9);
        const bool all_db_profiles = (nd <= 10000 && pair_work <= 8e7);
        int db_pp_rounds = (nd <= 4000) ? cfg.pp_rounds : ((nd <= 25000) ? 1 : 0);
        size_t q_pp_cand = 400;
        size_t db_pp_cand = 90;
        size_t final_pp_topk = cfg.final_pp_topk;
        size_t pf_q_max = std::min<size_t>(nd, 3500);
        size_t pf_d_max = std::min<size_t>(nd, 512);
        if (pair_work > 2e7 && pair_work <= 1.2e8) {
            db_pp_rounds = std::min(db_pp_rounds, 1);
            q_pp_cand = 200;
            db_pp_cand = 48;
            final_pp_topk = std::min<size_t>(nd, 500);
            pf_q_max = std::min<size_t>(nd, 1800);
            pf_d_max = std::min<size_t>(nd, 256);
        } else if (pair_work > 1.2e8) {
            db_pp_rounds = 0;
            q_pp_cand = 120;
            db_pp_cand = 32;
            final_pp_topk = std::min<size_t>(nd, 250);
            pf_q_max = std::min<size_t>(nd, 1200);
            pf_d_max = std::min<size_t>(nd, 160);
        }

        KmerIndex kidx;
        const KmerIndex* q_kidx = nullptr;
        const KmerIndex* d_kidx = nullptr;
        if (!q_exact_sw || !d_exact_sw) {
            kidx.build(db);
            if (!q_exact_sw) q_kidx = &kidx;
            if (!d_exact_sw) d_kidx = &kidx;
        }
        PrefilterParams pf_q;
        pf_q.kmer_thresh = (db_total_aa > 40000000) ? 15 : 13;
        pf_q.max_neighbors_per_pos = (db_total_aa > 40000000) ? 32 : 48;
        pf_q.max_candidates = static_cast<int>(pf_q_max);
        pf_q.min_diag_hits = (db_total_aa > 80000000) ? 2 : 1;

        PrefilterParams pf_d = pf_q;
        pf_d.kmer_thresh = (db_total_aa > 25000000) ? 15 : 13;
        pf_d.max_candidates = static_cast<int>(pf_d_max);

        std::vector<uint32_t> all_q_idx(nq);
        for (size_t i = 0; i < nq; ++i) all_q_idx[i] = static_cast<uint32_t>(i);

        // Stage 1: Build singleton profiles for queries.
        std::vector<Profile> qprofs(nq);
        parallel_for_strided(nq, threads, [&](size_t qi, int) {
            qprofs[qi] = build_singleton_profile(queries[qi], model, pparams);
        });

        // Stage 2: Query PSI Round 0 -> Round 1 -> Round 2 (with LOO + full null2=1.0).
        std::vector<std::vector<Hit>> qhits(nq), qhits_next(nq);
        std::vector<std::vector<RecruitedAln>> qrec0(nq), qrec1(nq);
        search_profiles_vs_db(queries, qprofs, nullptr, all_q_idx, db, mat, model, pparams,
                              cfg.psi_gap, ka_psi, cfg.psi_null2_w, cfg.psi_recruit_ev,
                              q_kidx, pf_q, true, 400, std::min<size_t>(nd, 4000), cfg.max_recruits_q,
                              qhits, &qrec0, threads);

        parallel_for_strided(nq, threads, [&](size_t qi, int) {
            qprofs[qi] = build_profile_from_alignments(queries[qi], db, qrec0[qi], model, pparams);
        });
        search_profiles_vs_db(queries, qprofs, &qrec0, all_q_idx, db, mat, model, pparams,
                              cfg.psi_gap, ka_psi, cfg.psi_null2_w, cfg.psi_recruit_ev,
                              q_kidx, pf_q, false, 400, std::min<size_t>(nd, 4000), cfg.max_recruits_q,
                              qhits, &qrec1, threads);

        parallel_for_strided(nq, threads, [&](size_t qi, int) {
            qprofs[qi] = build_profile_from_alignments(queries[qi], db, qrec1[qi], model, pparams);
        });
        search_profiles_vs_db(queries, qprofs, &qrec1, all_q_idx, db, mat, model, pparams,
                              cfg.psi_gap, ka_psi, cfg.psi_null2_w, cfg.psi_recruit_ev,
                              q_kidx, pf_q, false, 400, std::min<size_t>(nd, 4000), cfg.max_recruits_q,
                              qhits, nullptr, threads);

        // Stage 3: Determine active target set for DB profiles (all for <=10k, lazy union for >10k).
        std::vector<uint32_t> active_d;
        if (all_db_profiles) {
            active_d.resize(nd);
            for (size_t ti = 0; ti < nd; ++ti) active_d[ti] = static_cast<uint32_t>(ti);
        } else {
            std::vector<uint8_t> needed(nd, 0);
            for (size_t qi = 0; qi < nq; ++qi) {
                auto& hq = qhits[qi];
                size_t keep = std::min(hq.size(), final_pp_topk);
                std::partial_sort(hq.begin(), hq.begin() + keep, hq.end(),
                                  [&](const Hit& a, const Hit& b) {
                                      if (a.evalue != b.evalue) return a.evalue < b.evalue;
                                      if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
                                      return db[a.target_idx].id < db[b.target_idx].id;
                                  });
                for (size_t k = 0; k < keep; ++k) needed[hq[k].target_idx] = 1;
            }
            for (size_t ti = 0; ti < nd; ++ti) {
                if (needed[ti]) active_d.push_back(static_cast<uint32_t>(ti));
            }
        }

        // Build target profiles (PSI Round 0 -> Round 1 for all; Round 1 -> Round 2 when all_db_profiles).
        std::vector<Profile> dprofs(nd);
        std::vector<std::vector<Hit>> dhits(nd);
        std::vector<std::vector<RecruitedAln>> drec0(nd), drec1(nd);
        parallel_for_strided(active_d.size(), threads, [&](size_t idx, int) {
            uint32_t ti = active_d[idx];
            dprofs[ti] = build_singleton_profile(db[ti], model, pparams);
        });
        search_profiles_vs_db(db, dprofs, nullptr, active_d, db, mat, model, pparams,
                              cfg.psi_gap, ka_psi, cfg.psi_null2_w, cfg.psi_recruit_ev,
                              d_kidx, pf_d, true, 200, 200, cfg.max_recruits_d,
                              dhits, &drec0, threads);
        parallel_for_strided(active_d.size(), threads, [&](size_t idx, int) {
            uint32_t ti = active_d[idx];
            dprofs[ti] = build_profile_from_alignments(db[ti], db, drec0[ti], model, pparams);
        });

        if (all_db_profiles) {
            search_profiles_vs_db(db, dprofs, &drec0, active_d, db, mat, model, pparams,
                                  cfg.psi_gap, ka_psi, cfg.psi_null2_w, cfg.psi_recruit_ev,
                                  d_kidx, pf_d, false, 200, 200, cfg.max_recruits_d,
                                  dhits, &drec1, threads);
            parallel_for_strided(active_d.size(), threads, [&](size_t idx, int) {
                uint32_t ti = active_d[idx];
                dprofs[ti] = build_profile_from_alignments(db[ti], db, drec1[ti], model, pparams);
            });
        } else {
            drec1 = std::move(drec0);
        }
        // Release unused target PSSM buffers before profile-profile rounds to save RAM.
        for (uint32_t ti : active_d) {
            std::vector<int16_t>().swap(dprofs[ti].pssm);
        }

        // Stage 4: Smooth 2D empirical calibration for profile-profile E-values.
        std::vector<Profile> cal_pool;
        cal_pool.reserve(std::min<size_t>(active_d.size(), 1200));
        size_t stride = std::max<size_t>(1, active_d.size() / 1200);
        for (size_t i = 0; i < active_d.size() && cal_pool.size() < 1200; i += stride) {
            cal_pool.push_back(dprofs[active_d[i]]);
        }
        BinnedCalib2D bc = calibrate_pp_2d(cal_pool, model, ppp_score, ka_psi, 400, 20261221u);
        const CalibResult fixed_ss = bc.ss;

        // Stage 5: Iterative profile-profile refinement (HHblits-style, LOO + stricter recruitment comp bias).
        std::vector<std::vector<Hit>> dhits_next(nd);
        std::vector<std::vector<RecruitedAln>> qrec_cur = std::move(qrec1);
        std::vector<std::vector<RecruitedAln>> drec_cur = std::move(drec1);

        for (int r = 0; r < db_pp_rounds; ++r) {
            std::vector<std::vector<RecruitedAln>> qrec_new(nq), drec_new(nd);
            run_pp_pass(queries, qprofs, &qrec_cur, all_q_idx, db, dprofs, &drec_cur,
                        qhits, model, pparams, ppp_score, ppp_recruit, bc,
                        q_pp_cand, 0.5, cfg.pp_recruit_ev, cfg.max_recruits_q, false, nullptr,
                        qhits_next, &qrec_new, threads);
            run_pp_pass(db, dprofs, &drec_cur, active_d, db, dprofs, &drec_cur,
                        dhits, model, pparams, ppp_score, ppp_recruit, bc,
                        db_pp_cand, 0.5, cfg.pp_recruit_ev, cfg.max_recruits_d, true, nullptr,
                        dhits_next, &drec_new, threads);

            qhits.swap(qhits_next);
            dhits.swap(dhits_next);
            qrec_cur.swap(qrec_new);
            drec_cur.swap(drec_new);

            parallel_for_strided(nq, threads, [&](size_t qi, int) {
                qprofs[qi] = build_profile_from_alignments(queries[qi], db, qrec_cur[qi], model, pparams);
            });
            parallel_for_strided(active_d.size(), threads, [&](size_t idx, int) {
                uint32_t ti = active_d[idx];
                dprofs[ti] = build_profile_from_alignments(db[ti], db, drec_cur[ti], model, pparams);
                std::vector<int16_t>().swap(dprofs[ti].pssm);
            });

            cal_pool.clear();
            for (size_t i = 0; i < active_d.size() && cal_pool.size() < 1200; i += stride) {
                cal_pool.push_back(dprofs[active_d[i]]);
            }
            bc = calibrate_pp_2d(cal_pool, model, ppp_score, ka_psi, 400, 20261300u + static_cast<uint32_t>(r) * 31u);
            bc.ss = fixed_ss;
        }

        // Optional consensus-sequence augmentation to pull remote hits into final PP candidate pool.
        size_t final_cand = final_pp_topk;
        if (all_db_profiles && nd <= 6000) {
            std::vector<Sequence> db_cons(nd);
            parallel_for_strided(nd, threads, [&](size_t ti, int) {
                db_cons[ti].seq = profile_consensus(dprofs[ti], model);
            });
            augment_with_consensus(queries, qprofs, db, db_cons, cfg.psi_gap, ka_psi,
                                   pparams.score_scale, cfg.consensus_aug_topk, qhits, threads);
            final_cand = final_pp_topk + cfg.consensus_aug_topk;
        }

        // Final profile-profile scoring pass.
        std::vector<std::vector<Hit>> final_hits(nq);
        run_pp_pass(queries, qprofs, &qrec_cur, all_q_idx, db, dprofs, &drec_cur,
                    qhits, model, pparams, ppp_score, ppp_recruit, bc,
                    final_cand, 0.0, cfg.pp_recruit_ev, cfg.max_recruits_q, false, nullptr,
                    final_hits, nullptr, threads);

        // Stage 6: Format, sort deterministically, and write output TSV.
        format_and_write_output(out_path, queries, db, final_hits, threads);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cairnseek error: %s\n", e.what());
        return 1;
    }
}
