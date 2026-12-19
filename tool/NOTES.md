# CairnSeek

## Algorithm

CairnSeek (v1.0.1) is an original, pure C++17 protein homology search tool combining SIMD-accelerated affine-gap Smith-Waterman alignment, composition-based bias correction, iterative local-segment profile construction (PSI-BLAST style), iterative profile-profile refinement (HHblits style) with leave-one-out self-inclusion protection, multi-domain alignment bridge trimming, and runtime empirical 2D extreme-value E-value calibration.

### Sequence scoring and SIMD alignment
- Sequences are ingested as a 21-symbol alphabet (20 standard amino acids in NCBI order plus `X` for ambiguous/unknown residues; lowercase normalized; `*` and `-` ignored).
- Pairwise sequence scoring uses the published 20x20 integer BLOSUM62 substitution matrix (Henikoff & Henikoff, 1992) with affine gap penalties (`gap_open = 11`, `gap_extend = 1`; length-`k` gap costs `-(11 + k)`). Smoothed database amino acid frequencies are computed directly from the input target database, and exact ungapped Karlin-Altschul `(lambda, H)` are solved numerically via Newton-Raphson (Karlin & Altschul, 1990). Standard BLOSUM62 gapped parameters `(lambda = 0.267, K = 0.041, H = 0.140)` (Altschul et al., 1997) govern the initial profile-sequence rounds, with target-length-aware Altschul-Gish (1996) edge correction (`E = K * m_eff * t_eff * N_db * exp(-lambda * S)`).
- Fast screening uses a runtime-dispatched AVX2 striped `int16_t` Gotoh (1982) Smith-Waterman kernel (Farrar, 2007) with saturating arithmetic, an exact lazy-F loop including `E` maintenance when wrapped F-gaps raise `H`, automatic fallback to exact `int32_t` scalar Gotoh DP if score reaches the saturation threshold (`>= 30000`), and a portable scalar fallback when AVX2 is unavailable.

### Scalable prefiltering
- When exact search exceeds deterministic compute budgets (`|Q| * db_total_aa > 2.5e9` for query-to-database, or `|DB| * db_total_aa > 1.6e9` for database-to-database), CairnSeek builds an inverted 4-mer index (`20^4 = 160,000` buckets, skipping homopolymers and over-populated buckets) and performs branch-and-bound neighbor 4-mer generation from either the raw sequence (BLOSUM62) or the query PSSM, accumulating nearby-diagonal (`|delta_diag| <= 2`) hits. Ultra-short or zero-hit queries fall back to scanning up to the first 256 targets.
- Target profile construction is performed for all database sequences when `|DB| <= 10,000` and `|Q| * |DB| <= 8e7`; otherwise it runs lazily on the sorted unique union of query candidate targets.

### Compositional bias correction and iterative profiles
- During PSI rounds (query rounds 0->1->2; database rounds 0->1->2 when building all target profiles, or 0->1 when lazy), top candidates whose raw E-value could plausibly land near recruitment or top output (`ev <= max(20 * recruit_ev, 2.0)`, or within the top 12/20) are re-aligned with exact traceback and scored with a HMMER3-style `null2` compositional bias penalty (Eddy, 2008) computed from the aligned query PSSM columns (`weight = 1.0`, `alpha_prior = 1.0`).
- Local profiles are built strictly from aligned residue columns (`min_aln_cols = 20`, Shannon entropy `>= 1.8` bits on both query and target aligned segments), weighted by pairwise 80% identity cluster redundancy counts blended with Henikoff & Henikoff (1994) position-based sequence weights, and regularized with matrix-induced target-frequency pseudocounts (`beta_pseudo = 4.0`, `alpha = max(0, neff - 1)`) (Altschul et al., 1997). When `neff = 1`, column scores reduce continuously to the base substitution matrix. Recruit lists are capped deterministically (`160` per query, `128` per target) sorted by `(evalue, target_id)`.
- Iterative profile-profile refinement aligns query and target profiles using the HHsearch log-sum-odds column score `S(i, j) = (1 / lambda_u) * ln(sum_a p_q(i, a) * p_t(j, a) / bg(a))` (Soding, 2005) with soft profile gap penalties (`gap_open = 9.0`, `gap_extend = 0.5`), position-specific gap-open modulation using column non-gap occupancy (`floor = 0.5`), and global profile compositional bias centering (`weight = 0.7`).
- Runtime-dispatched AVX2+FMA 24-float padded dot products and a branchless cubic-minimax `fast_logf` accelerate the score-only DP pass (with a portable scalar fallback). For strong hits (`ev_raw <= 10.0`) and recruitment alignments, CairnSeek performs local traceback with:
  1. **Multi-domain bridge trimming**: unaligns any residue position not covered by a 19-column sliding window of mean adjusted score `> 0.15`, suppressing alignment bleed across inter-domain linkers into unrelated partner domains.
  2. **Hybrid local excess compositional bias correction (`comp_mode = 3`)**: subtracts any positive aligned-segment composition bias exceeding the global profile bias already removed in DP.
  3. **Aligned-segment effective depth (`aln_neff`)**: computes local mean `neff` over `[q_start..q_end]` and `[t_start..t_end]` for E-value lookup, preventing a deep domain from mis-calibrating an unrelated singleton domain on the same protein.
- **Leave-one-out (LOO) self-inclusion protection**: whenever evaluating `(q, t)` in either PSI or profile-profile passes, if `t` was recruited into `q`'s profile (or `q` into `t`'s profile), the partner is excluded and that profile is rebuilt for the pair, preventing circular self-amplification of borderline decoys.
- For `|DB| <= 6,000` with full target profiles, a fast AVX2 `int16_t` profile-vs-consensus sequence screen (`top 400`) pulls additional remote candidates into the final profile-profile pass (`1,200 + 400 = 1,600` candidates max).

### Empirical 2D E-value calibration and output ranking
- After database profiles are built and after each profile-profile refinement round, CairnSeek deterministically samples column-shuffled profile pairs (`400` pairs per cell, fixed PRNG seeds) from shallow (`neff <= 1.08`) and deep (`neff >= 2.0`) database profiles to fit trimmed Gumbel extreme-value `(lambda, K)` parameters for `(shallow x shallow)`, `(shallow x deep)`, and `(deep x deep)` cells (with `shallow x shallow` cached across rounds). Pairs smoothly bilinearly interpolate `(lambda, ln K, H)` in normalized `(ln neff_q, ln neff_t)`.
- Final outputs exclude self hits (`target_id == query_id`), format `evalue` as `%.6e` (clamped finite, `>= 0`) and `bitscore` as `%.4f`, re-sort strictly on the formatted keys `(fmt_evalue asc, fmt_bitscore desc, target_id asc)` for guaranteed contract monotonicity and thread-count-independent determinism, deduplicate by target index, and emit hits up to `E <= 100.0` (emitting at least `min(n_nonself, 20)` hits per query so no query is silently dropped on sparse inputs) capped at `4,000` hits per query.

## Workflow

Inputs: `<queries.faa>` (FASTA query proteins), `<db.faa>` (FASTA target proteins), `<out.tsv>` (output TSV path), and `<threads>` (CPU thread count, clamped `>= 1`).

Entrypoints:
- `build.sh`: locates `g++` (preferring `PATH`, falling back to `/opt/nbb-agent-env/bin/g++`) and compiles all C++17 translation units with `-O3 -std=c++17 -pthread -Wall -Wextra -Wpedantic` into `bin/cairnseek` inside the tool directory copy. No `-march=native` is used; SIMD kernels use runtime CPU dispatch (`__builtin_cpu_supports`).
- `run.sh`: validates argument count, triggers `build.sh` only if `bin/cairnseek` is absent, ensures the output parent directory exists, and runs `exec "$BIN" "$1" "$2" "$3" "$4"`.

Stages and source files:
1. **FASTA ingestion** (`src/fasta.hpp`, `src/fasta.cpp`): parses both FASTA files, extracts the first whitespace-delimited header token as ID, normalizes case, and encodes residues into `0..20`.
2. **Matrix and background setup** (`src/matrix.hpp`, `src/matrix.cpp`, `src/compbias.hpp`, `src/compbias.cpp`): loads BLOSUM62, verifies symmetry, computes smoothed empirical database amino acid frequencies, solves ungapped Karlin-Altschul `(lambda, H)`, and builds the conditional substitution model `P(a | b)` (`src/profile.hpp`, `src/profile.cpp`).
3. **Optional 4-mer inverted index** (`src/prefilter.hpp`, `src/prefilter.cpp`): builds the 4-mer postings index and `O(1)` ID-to-index map whenever query or database search exceeds exact SW compute budgets.
4. **Iterative PSI-BLAST-style profile building** (`src/align.hpp`, `src/align.cpp`, `src/compbias.cpp`, `src/profile.cpp`, `src/main.cpp`): runs strided deterministic parallel worker loops for query rounds 0->1->2 and database rounds 0->1(->2), refining top candidates with exact traceback, LOO, and `null2` compositional bias correction, then releases unused target PSSM buffers.
5. **2D empirical Gumbel calibration** (`src/stats.hpp`, `src/stats.cpp`): calibrates `(lambda, K, H)` for `(shallow x shallow)`, `(shallow x deep)`, and `(deep x deep)` profile-profile pairs using fixed-seed column-shuffled profiles.
6. **Iterative profile-profile refinement and consensus augmentation** (`src/pp_align.hpp`, `src/pp_align.cpp`, `src/main.cpp`): runs deterministic `HHblits`-style refinement rounds (`2` when `|DB| <= 4,000` and `|Q|*|DB| <= 2e7`, `1` when `|DB| <= 25,000` and `|Q|*|DB| <= 1.2e8`, `0` on larger workloads) with LOO, bridge trimming, and hybrid excess compositional bias; optionally augments final candidates with AVX2 profile-vs-consensus screening (`|DB| <= 6,000` and full target profiles); and performs the final profile-profile scoring pass.
7. **Formatting and output** (`src/main.cpp`): formats values prior to sorting, enforces uniqueness and per-query cap (`4,000`), and writes four tab-separated columns (`query_id`, `target_id`, `evalue`, `bitscore`) in contiguous query blocks to `<out.tsv>`.

Output: `<out.tsv>`.

## References

- Smith, T. F., & Waterman, M. S. (1981). Identification of common molecular subsequences. *Journal of Molecular Biology*, 147(1), 195-197.
- Gotoh, O. (1982). An improved algorithm for matching biological sequences. *Journal of Molecular Biology*, 162(3), 705-708.
- Karlin, S., & Altschul, S. F. (1990). Methods for assessing the statistical significance of molecular sequence features by using general scoring schemes. *Proceedings of the National Academy of Sciences*, 87(6), 2264-2268.
- Henikoff, S., & Henikoff, J. G. (1992). Amino acid substitution matrices from protein blocks. *Proceedings of the National Academy of Sciences*, 89(22), 10915-10919.
- Henikoff, S., & Henikoff, J. G. (1994). Position-based sequence weights. *Journal of Molecular Biology*, 243(4), 574-578.
- Altschul, S. F., & Gish, W. (1996). Local alignment statistics. *Methods in Enzymology*, 266, 460-480.
- Altschul, S. F., Madden, T. L., Schaffer, A. A., Zhang, J., Zhang, Z., Miller, W., & Lipman, D. J. (1997). Gapped BLAST and PSI-BLAST: a new generation of protein database search programs. *Nucleic Acids Research*, 25(17), 3389-3402.
- Yu, Y. K., & Altschul, S. F. (2005). The construction of amino acid substitution matrices for the comparison of proteins with non-standard compositions. *Bioinformatics*, 21(5), 902-911.
- Soding, J. (2005). Protein homology detection by HMM-HMM comparison. *Bioinformatics*, 21(7), 951-960.
- Farrar, M. (2007). Striped Smith-Waterman speeds database searches six times over other SIMD implementations. *Bioinformatics*, 23(2), 156-161.
- Eddy, S. R. (2008). A probabilistic model of local sequence alignment that simplifies statistical significance estimation. *PLoS Computational Biology*, 4(5), e1000069.
- Remmert, M., Biegert, A., Hauser, A., & Soding, J. (2012). HHblits: lightning-fast iterative protein sequence searching by HMM-HMM alignment. *Nature Methods*, 9(2), 173-175.
- Hauser, M., Steinegger, M., & Soding, J. (2016). MMseqs software suite for fast and deep clustering and searching of large protein sequence sets. *Bioinformatics*, 32(9), 1323-1330.
- Steinegger, M., & Soding, J. (2017). MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026-1028.

## Development results

All measurements were collected in the 8-thread CPU development environment (AMD EPYC 7543, `g++` conda-forge 15.3.0, AVX2+FMA available) using `../score.py` and a fresh build copy outside `search/`. Development data: `../dev/mini-v2/` (250 queries, 2,700 DB sequences: 1,350 real across 452 families / 220 superfamilies / 125 folds, 1,350 composition-matched decoys; oracle ceiling 1.0 across all four AUC1 levels).

### Exact commands (final CairnSeek v1.0.1)
```bash
rm -rf build_test/fresh_v101 && mkdir -p build_test/fresh_v101
cp -r search build_test/fresh_v101/search
build_test/fresh_v101/search/build.sh
/usr/bin/time -f "wall_s=%e rss=%M" timeout 180 bash -c 'ulimit -v 16777216; build_test/fresh_v101/search/run.sh ../dev/mini-v2/queries.faa ../dev/mini-v2/db.faa out_v101_t8a.tsv 8'
/usr/bin/time -f "wall_s=%e rss=%M" timeout 180 bash -c 'ulimit -v 16777216; build_test/fresh_v101/search/run.sh ../dev/mini-v2/queries.faa ../dev/mini-v2/db.faa out_v101_t8b.tsv 8'
/usr/bin/time -f "wall_s=%e rss=%M" timeout 240 bash -c 'ulimit -v 16777216; build_test/fresh_v101/search/run.sh ../dev/mini-v2/queries.faa ../dev/mini-v2/db.faa out_v101_t4.tsv 4'
cmp out_v101_t8a.tsv out_v101_t8b.tsv
cmp out_v101_t8a.tsv out_v101_t4.tsv
```
Synthetic stress datasets derived solely from `../dev/mini-v2/` (generated by `build_test/make_stress_tests.py`):
- `traps`: `mini-v2` DB plus 200 adversarial traps (100 exact reversed queries, 50 tandem 7-mer repeats, 50 homopolymer/di-repeat/C-L-N-biased sequences).
- `multidom`: 150 chimeric 2-domain queries (`real_A + 15-aa GSAGTP linker + unrelated real_B`) and `mini-v2` DB augmented with 200 `decoy[:120] + linker + real` fusions plus 50 decoy+C-rich-tail sequences.
- `large15k` / `large30k`: `mini-v2` queries against 15,000 / 30,000 DB sequences (original DB padded with shuffled decoys).

### Measured results on `../dev/mini-v2/` and synthetic stress tests

| Version / Case | Threads | Wall (s) | Max RSS (KiB) | `auc1_family` | `auc1_superfamily` | `auc1_fold` | `auc1_homolog` | `df_fam` | `cve_epq1` | `fpepq_e001` | `fpepq_e01` | `fpepq_e1` | `trap_frac` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.1.0 scalar SW baseline (`mini-v2`) | 8 | 5.28 | 42,916 | 0.4948 | 0.0486 | 0.0077 | 0.3873 | 0.5629 | 0.3615 | 0.268 | 1.092 | 10.696 | - |
| v0.1.0 AVX2 striped SW (`mini-v2`, byte-identical) | 8 | 0.50 | 43,660 | 0.4948 | 0.0486 | 0.0077 | 0.3873 | 0.5629 | 0.3615 | 0.268 | 1.092 | 10.696 | - |
| v0.9.0 (`beta=3`, `comp_mode=1`, `cw_rec=0.7/fin=0.5`) | 8 | 78.30 | 612,716 | 0.7194 | 0.2946 | 0.0473 | 0.6178 | 0.7428 | 0.5786 | 0.204 | 0.708 | 3.372 | - |
| v0.9.1 (+ pruned `null2` tracebacks, consensus priority) | 8 | 51.37 | 450,656 | 0.7209 | 0.3217 | 0.0374 | 0.6393 | 0.7599 | 0.5930 | 0.184 | 0.636 | 3.228 | - |
| v0.9.5 (`beta=4`, `comp_mode=3`, `aln_neff`, no fast skip) | 8 | 80.01 | 451,632 | 0.7121 | 0.3030 | 0.0423 | 0.6266 | 0.7440 | 0.5960 | 0.052 | 0.152 | 0.956 | - |
| **v1.0.1 final (`mini-v2`, run 1)** | 8 | **56.17** | **426,300** | **0.7169** | **0.3174** | **0.0358** | **0.6384** | **0.7497** | **0.5891** | **0.132** | **0.516** | **2.564** | - |
| v1.0.1 final (`mini-v2`, run 2) | 8 | 55.97 | 425,300 | (byte-identical to run 1) | - | - | - | - | - | - | - | - | - |
| v1.0.1 final (`mini-v2`, 4 threads) | 4 | 98.87 | 420,084 | (byte-identical to 8t run 1) | - | - | - | - | - | - | - | - | - |
| v1.0.1 final (`traps`, synthetic) | 8 | 56.92 | 463,300 | 0.7132 | 0.3135 | 0.0413 | 0.6342 | 0.7508 | 0.5999 | 0.064 | 0.248 | 1.424 | 0.040 |
| v1.0.1 final (`multidom`, synthetic) | 8 | 85.07 | 485,884 | 0.7327 | 0.1947 | 0.0209 | 0.6041 | 0.7719 | 0.5526 | 2.293 | 5.507 | 18.627 | - |
| v1.0.1 final (`large15k`, synthetic) | 8 | 62.50 | 897,692 | 0.6362 | 0.1472 | 0.0277 | 0.5175 | 0.6748 | 0.4998 | 0.000 | 0.056 | 0.524 | - |
| v1.0.1 final (`large30k`, synthetic) | 8 | 75.54 | 1,609,768 | 0.6080 | 0.1198 | 0.0140 | 0.4927 | 0.6505 | 0.4530 | 0.084 | 0.424 | 1.868 | - |

Additional final `mini-v2` (v1.0.1, 8 threads) metrics from `../score.py`:
- `cve_epq001`: `0.4719`, `cve_epq1`: `0.6339`, `file_evalue_monotone`: `true`, `max_reported_evalue`: `103.304` (fallback minimum 20 hits emitted for a query with fewer than 20 hits below `E = 100.0`), `queries_per_s`: `4.45` (`250 / 56.17 s`).
- Eligible counts: `n_queries = 250`, `n_eligible_homolog = 250`, `n_eligible_family = 143`, `n_eligible_superfamily = 134`, `n_eligible_fold = 168`.
- Total lines written: `63,214`.

### Key ablation and validation highlights
- **Target-length E-value + `null2` (single-seq BLOSUM62)**: `fpepq_e1` dropped from `10.696` to `1.392` (`fpepq_e001` `0.268 -> 0.096`, `cve_epq1` `0.3615 -> 0.3661`).
- **Iterative profiles + LOO + profile-profile**: `psi1_loo` (`fam=0.5774, sf=0.0877, hom=0.4626, cve=0.4518, e1=0.864`) -> `psi2_loo` (`fam=0.6059, sf=0.1133, hom=0.4923, cve=0.4818, e1=0.924`) -> `pp1_c0_loo` (`fam=0.6359, sf=0.1536, hom=0.5248, cve=0.4961, e1=0.460`) -> `pp2_c1_05` (`fam=0.6581, sf=0.1892, hom=0.5515, cve=0.5328, e1=0.184`).
- **Soft profile gaps (`9.0 / 0.5`), position-specific gaps, `beta_pseudo = 4.0`, and empirical 2D calibration**: on a uniform `comp_mode=1, cw=0.7, rec_ev=3e-4, r=2` ablation, `beta=4.0` (`fam=0.7083, sf=0.2700, cve=0.5812, e001=0.076`) outperformed both `beta=3.0` (`0.7060 / 0.2604 / 0.5718 / 0.160`) and `beta=5.0` (`0.7011 / 0.2659 / 0.5805 / 0.088`). Earlier `pp2_g10_05` (`0.6616 / 0.2003 / 0.0290`) and `pp2_psgap` (`0.6556 / 0.1838 / 0.0202`) beat `pp2_base` (`0.6534 / 0.1808 / 0.0195`).
- **Consensus augmentation + bridge trimming + `comp_mode=3`**: raised `multidom` `cve_epq1` from `0.4119` (v0.9.1) to `0.5526` (v1.0.1) and `traps` `cve_epq1` from `0.5612` to `0.6005` (`trap_first_fp_frac`: `0.052 -> 0.040`). Raising `max_recruits_q/d` from `80/64` (v1.0.0) to `160/128` (v1.0.1) restored `multidom` `auc1_family` from `0.6801` to `0.7327`.
- **Disjoint SCOPe-fold generalization check (MD5 parity split of primary fold on `mini-v2`, Fold A = 189 queries, Fold B = 61 queries)**: from v0.1.0 baseline to v0.9.6 (`beta=4.0`, bridge trimming, identical core to v1.0.1), Fold A improved `fam 0.4851 -> 0.7236`, `sf 0.0415 -> 0.3068`, `hom 0.3951 -> 0.6617`; Fold B improved `fam 0.5261 -> 0.6956`, `sf 0.0685 -> 0.3475`, `hom 0.3630 -> 0.5663`.
- **Determinism and edge cases**: verified byte-identical output between repeated 8-thread runs, between 4 and 8 threads on `mini-v2`, and between 1 and 16 threads on a synthetic edge-case suite (2-aa, all-`X`, `B/Z/J/U/O/X/*`, lowercase, CRLF, header descriptions, 3,000-aa sequence, queries disjoint from DB, nested nonexistent output directory, and nonzero exit on wrong argument count). Scalar-vs-AVX2 parity passed with `0` integer diff on SW (`745 == 745`) and `0.00e+00` float diff on profile-profile (`370.464539`).

### Unmeasured quantities
- Performance on hidden evaluation datasets (including real multi-domain Pfam38 twilight benchmarks, `pfam_neutral_capped_recall`, `auc1_cross_clan`, real benchmark `trap` sequences, and accession-based self-exclusion) was not measured because hidden evaluation data are unavailable during development.
- End-to-end scaling on massive databases (`> 30,000` target sequences or `|Q| * |DB| > 2e7`, including the `pair_work > 2e7` and `> 1.2e8` adaptive tiers) and runtime on non-AVX2 CPUs were not measured end-to-end; only parity of the scalar fallback kernel was tested.
- Runtime on `mini-v2` at `threads = 1` was not measured because it was omitted after confirming byte-identical `t4 == t8` determinism (`98.87 s` at 4t vs `56.17 s` at 8t) and `t1 == t16` on the edge-case suite.
- Direct head-to-head comparison against external reference tools (e.g., BLASTP, MMseqs2, HHblits, HMMER3) was not run in this session.
- Forward (log-sum-exp) alignment was tested in earlier ablations (`pp2_fwd` raised `auc1_fold` to `0.0339` vs `0.0195` but took `62.83 s` per pass and remained uncalibrated on E-value offset), and was excluded from the final pipeline.

## Limits

- CPU-only implementation declaring `[{"device": "cpu", "sequence_type": "protein"}]`; GPU execution and nucleotide inputs are not supported.
- **Accuracy vs. speed tradeoff**: iterative profile-profile refinement runs in ~56 s on `mini-v2` (8 threads), ~112x slower than single-pass AVX2 BLOSUM62 Smith-Waterman (0.50 s), in exchange for +0.222 `auc1_family`, 6.5x `auc1_superfamily`, 4.9x `auc1_fold`, +0.251 `auc1_homolog`, and +0.228 `cve_auc_epq1`.
- **Large-database sensitivity tradeoff**: when `|Q| * db_total_aa > 2.5e9`, `|DB| * db_total_aa > 1.6e9`, or `|Q| * |DB| > 2e7`, adaptive 4-mer prefiltering and reduced refinement rounds lower runtime and RAM at the cost of remote superfamily sensitivity.
- **Multi-domain profile contamination**: despite local-segment-only alignment, bridge trimming, `comp_mode=3`, and `aln_neff`, our synthetic `multidom` test still showed elevated `fpepq` (`e001 = 2.293`, `e1 = 18.627`) when identical 120-aa decoy segments were fused directly onto real domains in the DB while keeping the unlabeled decoy standalone. Real multi-domain proteins with promiscuous short repeats or domains can still produce cross-domain profile hits.
- **E-value calibration**: `mini-v2` `fpepq` values (`e001 = 0.132`, `e01 = 0.516`, `e1 = 2.564`) remain ~2.5x–13x above nominal expectations due to composition-matched decoys, non-independent multi-member families, and slight tail optimism from empirical Gumbel fitting of shuffled profiles.
- **Reversed/palindromic traps and cysteine-rich domains**: 4.0% of queries in the synthetic `traps` test hit a trap before a FP/end (mostly exact reversed queries or biased sequences).
- **No gap-state HMM transitions, secondary-structure modeling, or structural alphabet**: remote fold-level AUC1 (`0.0358` on `mini-v2`) remains limited by pure sequence information.
- **Single-host `same-accession` blindness**: self-exclusion removes matching sequence IDs only, since sequence accessions are not provided in FASTA input; identical/same-accession duplicates under distinct IDs count toward the 4,000-hit output budget.
- **No sequence-length guard against extreme inputs**: `int16_t` saturation falls back safely to `int32_t`, but `O(qlen * tlen)` memory during local traceback could grow large for extremely long alignments (tens of thousands of residues).
