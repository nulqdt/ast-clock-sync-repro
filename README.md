# Reproducibility Package: Recovery–Precision Tradeoffs in Distributed Inter-Satellite Clock Synchronization

This repository provides the simulation source code, frozen experimental protocols, deterministic seed schedules, summary datasets, data-integrity manifests, and figure-generation scripts accompanying the article *"When Protection Impedes Correction: Recovery–Precision Tradeoffs in Distributed Inter-Satellite Clock Synchronization"*.

## Repository and DOI

- Repository: https://github.com/nulqdt/ast-clock-sync-repro
- DOI: https://doi.org/10.5281/zenodo.24902926

## Software Requirements

- **Python**: CPython 3.11+ (validated under CPython 3.13.9) with `numpy`, `scipy`, and `pandas` (`requirements.txt`).
- **MATLAB**: MATLAB R2024b (optional; used only to regenerate publication figures from the frozen summary CSV tables).

All file paths in the source scripts resolve relative to this repository root.

## Directory Layout

- `configs/` — Frozen experimental protocols, split definitions, parameter-selection criteria, and SHA-256 source/dependency digests (`final_study_design.json`, `final_study_freeze.json`).
- `src/` — Python simulation, product-preparation, mechanism-attribution, statistical-summary, and verification scripts, plus copies of the MATLAB figure scripts.
- `baseline/` — Core phase–drift observer modules referenced by the locked SHA-256 study design.
- `results_summary/` — Consolidated primary summary CSV tables, paired bootstrap intervals, verification receipts, and `Data_Manifest.csv` for direct inspection.
- `results/` — Complete structured summary CSVs and verification JSON receipts consumed by the statistical and figure scripts.
- `reports/Data_Manifest.csv` — Official URLs, target relative paths, byte lengths, and SHA-256 checksums for all required IGS, CODE, and GFZ input products.
- `figures/` — Final publication figure PDFs (`Fig1.pdf`–`Fig9.pdf`). Superseded v1 figure outputs and legacy scripts are retained in the private archive, not in this public package.

## Environment Setup

```sh
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Acquiring Official GNSS Orbit, Clock, and Metadata Products

Third-party GNSS orbit, clock, and satellite-metadata files are obtained directly from their official IGS, CODE (`https://www.aiub.unibe.ch/download/`), and GFZ (`https://isdc-data.gfz.de/`) repositories in accordance with provider terms of use. `reports/Data_Manifest.csv` specifies the exact URL, target path, file size, and SHA-256 digest for every input file.

To download and prepare the reserved-test inputs:

```sh
python src/download_manifest_inputs.py --scope formal
python src/prepare_final_products.py
```

The downloader verifies downloaded bytes against the SHA-256 digests recorded in `reports/Data_Manifest.csv` (use `--check` to validate pre-downloaded files, or `--metadata-only` to retrieve/check only the 2025 metadata file). The 2025 study and the 2026 external validation use distinct frozen IGS satellite metadata dependencies: the 2025 study requires **IGS release 2441** (`SHA-256: ac93d053eac7d8b08ce129b6af98667e1867296e1685417d38c081cd046558ae`), which `src/download_manifest_inputs.py` retrieves from the official IGS versioned archive (`https://files.igs.org/pub/station/general/old_sat_meta/igs_satellite_metadata_2441.snx`) into `data/raw/code_mgex_qc_sample/igs_satellite_metadata.snx` and verifies before accepting, whereas the 2026 study separately requires **IGS release 2446** (`src/download_external_2026_products.py`).

To download and prepare all development, validation, and matched-center sensitivity inputs:

```sh
python src/download_manifest_inputs.py --scope all
python src/prepare_development_products.py
python src/prepare_validation_products.py
python src/prepare_matched_products.py
```

## Running Tests, Simulations, and Verification

Run the analytical unit and stratified-bootstrap verification checks (no external product downloads required):

```sh
python src/test_formal_study.py
```

Run a single shared input (55 method–network outputs) as a quick execution check:

```sh
python src/run_final_study.py --limit 1 --workers 1
```

Reproduce and verify the complete reserved-date study (1,200 shared inputs; 66,000 method outputs) and matched CODE/GFZ sensitivity study (1,680 outputs):

```sh
python src/run_final_study.py --workers 4
python src/run_final_study.py --verify --workers 4
python src/summarize_final_study.py
python src/run_matched_center_study.py --workers 4
python src/run_matched_center_study.py --verify --workers 4
```

The `--verify` mode recomputes arrays and summary metrics within relative tolerance `1e-10` and absolute tolerance `1e-11` against the registered SHA-256 records. Even without regenerating multi-gigabyte `.npz` trajectory archives, the shipped summary CSVs in `results/` and `results_summary/` support direct recalculation of table group aggregates, conditional re-loss (`src/compute_conditional_reloss.py`), and all 9 Table S18 date-cluster 95% CIs, Holm–Bonferroni `p`-values, and exact `2^20` sign-flip tests (`src/reproduce_2026_statistics.py`, assuming approximate symmetry and conditional independence across the 20 dates separated by 14–17 days), whereas regenerating per-run epochwise traces or within-run temporal quantiles requires re-running from raw/processed `.npz` inputs.

To regenerate the development mechanism-attribution records underlying Figure 6 after preparing development products:

```sh
python src/run_dynamic_development.py
python src/run_development_attribution.py
python src/diagnose_dynamic_development.py
python src/prepare_dynamic_plot_sources.py
```

## Constructive Extension, Adapted Baselines, and 2026 Validation

All 25 original SHA-256-locked baseline study source and configuration files remain byte-identical (`python src/test_formal_study.py` passes with zero checksum mismatches). The constructive observers, adapted comparison filters, and independent 2026 validation campaign are modularized separately:

- `src/constructive_observers.py` — Locked causal `bdsr` (Budget- and Drift-Safe Recovery: eliminates link history while isolating scalar drift confidence/normalization and retaining cross-channel `max(t_d, t_p)` residual gating alongside 3-point secant resets), `bdsr_async` (asynchronous fresh-epoch peer-buffer fallback, `W = 8` epochs), and `bdsr_async_plus` (coordinated quorum-gated switching to Track B `student_t_q0.001_a0.5` edge-state memory when short-gap spatial quorum coverage `q_bar < 0.50`), plus isolated causal OOSM sensitivity tracks. Network scheduling (`src/link_scheduler.py`) prioritizes oldest-last-served links first, breaking ties by distance and endpoint IDs.
- `src/external_sota_observers.py` — Adapted comparison filter implementations: Kalman-Consensus Information Filter (`dkcf`, adapted from Olfati-Saber 2009) and IRLS Huber Generalized M-Estimation Robust Distributed Information Filter (`rdif`, adapted from Gandhi & Mili 2010), tuned strictly on 2025 Development + Validation dates alongside `student_t_q0.001_a0.5` and `kalman_q0.001_a0.5` (`src/external_filter_observers.py`).
- `src/aerospace_metrics_helper.py` — Flight-reliability evaluation helpers (drift RMSE, worst-node post-fault p95 error, unconditional offline threshold re-exceedance, total outage duration, overlapping ADEV, and TDEV).
- `src/compute_conditional_reloss.py` — Secondary analysis script reading frozen `results_summary/external_2026_core_summary.csv` and exporting `results_summary/external_2026_conditional_reloss.csv` (re-exceedance count and conditional re-exceedance among attained runs, `NaN` when `attained_count == 0`).
- `src/reproduce_2026_statistics.py` — Standalone Table S18 statistical verifier reconstructing all 9 pre-specified 2026 hierarchical date-cluster 95% CIs (`10,000` resamples), Holm–Bonferroni `p`-values, and exact `2^20` sign-flip randomization `p`-values strictly from a single summary directory (`--summary-dir`, defaulting to `results_summary/`, reading `external_2026_by_date.csv`, `external_2026_rand_compound_by_date.csv`, and `external_2026_hierarchical_bootstrap_holm.csv` together to prevent mixing new and frozen summaries). Passing `--compare-frozen` additionally checks exact contrast-key agreement against `results_summary/external_2026_hierarchical_bootstrap_holm.csv` within explicit `1e-12` tolerance and exits non-zero on any missing/duplicate contrast, non-finite value, or out-of-tolerance difference.
- `src/frozen_historical/` — Byte-identical archival snapshots (`constructive_observers_v1_frozen_20251202.py`, `run_extension_study_v1_frozen_20251202.py`, `prepare_external_2026_products_frozen_20261203.py`) preserved to satisfy historical SHA-256 locks while active CLI scripts (`src/run_extension_study.py`, `src/prepare_external_2026_products.py`, `src/run_external_2026_study.py`, `src/run_reserved_2025_extended_methods.py`) remain fully self-contained inside this public directory.
- `src/run_extension_study.py` & `configs/extension_freeze.json` — Contract-bound 2025 reserved-date replay for the locked 2-method extension (`bdsr`, `bdsr_async`; `12,000` outputs over `1,200` paired inputs). Prints CLI help when run without arguments; `--check-contract` verifies freeze hashes and summary counts; `--run-full` replays shards/full outputs into `results/extension_repro/` by default; `--merge` aggregates shards in `--out-dir`; and `--overwrite-summaries` is required to modify `results_summary/`.
- `src/run_reserved_2025_extended_methods.py` — Reserved 2025 evaluation of `dkcf`, `rdif`, and `bdsr_async_plus` (`--run-full`), plus host-PC CPython runtime/RAM/payload profiling (`--cost-only`), defaulting outputs to `results/reserved_2025_extended_repro/` unless `--overwrite-summaries` is passed.
- `src/download_external_2026_products.py`, `src/prepare_external_2026_products.py`, `src/freeze_external_2026_study.py`, `src/run_external_2026_study.py` & `configs/external_2026_freeze.json` — Self-contained 2026 external campaign across 20 CODE MGEX dates (Jan–Oct 2026), 24-hour windows, 6-date matched CODE/GFZ sensitivity pairs, randomized multi-faults, and causal OOSM checks (`78,660` algorithm-run outputs; `results_summary/external_2026_*.csv`). `src/download_external_2026_products.py` downloads into `data/raw/external_2026/` by default, retrieving official versioned IGS satellite metadata release `2446` (`https://files.igs.org/pub/station/general/igs_satellite_metadata_2446.snx` with permanent official archive fallback at `https://files.igs.org/pub/station/general/old_sat_meta/igs_satellite_metadata_2446.snx`, saved locally as `igs_satellite_metadata_2026.snx`); `--check` enforces strict completeness and SHA-256 verification across all 53 files (exiting non-zero on missing files or checksum mismatches), while `--check-partial` explicitly checks whichever files are present and labels incomplete folders as partial. `src/prepare_external_2026_products.py` builds `data/processed/external_2026_{4h,24h,matched}/` (and supports `--dates` / `--only-4h` for minimal smoke preparation). Running `src/run_external_2026_study.py` with no flags prints CLI options: `--check-manifests` verifies frozen SHA-256 digests and summary completeness without trajectory replay; `--smoke-replay` runs single-case causal replay on prepared `.npz` files without modifying summaries; and `--run-full` replays all `78,660` outputs—including `external_2026_rand_compound_by_date.csv`—into `results/external_2026_repro/` by default (`--overwrite-summaries` required to overwrite `results_summary/`). Exploratory 2025 within-record switching, LWW-Bitset dissemination, and Track B→A handoff diagnostics live in internal archive validation scripts and were not executed in the frozen 2026 validation.
- `src/test_constructive_and_external.py` — Standalone causal invariance, boundary-safety, quorum-gating, and adapted baseline regression suite (auto-falls back to a synthetic 30-satellite MEO test product when no external 2025 Dev `.npz` directory is supplied via `--dev-dir`).

### Part A — Checks Using Shipped Summaries and Manifests (No Product Download Required)

Run these unit, contract, manifest, derived-summary, and statistical verification commands directly from the package root. All commands below are **read-only** except `python src/compute_conditional_reloss.py`, which reads `results_summary/external_2026_core_summary.csv` and writes the derived secondary table `results_summary/external_2026_conditional_reloss.csv`:

```sh
python src/test_formal_study.py
python src/test_constructive_and_external.py
python src/compute_conditional_reloss.py          # writes results_summary/external_2026_conditional_reloss.csv
python src/reproduce_2026_statistics.py
python src/run_extension_study.py --check-contract
python src/run_external_2026_study.py --check-manifests
```

### Part B — Numerical Replay Workflow Requiring Prepared 2026 Input Products

Third-party 2026 CODE MGEX, GFZ Final, and IGS SINEX products (and prepared `.npz` arrays derived from them) are not redistributed in this package. Readers should run the download (`src/download_external_2026_products.py`) and preparation (`src/prepare_external_2026_products.py`) scripts first to generate local prepared `.npz` inputs, then run replay commands using either the package-relative default `data/processed/` or by passing their local prepared directory explicitly via `--proc-dir <LOCAL_PREPARED_DIR>`:

```sh
# 1. Download the 53 official 2026 products (including versioned IGS metadata release 2446) into data/raw/external_2026/
python src/download_external_2026_products.py

# 2. Verify complete input presence and frozen SHA-256 digests (exits non-zero if any file is missing or mismatched;
#    use --check-partial for an explicitly labeled partial check on a subset of local files)
python src/download_external_2026_products.py --check

# 3. Prepare processed 4h, 24h, and matched CODE/GFZ .npz arrays in data/processed/
python src/prepare_external_2026_products.py

# 4. Run a fast single-case read-only smoke replay (writes no files)
python src/run_external_2026_study.py --smoke-replay --date 2026-01-10 --system galileo --scenario clock_jump --network T0_geometry --rep 0 --methods bdsr rdif

# 5. (Optional, computationally intensive) Replay the full 78,660-output campaign into an isolated directory and verify all 9 Table S18 contrasts
python src/run_external_2026_study.py --run-full --out-dir results/external_2026_repro --workers 12
python src/reproduce_2026_statistics.py --summary-dir results/external_2026_repro --compare-frozen
```

Minimal single-date clean-directory smoke check (downloads only IGS release `2446` + `2026-01-10` CODE ORB/CLK into isolated directories without altering `results_summary/`):

```sh
python src/download_external_2026_products.py --dates 2026-01-10 --skip-gfz --raw-dir data/raw/smoke_2026
python src/download_external_2026_products.py --check-partial --raw-dir data/raw/smoke_2026
python src/prepare_external_2026_products.py --dates 2026-01-10 --only-4h --raw-dir data/raw/smoke_2026 --proc-dir data/processed/smoke_2026 --manifest-out data/processed/smoke_2026/manifest_smoke.csv
python src/run_external_2026_study.py --smoke-replay --proc-dir data/processed/smoke_2026 --date 2026-01-10 --system galileo --scenario clock_jump --network T0_geometry --rep 0 --methods bdsr rdif
```

- **Versioned IGS metadata source**: Distinct from the 2025 study's frozen IGS release `2441` dependency (`src/download_manifest_inputs.py`), the frozen 2026 campaign requires official IGS satellite metadata release `2446` (`igs_satellite_metadata_2446.snx`, SHA-256 `189274f65f8a512f5ccca9a7e86966d1e727bb3645fe9247d8e03244f255b96c`, saved locally as `igs_satellite_metadata_2026.snx`). `src/download_external_2026_products.py` fetches this versioned file from `https://files.igs.org/pub/station/general/igs_satellite_metadata_2446.snx` and falls back automatically to the permanent official IGS archive `https://files.igs.org/pub/station/general/old_sat_meta/igs_satellite_metadata_2446.snx`, enforcing exact SHA-256 verification rather than relying on the periodically overwritten unversioned `igs_satellite_metadata.snx` URL.
- **Optional `--proc-dir` override**: Both `src/prepare_external_2026_products.py` and `src/run_external_2026_study.py` accept `--proc-dir PATH` if processed products are stored outside `data/processed/`. The specified directory must contain `external_2026_4h/<YYYYMMDD>_<system>.npz` (required for `--smoke-replay` and 4 h suites), plus `external_2026_24h/<YYYYMMDD>_<system>.npz` and `external_2026_matched/<YYYYMMDD>_<system>.npz` for `--run-full`.

## Regenerating Figures

In MATLAB R2024b, run `src/render_v2_figures.m` (`render_v2_figures`) from the package root (`src/` on path) to generate the current manuscript Figures 1–9 (`Fig1.pdf`–`Fig9.pdf`) directly into `figures/` using public `results_summary/` CSVs without requiring internal archive paths:

```matlab
addpath('src');
render_v2_figures;
```

Manuscript figure correspondence (`Fig1.pdf`–`Fig9.pdf`):
- **Figure 1**: `Fig1.pdf` — Time-isolated 2025/2026 verification architecture, coordinated quorum-gated `BDSR-Async+` framework, and post-confirmatory extensions
- **Figure 2**: `Fig2.pdf` — Reference-clock-product-driven drift-dipole regimes across 12 dates, nominal E14/E11 collapse, and semi-synthetic Galileo interventions
- **Figure 3**: `Fig3.pdf` — Theoretical verification: post-jump phase contraction, drift contraction with joint reset, and Theorem 2 lag error bounds with per-age sample counts (`n = 1` non-representative boundary at `tau = 8`)
- **Figure 4**: `Fig4.pdf` — 2025 reserved-set comparison across all 11 methods (`T0` confirmation, mixed-stress RMSE, 8-scenario heatmap across `Normal`/`Het-5`/`Step`/`Freq`/`Bias-5s`/`Burst`/`Blk-70%`/`Mixed`, `T1/4` attainment)
- **Figure 5**: `Fig5.pdf` — Non-monotonic Dev/Val component ablation, sensitivity to Huber threshold `kappa`, and parameter sensitivity plateaus
- **Figure 6**: `Fig6.pdf` — Constrained scheduling (`T1/1`, `T2/4`, `T2/1`), state-memory vs. finite differences, coordinated vs. post-confirmatory LWW-Bitset switching & bumpless handoff (`Step` vs. `Mixed`), and causal OOSM sensitivity
- **Figure 7**: `Fig7.pdf` — 2026 independent 20-date generalization across months, randomized multi-faults, hierarchical bootstrap 95% CIs (`Step`/`Mixed`/`Norm`), and 2025–2026 consistency
- **Figure 8**: `Fig8.pdf` — 24-hour continuous tracking stability, overlapping `TDEV(tau)` up to 7,200 s, and 6-date CODE vs. GFZ cross-center sensitivity
- **Figure 9**: `Fig9.pdf` — 2026 aerospace reliability (`worst-node p95`, outage duration, unconditional re-loss, drift RMSE) and 2025 host-PC CPython compute/RAM budget (not flight HW)

## Third-Party Dataset Redistribution and Terms Audit

This public reproducibility package **does not redistribute** any raw third-party GNSS orbit/clock/metadata files (`.CLK.gz`, `.SP3.gz`, `.snx`), nor any processed trajectory arrays (`.npz`) derived from them, nor any third-party publisher PDFs. Converting raw `.CLK`/`.SP3` products into `.npz` trajectories does not confer independent redistribution permission; all raw and processed third-party inputs are retained privately in the authors' essential research archive, while this public package provides only original simulation/analysis code, frozen manifests/SHA-256 checksums, original aggregate summary tables, original figures, and official retrieval/preparation scripts.

Each external dataset was audited individually on **2026-12-06** (no account registration or credentials are required for the public HTTPS endpoints used below; users must comply with each provider's applicable terms of use):

| Provider | Product & Version | Official Source & Terms / DOI URL | Attribution Requirement | Redistribution Status | Public Package Decision |
|---|---|---|---|---|---|
| **GFZ** (Helmholtz Centre Potsdam) | `GFZ0OPSFIN` Operational Final Orbits & Clocks (2025 & 2026) | Source: `https://isdc-data.gfz.de/gnss/products/final/`<br>DOI & Terms: `https://doi.org/10.5880/GFZ.1.1.2020.002` (`CC BY 4.0`, `https://creativecommons.org/licenses/by/4.0/`) | Cite Männel et al. (2020), *GFZ final product series for the International GNSS Service (IGS)*, GFZ Data Services, DOI `10.5880/GFZ.1.1.2020.002`, link license, and indicate changes | **Redistribution explicitly permitted** (under CC BY 4.0) | **Excluded** (raw & derived `.npz` retained privately; download & verify via official scripts and SHA-256 manifests) |
| **CODE / AIUB** (University of Bern) | `COD0MGXFIN` MGEX Final Orbits & Clocks (2025 & 2026) | Source: `https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/`<br>Embedded Header DOI: `https://doi.org/10.48350/197028` (BORIS Portal; earlier MGEX series `https://doi.org/10.7892/boris.75882`) | Cite Dach et al. (2024), *CODE product series for the IGS MGEX project*, AIUB, DOI `10.48350/197028` (and Prange et al. 2016, DOI `10.7892/boris.75882`) | **Permission unresolved** (open scientific access with mandatory DOI citation; no unambiguous verbatim third-party redistribution license clause verified directly in product headers or AIUB download directory) | **Excluded** (retained privately; download & rebuild deterministically via `src/download_manifest_inputs.py`, `src/download_external_2026_products.py`, and `src/prepare_*.py`) |
| **IGS** (International GNSS Service) | Satellite Metadata SINEX: **release 2441** (2025 study) & **release 2446** (2026 study) | Sources: `https://files.igs.org/pub/station/general/old_sat_meta/igs_satellite_metadata_2441.snx`; `https://files.igs.org/pub/station/general/igs_satellite_metadata_2446.snx` (archive fallback `old_sat_meta/igs_satellite_metadata_2446.snx`)<br>Terms & Spec: `https://www.igs.org/wp-content/uploads/2020/09/IGS-Data-and-Product-Disclaimer-and-Terms-of-Use-200805.pdf`, `https://igs.org/data-access/`, `https://doi.org/10.57677/metadata-sinex` | Acknowledge IGS and cite Steigenberger & Montenbruck (2024), *IGS Satellite Metadata File Description* v1.10, DOI `10.57677/metadata-sinex` | **Permission unresolved** (open public access under IGS Disclaimer and Terms of Use; no explicit verbatim third-party redistribution license tag in SINEX headers) | **Excluded** (retained privately; retrieved & SHA-256-verified from official versioned URLs) |
| **Derived Processed Inputs** | Prepared 2025 & 2026 `.npz` trajectory arrays (`data/processed/...`) | Built locally by `src/prepare_development_products.py`, `src/prepare_validation_products.py`, `src/prepare_final_products.py`, `src/prepare_matched_products.py`, `src/prepare_external_2026_products.py` | Inherits source attribution of CODE/AIUB, GFZ, and IGS | **Permission unresolved** (inherits unresolved redistribution terms of CODE/IGS source products) | **Excluded** (0 `.npz` files shipped; deterministically rebuilt from official downloads and verified against SHA-256 digests in `reports/Data_Manifest.csv` and `configs/external_2026_products.csv`) |

*(Note on frozen provenance manifests: `configs/external_2026_products.csv` and `src/frozen_historical/prepare_external_2026_products_frozen_20261203.py` retain historical local path strings strictly to preserve frozen SHA-256 locks in `configs/external_2026_freeze.json`. All active CLI scripts resolve exclusively relative to this package root via `data/raw/external_2026/` and `data/processed/` or explicit `--raw-dir`/`--proc-dir` flags.)*

## License and License Boundaries

- **Original source code**: Released under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Original summary datasets and figures**: Original aggregate summary tables (`results/`, `results_summary/`) and original manuscript figures (`figures/Fig1.pdf`–`Fig9.pdf`) are released under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** (`https://creativecommons.org/licenses/by/4.0/`).
- **Third-party data boundary**: Third-party GNSS products (IGS, CODE/AIUB, GFZ), publisher PDFs, and any other externally sourced materials remain governed solely by their respective provider terms and are **not** covered by the MIT or CC BY 4.0 licenses above.

> See [`NOTICES.md`](NOTICES.md) for the exact scope of each license and the third-party notice.
