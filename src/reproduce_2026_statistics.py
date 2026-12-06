"""Standalone reproduction of Table S18 hierarchical date-cluster bootstrap CIs,
Holm-Bonferroni adjusted p-values, and exact 2^20 date sign-flip randomization tests.

Reads strictly from a single summary directory (--summary-dir, default results_summary/)
so newly recomputed outputs are never mixed accidentally with frozen reference summaries:
  - <summary-dir>/external_2026_by_date.csv (8 core contrasts, 20 dates each)
  - <summary-dir>/external_2026_rand_compound_by_date.csv (Contrast 5, 20 dates)
  - <summary-dir>/external_2026_hierarchical_bootstrap_holm.csv (bootstrap reference in same dir)
  - configs/external_2026_freeze.json (statistical plan: seed=2026120301, n_boot=10000)

Notes on scope and assumptions:
  - Per-date mean paired differences across the 20 independent CODE MGEX dates allow exact
    reproduction of mean differences, hierarchical 10,000-draw cluster bootstrap 95% CIs,
    Holm-Bonferroni p-values, and all 2^20 = 1,048,576 exact sign-flip p-values (Table S18).
  - The exact sign-flip test assumes exchangeability (symmetry around zero under the sharp null)
    and independence of the 20 date-level paired differences.
  - Because raw 78,660-run per-trajectory arrays are omitted to keep repository size compact,
    per-run quantile recomputation inside randomized cells requires replaying the processed products.
"""
import argparse
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import json
from pathlib import Path
import numpy as np
import pandas as pd


PKG_ROOT = Path(__file__).resolve().parents[1]
KEY_COLS = ['network', 'scenario', 'method', 'comparator', 'metric']
VALUE_COLS = ['mean_diff', 'ci95_low', 'ci95_high', 'p_holm']
# Explicit numerical tolerance consistent with internal summary-recomputation checks.
TOL = 1e-12
METRIC_COL_MAP = {
    'tail_mean_rmse_ns': 'tail_mean_ns',
    'post_fault_mean_rmse_ns': 'post_mean_ns',
    'restricted_confirmation_s': 'restricted_confirmation_s',
    'offline_attained': 'attained_pct',
}


def _compare_against_reference(recomp: pd.DataFrame, ref_df: pd.DataFrame, label: str, tol: float = TOL):
    """Compare recomputed contrast statistics against a reference table strictly by contrast key."""
    req_cols = KEY_COLS + VALUE_COLS
    missing_cols = [c for c in req_cols if c not in ref_df.columns]
    if missing_cols:
        return False, float('nan'), float('nan'), float('nan'), [f'{label}: missing columns {missing_cols}']

    if ref_df.duplicated(subset=KEY_COLS).any():
        dups = ref_df[ref_df.duplicated(subset=KEY_COLS, keep=False)][KEY_COLS].to_dict('records')
        return False, float('nan'), float('nan'), float('nan'), [f'{label}: duplicate contrast keys {dups[:3]}']

    if recomp.duplicated(subset=KEY_COLS).any():
        return False, float('nan'), float('nan'), float('nan'), [f'{label}: duplicate contrast keys in recomputed table']

    expected_keys = set(tuple(x) for x in recomp[KEY_COLS].itertuples(index=False, name=None))
    ref_keys = set(tuple(x) for x in ref_df[KEY_COLS].itertuples(index=False, name=None))
    missing_keys = expected_keys - ref_keys
    extra_keys = ref_keys - expected_keys
    if missing_keys or extra_keys:
        msgs = []
        if missing_keys:
            msgs.append(f'{label}: missing contrasts ({len(missing_keys)}): {sorted(missing_keys)[:3]}')
        if extra_keys:
            msgs.append(f'{label}: unexpected extra contrasts ({len(extra_keys)}): {sorted(extra_keys)[:3]}')
        return False, float('nan'), float('nan'), float('nan'), msgs

    merged = recomp.merge(ref_df[req_cols], on=KEY_COLS, how='inner', suffixes=('', '_ref'), validate='one_to_one')
    if len(merged) != len(recomp):
        return False, float('nan'), float('nan'), float('nan'), [f'{label}: merged row count {len(merged)} != {len(recomp)}']

    # Verify all compared numerical values are finite
    for col in VALUE_COLS:
        vals_cur = pd.to_numeric(merged[col], errors='coerce').to_numpy(dtype=float)
        vals_ref = pd.to_numeric(merged[col + '_ref'], errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(vals_cur).all():
            return False, float('nan'), float('nan'), float('nan'), [f'{label}: non-finite recomputed values in {col}']
        if not np.isfinite(vals_ref).all():
            return False, float('nan'), float('nan'), float('nan'), [f'{label}: non-finite reference values in {col}']

    max_diff = float(np.max(np.abs(merged['mean_diff'].to_numpy(dtype=float) - merged['mean_diff_ref'].to_numpy(dtype=float))))
    max_ci = float(max(
        np.max(np.abs(merged['ci95_low'].to_numpy(dtype=float) - merged['ci95_low_ref'].to_numpy(dtype=float))),
        np.max(np.abs(merged['ci95_high'].to_numpy(dtype=float) - merged['ci95_high_ref'].to_numpy(dtype=float))),
    ))
    max_holm = float(np.max(np.abs(merged['p_holm'].to_numpy(dtype=float) - merged['p_holm_ref'].to_numpy(dtype=float))))

    failures = []
    if not (max_diff < tol):
        failures.append(f'max|mean_diff|={max_diff:.3e} >= tol={tol:.1e}')
    if not (max_ci < tol):
        failures.append(f'max|CI_95|={max_ci:.3e} >= tol={tol:.1e}')
    if not (max_holm < tol):
        failures.append(f'max|p_Holm|={max_holm:.3e} >= tol={tol:.1e}')
    return (len(failures) == 0), max_diff, max_ci, max_holm, failures


def verify_directory(summary_dir: Path, compare_frozen: bool = False, frozen_ref_path: Path | None = None):
    freeze = json.loads((PKG_ROOT / 'configs/external_2026_freeze.json').read_text(encoding='utf-8'))
    plan = freeze['statistical_plan']
    n_boot = int(plan['bootstrap_resamples'])
    seed = int(plan['bootstrap_seed'])

    req_files = (
        'external_2026_by_date.csv',
        'external_2026_rand_compound_by_date.csv',
        'external_2026_hierarchical_bootstrap_holm.csv',
    )
    missing = [fn for fn in req_files if not (summary_dir / fn).exists()]
    if missing:
        raise FileNotFoundError(
            f'Summary directory {summary_dir} is missing required files: {", ".join(missing)}. '
            f'All three files must reside in the same --summary-dir to avoid mixing reproduction and frozen outputs.'
        )

    by_date = pd.read_csv(summary_dir / 'external_2026_by_date.csv')
    rand_df = pd.read_csv(summary_dir / 'external_2026_rand_compound_by_date.csv').sort_values('date')
    ref_boot = pd.read_csv(summary_dir / 'external_2026_hierarchical_bootstrap_holm.csv')

    dates = sorted(by_date['date'].unique())
    if len(dates) != 20 or list(rand_df['date']) != dates:
        raise ValueError(
            f'Expected 20 matching dates across external_2026_by_date.csv ({len(dates)}) and '
            f'external_2026_rand_compound_by_date.csv ({len(rand_df)})'
        )

    # Collect exact 20-date paired difference vector for each of the 9 frozen contrasts
    rows = []
    rng = np.random.default_rng(seed)
    idx_boot = rng.integers(0, len(dates), size=(n_boot, len(dates)))

    ints = np.arange(1 << 20, dtype=np.uint32)[:, None]
    sign_mat = np.where((ints >> np.arange(20, dtype=np.uint32)[None, :]) & 1, 1.0, -1.0)

    for c in plan['primary_contrasts']:
        net, sc, m1, m2, metric = c['network'], c['scenario'], c['method'], c['comparator'], c['metric']
        if sc == 'rand_compound':
            d = rand_df['mean_diff_ns'].to_numpy(dtype=float)
        else:
            col = METRIC_COL_MAP[metric]
            s1 = by_date[(by_date['network'] == net) & (by_date['scenario'] == sc) & (by_date['method'] == m1)].sort_values('date')
            s2 = by_date[(by_date['network'] == net) & (by_date['scenario'] == sc) & (by_date['method'] == m2)].sort_values('date')
            if list(s1['date']) != dates or list(s2['date']) != dates:
                raise ValueError(f'Missing or duplicate date rows for contrast ({net}, {sc}, {m1} vs {m2})')
            scale = 0.01 if metric == 'offline_attained' else 1.0
            d = (s1[col].to_numpy(dtype=float) - s2[col].to_numpy(dtype=float)) * scale
        if not np.isfinite(d).all():
            raise ValueError(f'Non-finite per-date differences for contrast ({net}, {sc}, {m1} vs {m2})')

        obs_mean = float(d.mean())
        boot_means = d[idx_boot].mean(axis=1)
        ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])
        centered = boot_means - obs_mean
        p_raw = max(float((np.abs(centered) >= abs(obs_mean)).mean()), 1.0 / (n_boot + 1))

        sf_means = (sign_mat @ d) / float(len(dates))
        p_flip = float(np.mean(np.abs(sf_means) >= abs(obs_mean) - 1e-12))

        rows.append(dict(
            network=net, scenario=sc, method=m1, comparator=m2, metric=metric,
            mean_diff=obs_mean, ci95_low=float(ci_lo), ci95_high=float(ci_hi),
            p_raw=p_raw, p_flip=p_flip,
        ))

    order = np.argsort([r['p_raw'] for r in rows])
    M = len(rows)
    prev_p = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(prev_p, (M - rank) * rows[idx]['p_raw']))
        rows[idx]['p_holm'] = float(adj)
        prev_p = adj

    recomp = pd.DataFrame(rows)

    # 1. Internal recomputation check (against the bootstrap table inside the same --summary-dir)
    ok_int, max_diff, max_ci, max_holm, fail_int = _compare_against_reference(recomp, ref_boot, 'internal summary_dir', tol=TOL)
    if not ok_int:
        print(f'[FAIL] Internal recomputation check failed (summary_dir={summary_dir}): {"; ".join(fail_int)}', flush=True)
        raise SystemExit(1)
    print(
        f'[OK] Internal recomputation agreement (summary_dir={summary_dir}, n=9 contrasts, tol={TOL:.1e}): '
        f'max|mean_diff|={max_diff:.3e}, max|CI_95|={max_ci:.3e}, max|p_Holm|={max_holm:.3e}',
        flush=True,
    )

    # 2. Optional frozen-reference agreement check (strictly enforces TOL and exits non-zero on failure)
    if compare_frozen:
        frz_path = frozen_ref_path if frozen_ref_path is not None else (PKG_ROOT / 'results_summary/external_2026_hierarchical_bootstrap_holm.csv')
        if not frz_path.exists():
            print(f'[FAIL] Frozen reference file not found: {frz_path}', flush=True)
            raise SystemExit(1)
        frozen_ref = pd.read_csv(frz_path)
        ok_frz, f_diff, f_ci, f_holm, fail_frz = _compare_against_reference(recomp, frozen_ref, 'frozen reference', tol=TOL)
        if not ok_frz:
            print(
                f'[FAIL] Frozen-reference comparison failed (frozen_ref={frz_path}, tol={TOL:.1e}): '
                f'max|mean_diff|={f_diff:.3e}, max|CI_95|={f_ci:.3e}, max|p_Holm|={f_holm:.3e} | '
                f'{"; ".join(fail_frz)}',
                flush=True,
            )
            raise SystemExit(1)
        print(
            f'[OK] Frozen-reference agreement (frozen_ref={frz_path}, n=9 contrasts, tol={TOL:.1e}): '
            f'max|mean_diff|={f_diff:.3e}, max|CI_95|={f_ci:.3e}, max|p_Holm|={f_holm:.3e}',
            flush=True,
        )

    # 3. Print overall PASS only after every requested check has succeeded
    scope = 'internal + frozen-reference' if compare_frozen else 'internal'
    print(f'[PASS] Reproduce 2026 statistics ({scope} checks passed; summary_dir={summary_dir}, n=9 contrasts, 20 dates, n_boot={n_boot}, sign-flips=2^20):')
    for _, r in recomp.iterrows():
        print(
            f"  {r['network']:11s} | {r['scenario']:13s} | {r['method']} vs {r['comparator']:18s} | "
            f"diff={r['mean_diff']:8.4f} [{r['ci95_low']:8.4f}, {r['ci95_high']:8.4f}] | "
            f"p_Holm={r['p_holm']:.4g} | p_flip={r['p_flip']:.2e}"
        )


def main():
    ap = argparse.ArgumentParser(
        description='Verify Table S18 2026 hierarchical bootstrap CIs, Holm p-values, and exact 2^20 sign-flip tests.'
    )
    ap.add_argument(
        '--summary-dir', type=Path, default=PKG_ROOT / 'results_summary',
        help='Directory containing external_2026_by_date.csv, external_2026_rand_compound_by_date.csv, and external_2026_hierarchical_bootstrap_holm.csv (default: results_summary).',
    )
    ap.add_argument(
        '--compare-frozen', action='store_true',
        help='Also compare recomputed contrasts against the frozen reference table and exit non-zero if any contrast is missing, invalid, or exceeds tolerance (1e-12).',
    )
    ap.add_argument(
        '--frozen-ref', type=Path, default=None,
        help='Optional path to a frozen reference bootstrap CSV (default: results_summary/external_2026_hierarchical_bootstrap_holm.csv; useful for isolated negative tests).',
    )
    args = ap.parse_args()
    summary_dir = args.summary_dir if args.summary_dir.is_absolute() else (PKG_ROOT / args.summary_dir)
    frozen_ref = None
    if args.frozen_ref is not None:
        frozen_ref = args.frozen_ref if args.frozen_ref.is_absolute() else (PKG_ROOT / args.frozen_ref)
    verify_directory(summary_dir, compare_frozen=args.compare_frozen, frozen_ref_path=frozen_ref)


if __name__ == '__main__':
    main()
