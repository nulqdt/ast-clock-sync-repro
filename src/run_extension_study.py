"""One-shot reserved-date verification for locked BDSR and BDSR-Async observers.

Evaluates ONLY the frozen 2-method extension contract ('bdsr', 'bdsr_async')
bound in configs/extension_freeze.json on the exact 1,200 paired reserved inputs
(4 reserved dates x 3 constellations x 8 scenarios x 5 network modes x 2 methods =
12,000 extension outputs) without modifying any frozen baseline source, protocol,
manifest, or summary file. Byte-identical historical frozen sources from 2025-12-02
are preserved in src/frozen_historical/.

Usage:
  python -B src/run_extension_study.py --check-contract
  python -B src/run_extension_study.py --run-full [--out-dir PATH] [--archive-dir PATH] [--day YYYYMMDD] [--sys SYSTEM] [--overwrite-summaries]
  python -B src/run_extension_study.py --merge [--out-dir PATH] [--overwrite-summaries]
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import platform
import time
import numpy as np
import pandas as pd

from formal_study import ROOT, DESIGN, SYSTEMS, sha, require_freeze, construct_observations
from product_observations import topology
from dynamic_link_transport import simulate_delivery
from run_validation_selection import evaluate
from summarize_final_study import bootstrap_difference
from constructive_observers import run as extension_run

DEFAULT_REPRO_DIR = ROOT / 'results/extension_repro'
EXT_DIR = DEFAULT_REPRO_DIR
SUMMARY_DIR = ROOT / 'results_summary'
FREEZE_FILE = ROOT / 'configs/extension_freeze.json'
EXT_FREEZE = json.loads(FREEZE_FILE.read_text(encoding='utf-8'))
EXT_METHODS = tuple(EXT_FREEZE['methods'])
EXT_LOCKED_CONFIG = EXT_FREEZE['locked_config']
if EXT_METHODS != ('bdsr', 'bdsr_async'):
    raise ValueError(f'Unexpected frozen extension methods: {EXT_METHODS}')

EXT_CONTRASTS = [
    dict(scenario='clock_jump', network='T0_geometry', method='bdsr', comparator='robust', metric='restricted_confirmation_s'),
    dict(scenario='clock_jump', network='T0_geometry', method='bdsr', comparator='recovery_huber', metric='restricted_confirmation_s'),
    dict(scenario='storm_100', network='T0_geometry', method='bdsr', comparator='recovery_huber', metric='tail_mean_rmse_ns'),
    dict(scenario='storm_100', network='T0_geometry', method='bdsr', comparator='robust', metric='tail_mean_rmse_ns'),
    dict(scenario='storm_100', network='T0_geometry', method='bdsr', comparator='ea_adts', metric='tail_mean_rmse_ns'),
    dict(scenario='storm_100', network='T0_geometry', method='bdsr', comparator='recovery_huber', metric='not_attained'),
    dict(scenario='normal', network='T0_geometry', method='bdsr', comparator='ea_adts', metric='tail_mean_rmse_ns'),
    dict(scenario='normal', network='T0_geometry', method='bdsr', comparator='ea_adts', metric='not_attained'),
    dict(scenario='clock_jump', network='T1_cap1', method='bdsr_async', comparator='recovery_huber', metric='restricted_confirmation_s'),
    dict(scenario='clock_jump', network='T1_cap1', method='bdsr_async', comparator='fixed', metric='restricted_confirmation_s'),
    dict(scenario='storm_100', network='T1_cap1', method='bdsr_async', comparator='recovery_huber', metric='tail_mean_rmse_ns'),
    dict(scenario='storm_100', network='T1_cap1', method='bdsr_async', comparator='recovery_huber', metric='post_fault_mean_rmse_ns'),
    dict(scenario='storm_100', network='T1_cap4', method='bdsr', comparator='recovery_huber', metric='tail_mean_rmse_ns'),
    dict(scenario='storm_100', network='T2_cap4', method='bdsr', comparator='recovery_huber', metric='tail_mean_rmse_ns'),
    dict(scenario='clock_jump', network='T2_cap1', method='bdsr_async', comparator='recovery_huber', metric='restricted_confirmation_s'),
]


def _load_records_sha():
    rec_path = ROOT / 'results/final_study/records.csv'
    mapping = {}
    with rec_path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            mapping[Path(row['file']).name] = row['sha256']
    return mapping


def _run_shard(design, base_proto, archive_dir, filter_days, filter_systems):
    cfg = base_proto['base_configuration']
    modes = list(base_proto['modes'].items())
    scale = float(cfg['public_protocol']['reference_ns'])
    records_sha = _load_records_sha()

    with (ROOT / 'configs/final_products.csv').open(encoding='utf-8-sig', newline='') as f:
        entries = list(csv.DictReader(f))

    rows = []
    t0 = time.time()
    for entry in entries:
        day = entry['date'].replace('-', '')
        system = entry['system']
        if filter_days and day not in filter_days:
            continue
        if filter_systems and system not in filter_systems:
            continue

        product = None
        pairs_p = visible_p = distance_p = None
        if archive_dir is None:
            source = (ROOT / entry['file']).resolve()
            if not source.is_relative_to(ROOT) or sha(source) != entry['sha256']:
                raise ValueError('Prepared reserved product verification failed: ' + entry['file'])
            with np.load(source, allow_pickle=False) as f:
                assert json.loads(str(f['metadata_json']))['role'] == 'reserved_test'
                product = {k: f[k] for k in ('x', 'time_s', 'positions_km', 'satellites')}
            pairs_p, visible_p, distance_p = topology(
                product['positions_km'], cfg['public_protocol']['neighbors'], 6371.0
            )

        seed_day = int(day) * 10 + SYSTEMS[system]
        for case in design['scenarios']:
            sc_name = case['name']
            for rep in range(case['repetitions_per_date_system']):
                fname = f'{day}_{system}_{sc_name}_{rep:04d}.npz'
                if archive_dir is not None:
                    npz_path = Path(archive_dir) / fname
                    if sha(npz_path) != records_sha[fname]:
                        raise ValueError('Archived input SHA-256 mismatch: ' + fname)
                    with np.load(npz_path, allow_pickle=False) as f:
                        x_true = f['x']
                        pairs = f['ij']
                        time_s = f['time_s']
                        z_raw = f['z']
                        sigma_raw = f['sigma']
                        net_avail = [f[f'network{ni}_available'] for ni in range(len(modes))]
                else:
                    raw = construct_observations(cfg, seed_day, case, rep, product)
                    x_true = raw['x']
                    pairs = raw['ij']
                    time_s = raw['time_s']
                    z_raw = raw['z']
                    sigma_raw = raw['sigma']
                    delay_rng = np.random.default_rng(
                        np.random.SeedSequence([cfg['experiment_seed'], seed_day, rep, 260])
                    )
                    delay_u = delay_rng.random(visible_p.shape)
                    net_avail = []
                    for _, mode in modes:
                        deliv = simulate_delivery(
                            pairs_p, x_true.shape[1], time_s, visible_p, distance_p,
                            raw['available'], z_raw, sigma_raw, mode, delay_u
                        )
                        net_avail.append(deliv['available'])

                n = int(x_true.shape[1])
                zeros = np.zeros_like(sigma_raw)
                post = time_s >= cfg['fault']['epoch_s']
                common = dict(day=int(day), system=system, scenario=sc_name, repetition=rep, nodes=n)

                for ni, (network, _) in enumerate(modes):
                    avail = net_avail[ni]
                    obs_z = np.where(avail, z_raw, np.nan)
                    obs_sig = np.where(avail, sigma_raw, np.nan)
                    norm = dict(
                        ij=pairs, time_s=time_s, available=avail,
                        z=obs_z / scale, sigma=obs_sig / scale, geom=zeros, hw=zeros,
                    )
                    degrees = np.array([np.bincount(pairs[:, mask].ravel(), minlength=n) for mask in avail])
                    fresh_support = float((degrees[post] >= 3).mean())

                    for method in EXT_METHODS:
                        res = extension_run(norm, cfg, method, compute_spectral=False)
                        estimate = res['estimate'] * scale
                        if not np.isfinite(estimate).all():
                            raise FloatingPointError(f'{fname}/{network}/{method}')
                        _, values = evaluate(estimate, x_true, time_s, cfg)
                        rows.append(dict(
                            common, network=network, method=method, family='constructive_extension',
                            **values,
                            fresh_support_fraction=fresh_support,
                            detection_events=int((res['events'] == 1).sum()),
                            release_events=int((res['events'] == 2).sum()),
                            drift_reset_events=int((res['drift_resets'] != 0.0).sum()),
                        ))

        print(f'  [{day}/{system}] done ({len(rows)} rows, {time.time() - t0:.1f}s)', flush=True)
    return rows


def _aggregate(frame, keys):
    out = frame.groupby(keys, as_index=False).agg(
        records=('method', 'size'),
        tail_mean_ns=('tail_mean_rmse_ns', 'mean'),
        tail_sd_ns=('tail_mean_rmse_ns', 'std'),
        tail_median_ns=('tail_mean_rmse_ns', 'median'),
        tail_q95_ns=('tail_mean_rmse_ns', lambda x: x.quantile(0.95)),
        tail_max_ns=('tail_mean_rmse_ns', 'max'),
        post_mean_ns=('post_fault_mean_rmse_ns', 'mean'),
        disturbance_mean_ns=('disturbance_mean_rmse_ns', 'mean'),
        post_p95_mean_ns=('post_fault_rmse_p95_ns', 'mean'),
        post_p99_mean_ns=('post_fault_rmse_p99_ns', 'mean'),
        not_attained=('not_attained', 'sum'),
        restricted_confirmation_s=('restricted_confirmation_s', 'mean'),
        fresh_support_fraction=('fresh_support_fraction', 'mean'),
        detection_events_mean=('detection_events', 'mean'),
        release_events_mean=('release_events', 'mean'),
        drift_reset_events_mean=('drift_reset_events', 'mean'),
    )
    out['nonattainment_fraction'] = out['not_attained'] / out['records']
    return out


def _merge_and_summarize(design, out_dir: Path, overwrite_summaries: bool = False):
    shard_dir = out_dir / 'shards'
    shards = sorted(shard_dir.glob('shard_*.csv'))
    if not shards:
        raise FileNotFoundError('No extension shards found in ' + str(shard_dir))
    frame = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True)
    key_cols = ['day', 'system', 'scenario', 'repetition', 'network', 'method']
    expected_rows = design['reserved_input_records'] * len(design['networks']) * len(EXT_METHODS)
    assert len(frame) == expected_rows, f'Expected {expected_rows} rows, got {len(frame)}'
    assert not frame.duplicated(key_cols).any(), 'Duplicate keys found'

    dates = [int(x.replace('-', '')) for x in design['reserved_dates']]
    expected_keys = {
        (day, s, c['name'], rep, net, m)
        for day in dates
        for s in design['systems']
        for c in design['scenarios']
        for rep in range(c['repetitions_per_date_system'])
        for net in design['networks']
        for m in EXT_METHODS
    }
    assert set(frame[key_cols].itertuples(index=False, name=None)) == expected_keys, 'Key set mismatch'

    frame = frame.sort_values(key_cols).reset_index(drop=True)
    frame['not_attained'] = 1 - frame['offline_attained']
    out_dir.mkdir(parents=True, exist_ok=True)

    frame.to_csv(out_dir / 'metrics.csv', index=False, encoding='utf-8-sig')
    summary = _aggregate(frame, ['scenario', 'network', 'method'])
    by_sys = _aggregate(frame, ['system', 'scenario', 'network', 'method'])
    by_day_sys = _aggregate(frame, ['day', 'system', 'scenario', 'network', 'method'])

    summary.to_csv(out_dir / 'summary.csv', index=False, encoding='utf-8-sig')
    by_sys.to_csv(out_dir / 'by_system.csv', index=False, encoding='utf-8-sig')
    by_day_sys.to_csv(out_dir / 'by_date_system.csv', index=False, encoding='utf-8-sig')

    # Compute exact paired stratified bootstrap 95% intervals against frozen baseline metrics.csv
    base_frame = pd.read_csv(ROOT / 'results/final_study/metrics.csv')
    base_frame['not_attained'] = 1 - base_frame['offline_attained']
    shared_cols = [
        'day', 'system', 'scenario', 'repetition', 'network', 'method',
        'tail_mean_rmse_ns', 'post_fault_mean_rmse_ns', 'disturbance_mean_rmse_ns',
        'restricted_confirmation_s', 'not_attained',
    ]
    combined = pd.concat([base_frame[shared_cols], frame[shared_cols]], ignore_index=True)
    draws = int(design['statistics']['bootstrap_draws'])
    seed = int(design['statistics']['bootstrap_seed'])
    ci_rows = [bootstrap_difference(combined, c, draws, seed) for c in EXT_CONTRASTS]
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(out_dir / 'paired_intervals.csv', index=False, encoding='utf-8-sig')

    verif = dict(
        status='PASS',
        completed_utc=datetime.now(timezone.utc).isoformat(),
        role='reserved_test_extension',
        design_sha256=sha(DESIGN),
        constructive_observers_sha256=sha(ROOT / 'src/constructive_observers.py'),
        run_extension_study_sha256=sha(ROOT / 'src/run_extension_study.py'),
        metrics_sha256=sha(out_dir / 'metrics.csv'),
        summary_sha256=sha(out_dir / 'summary.csv'),
        paired_intervals_sha256=sha(out_dir / 'paired_intervals.csv'),
        reserved_input_records=int(design['reserved_input_records']),
        outputs=int(len(frame)),
        methods=list(EXT_METHODS),
        locked_config=EXT_LOCKED_CONFIG,
        python=platform.python_version(),
        numpy=np.__version__,
    )
    verif_json = json.dumps(verif, indent=2)
    (out_dir / 'verification.json').write_text(verif_json, encoding='utf-8')

    if overwrite_summaries:
        SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
        summary.to_csv(SUMMARY_DIR / 'extension_summary.csv', index=False, encoding='utf-8-sig')
        by_sys.to_csv(SUMMARY_DIR / 'extension_by_system.csv', index=False, encoding='utf-8-sig')
        by_day_sys.to_csv(SUMMARY_DIR / 'extension_by_date_system.csv', index=False, encoding='utf-8-sig')
        ci_df.to_csv(SUMMARY_DIR / 'extension_paired_intervals.csv', index=False, encoding='utf-8-sig')
        (SUMMARY_DIR / 'extension_verification.json').write_text(verif_json, encoding='utf-8')
    print(
        f'EXTENSION_MERGE_COMPLETE: {len(frame)} reserved outputs saved in {out_dir} '
        f'(overwrite_summaries={overwrite_summaries}).',
        flush=True,
    )


def check_contract():
    """Read-only check of the frozen 2-method (12,000-output) extension contract."""
    design = require_freeze()
    assert EXT_FREEZE['status'] == 'FROZEN_BEFORE_RESERVED_EXTENSION_OUTCOMES'
    assert EXT_FREEZE['reserved_extension_outputs'] == 12000
    assert EXT_FREEZE['base_design_sha256'] == sha(ROOT / 'configs/final_study_design.json')
    assert EXT_FREEZE['base_freeze_sha256'] == sha(ROOT / 'configs/final_study_freeze.json')
    hist_map = {
        'src/constructive_observers.py': ROOT / 'src/frozen_historical/constructive_observers_v1_frozen_20251202.py',
        'src/run_extension_study.py': ROOT / 'src/frozen_historical/run_extension_study_v1_frozen_20251202.py',
    }
    for rel, exp in EXT_FREEZE['extension_source_sha256'].items():
        hp = hist_map[rel]
        assert hp.exists() and sha(hp) == exp, f'Historical frozen artifact mismatch: {hp}'
    ext_sum = pd.read_csv(SUMMARY_DIR / 'extension_summary.csv')
    assert tuple(sorted(ext_sum['method'].unique())) == ('bdsr', 'bdsr_async')
    assert int(ext_sum['records'].sum()) == 12000 and np.isfinite(ext_sum['tail_mean_ns']).all()
    print(
        f"[PASS] Extension contract verified: methods={EXT_METHODS}, expected_outputs={EXT_FREEZE['reserved_extension_outputs']}, "
        f"historical_hashes=OK, summary_records={int(ext_sum['records'].sum())}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description='Frozen 2025 2-method extension replay CLI (prints help when invoked without mode flags).')
    ap.add_argument('--check-contract', action='store_true', help='Verify frozen 2-method contract & historical hashes without running.')
    ap.add_argument('--run-full', action='store_true', help='Replay the locked 2-method extension (filtered by --day/--sys if supplied).')
    ap.add_argument('--out-dir', type=str, default=None, help='Output directory for replay shards/summaries (default: results/extension_repro).')
    ap.add_argument('--overwrite-summaries', action='store_true', help='Explicitly allow --merge/--run-full to overwrite results_summary/.')
    ap.add_argument('--archive-dir', type=str, default=None,
                    help='Optional directory containing SHA-256-verified reserved final_study *.npz inputs.')
    ap.add_argument('--day', type=str, nargs='*', default=None, help='Optional YYYYMMDD filter.')
    ap.add_argument('--sys', type=str, nargs='*', default=None, help='Optional constellation filter.')
    ap.add_argument('--shard-tag', type=str, default=None, help='Shard output label.')
    ap.add_argument('--merge', action='store_true', help='Merge completed shards in --out-dir and build summaries/CIs.')
    args = ap.parse_args()

    if not (args.check_contract or args.run_full or args.merge):
        ap.print_help()
        return

    if args.check_contract:
        check_contract()
        return

    design = require_freeze()
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_REPRO_DIR
    if args.merge:
        _merge_and_summarize(design, out_dir, overwrite_summaries=args.overwrite_summaries)
        return

    base_proto = json.loads((ROOT / 'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))
    filter_days = set(args.day) if args.day else None
    filter_sys = set(args.sys) if args.sys else None
    rows = _run_shard(design, base_proto, args.archive_dir, filter_days, filter_sys)

    shard_dir = out_dir / 'shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    tag = args.shard_tag or ('_'.join(sorted(filter_days or ['all'])) + '_' + '_'.join(sorted(filter_sys or ['all'])))
    out_csv = shard_dir / f'shard_{tag}.csv'
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'SHARD_SAVED: {out_csv} ({len(rows)} rows)', flush=True)
    if filter_days is None and filter_sys is None:
        _merge_and_summarize(design, out_dir, overwrite_summaries=args.overwrite_summaries)


if __name__ == '__main__':
    main()
