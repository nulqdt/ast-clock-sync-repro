"""Frozen 2026 external validation runner & standalone verification CLI (zero post-hoc tuning).

Reads configs/external_2026_freeze.json and provides non-destructive modes by default:
  - No flags: prints CLI usage and exits cleanly (never launches full campaign unprompted).
  - `--check-manifests`: read-only integrity check of frozen observer SHA-256 digests,
    historical frozen preparation script digest, products manifest SHA-256, 2025/2026
    date disjointness, and saved results_summary/external_2026_*.csv finiteness/counts
    (this is a manifest/hash & receipt check, NOT an output-by-output replay).
  - `--smoke-replay`: small numerical replay on a single prepared 2026 product without
    writing to results_summary/.
  - `--run-full`: explicit full 78,660-output recomputation (writes under results/external_2026_repro
    unless `--overwrite-summaries` is passed explicitly).
"""
import argparse
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'baseline/实验'))

from src.error_aware_observer import run as orig_run
from constructive_observers import run as constructive_run
from external_filter_observers import run as ext_filter_run
from external_sota_observers import run as sota_run
from dynamic_link_transport import simulate_delivery
from product_observations import topology, base_raw
from formal_study import construct_observations, SYSTEMS, sha
from aerospace_metrics_helper import compute_aerospace_metrics

SUMMARY_DIR = ROOT / 'results_summary'
DEFAULT_PROC_ROOT = ROOT / 'data/processed'

_G = {}


def _init_worker(proc_root_str: str):
    proto = json.loads((ROOT / 'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))
    design = json.loads((ROOT / 'configs/final_study_design.json').read_text(encoding='utf-8'))
    freeze = json.loads((ROOT / 'configs/external_2026_freeze.json').read_text(encoding='utf-8'))
    _G['proto'] = proto
    _G['cfg'] = proto['base_configuration']
    _G['design'] = design
    _G['freeze'] = freeze
    _G['scale'] = float(_G['cfg']['public_protocol']['reference_ns'])
    _G['scenarios'] = {s['name']: s for s in design['scenarios']}
    _G['proc_root'] = Path(proc_root_str)


def _make_randomized_obs(cfg, seed_day, sc_name, rep, product):
    """Strictly deterministic randomized fault scenarios (causal: labels never reach observer)."""
    K = len(product['time_s'])
    dt = float(cfg['dt_s'])
    jump_thr = float(cfg['public_protocol']['jump_threshold_ns'])
    n = product['x'].shape[1]
    base_sc = dict(
        heterogeneous=(sc_name == 'rand_compound'),
        bias_scale=1.0 if sc_name == 'rand_compound' else 0.0,
        failure_rate=0.0, jump=False, noise_model='gaussian',
        outlier_probability=0.0, outlier_sd_multiplier=1.0,
        quality_ratio=5.0 if sc_name == 'rand_compound' else 1.0,
        deletion_mode='iid', gradient=False, runs=3, name=sc_name, family='randomized',
    )
    raw = base_raw(cfg, seed_day, base_sc, rep, product)
    i, j = raw['ij']
    sc_id = {'rand_jump': 101, 'rand_freq': 102, 'rand_compound': 103}[sc_name]
    rng = np.random.default_rng(np.random.SeedSequence([20261203, seed_day, rep, sc_id]))
    k_lo = 720 if K > 1000 else 120
    k_hi = 1800 if K > 1000 else min(300, K - 100)
    k0 = int(rng.integers(k_lo, k_hi))
    t0_s = float(raw['time_s'][k0])

    if sc_name == 'rand_jump':
        m_j = int(rng.integers(1, 5))
        nodes = rng.choice(n, size=m_j, replace=False)
        amps = rng.choice([-1.0, 1.0], size=m_j) * rng.uniform(5.0, 30.0, size=m_j) * jump_thr
        raw['x'][k0:, nodes, 0] += amps[None, :]
        for nd, amp in zip(nodes, amps):
            raw['z'][k0:] += amp * ((i == nd).astype(float) - (j == nd).astype(float))[None, :]
    elif sc_name == 'rand_freq':
        m_f = int(rng.integers(1, 3))
        nodes = rng.choice(n, size=m_f, replace=False)
        incs = rng.choice([-1.0, 1.0], size=m_f) * rng.uniform(0.05, 0.25, size=m_f)
        ramp = np.maximum(np.arange(K) - k0, 0)
        raw['x'][:, nodes, 0] += ramp[:, None] * incs[None, :]
        raw['x'][k0 + 1:, nodes, 1] += (incs / dt)[None, :]
        for nd, inc in zip(nodes, incs):
            raw['z'] += (ramp * inc)[:, None] * ((i == nd).astype(float) - (j == nd).astype(float))[None, :]
    else:  # rand_compound
        fail_rate = float(rng.uniform(0.15, 0.40))
        out_mult = float(rng.uniform(50.0, 150.0))
        dur_k = 120
        fault_win = (np.arange(K) >= k0) & (np.arange(K) < min(K, k0 + dur_k))
        uf = rng.random(raw['available'].shape)
        raw['available'][fault_win] &= (uf[fault_win] >= fail_rate)
        # Node burst contamination on [k0, k0+120)
        u_nb = rng.random((K, n))
        node_bad = np.zeros((K, n), dtype=bool)
        node_bad[0] = u_nb[0] < 0.10
        pbg = 1.0 / 10.0
        pgb = 0.10 * pbg / 0.90
        for kk in range(1, K):
            node_bad[kk] = np.where(node_bad[kk - 1], u_nb[kk] >= pgb, u_nb[kk] < pgb)
        bad = (node_bad[:, i] | node_bad[:, j]) & fault_win[:, None]
        mean = raw['x'][:, i, 0] - raw['x'][:, j, 0] + raw['beta']
        noise = raw['z'] - mean
        raw['z'] = mean + noise * np.where(bad, out_mult, 1.0)
        raw['available'] &= ~(bad & (rng.random(bad.shape) < 0.15))
        # Plus 1-2 node jump + 1 node frequency step
        m_j = int(rng.integers(1, 3))
        j_nodes = rng.choice(n, size=m_j, replace=False)
        j_amps = rng.choice([-1.0, 1.0], size=m_j) * rng.uniform(5.0, 20.0, size=m_j) * jump_thr
        raw['x'][k0:, j_nodes, 0] += j_amps[None, :]
        for nd, amp in zip(j_nodes, j_amps):
            raw['z'][k0:] += amp * ((i == nd).astype(float) - (j == nd).astype(float))[None, :]
        f_nd = int(rng.choice(n))
        f_inc = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.20))
        ramp = np.maximum(np.arange(K) - k0, 0)
        raw['x'][:, f_nd, 0] += ramp * f_inc
        raw['x'][k0 + 1:, f_nd, 1] += f_inc / dt
        raw['z'] += (ramp * f_inc)[:, None] * ((i == f_nd).astype(float) - (j == f_nd).astype(float))[None, :]
    return raw, t0_s


def _run_method(method, obs_norm, obs_phys, cfg, scale, freeze, deliv=None, raw=None):
    local_cfg = deepcopy(cfg)
    if method in ('fixed', 'robust', 'ea_adts', 'recovery_huber'):
        internal = 'no_error' if method == 'recovery_huber' else method
        if method == 'recovery_huber':
            local_cfg['algorithm']['history_rate'] = 0.0
        res = orig_run(obs_norm, local_cfg, internal)
        return res['estimate'] * scale, res
    if method == 'kalman_q0.001_a0.5':
        ec = freeze['edge_filter_locked_config']['kalman']
        res = ext_filter_run(obs_phys, family='kalman', process_sd_ns_per_step=ec['process_sd_ns_per_step'],
                             consensus_gain=ec['consensus_gain'])
        return res['estimate'], None
    if method == 'student_t_q0.001_a0.5':
        ec = freeze['edge_filter_locked_config']['student_t']
        res = ext_filter_run(obs_phys, family='student_t', process_sd_ns_per_step=ec['process_sd_ns_per_step'],
                             consensus_gain=ec['consensus_gain'], nu=ec['nu'])
        return res['estimate'], None
    if method in ('dkcf', 'rdif'):
        sp = freeze['sota_locked_config'][method]
        kw = dict(process_sd_ns_per_step=sp['process_sd_ns_per_step'], consensus_gain=sp['consensus_gain'])
        if method == 'rdif':
            kw['huber_c'] = sp['huber_c']
            kw['irls_iters'] = sp['irls_iters']
        res = sota_run(obs_phys, method=method, **kw)
        return res['estimate'], None
    if method in ('bdsr', 'bdsr_async', 'bdsr_async_plus'):
        res = constructive_run(obs_norm, cfg, method)
        return res['estimate'] * scale, res
    if method == 'bdsr_async_plus_oosm':
        res = constructive_run(obs_norm, cfg, 'bdsr_async_plus', use_oosm=True,
                               arrival_epochs=deliv['arrival_epoch'],
                               raw_z_all=raw['z'], raw_sigma_all=raw['sigma'])
        return res['estimate'] * scale, res
    if method == 'student_t_oosm':
        from constructive_observers import _run_edge_memory_track
        ec = freeze['edge_filter_locked_config']['student_t']
        mem_traj, _ = _run_edge_memory_track(
            obs_norm, cfg, q_ns=ec['process_sd_ns_per_step'], nu=ec['nu'],
            gain=ec['consensus_gain'], use_oosm=True,
            arrival_epochs=deliv['arrival_epoch'],
            raw_z_all=raw['z'], raw_sigma_all=raw['sigma'],
        )
        return mem_traj * scale, None
    raise ValueError(method)


def _run_date_system_shard(task):
    suite, date_str, sys_name = task
    proto = _G['proto']
    cfg = _G['cfg']
    freeze = _G['freeze']
    scale = _G['scale']
    scenarios_map = _G['scenarios']
    day = date_str.replace('-', '')
    seed_day = int(day) * 10 + SYSTEMS[sys_name]

    rows = []
    if suite in ('core_4h', 'rand_4h', 'oosm_4h'):
        p_path = _G['proc_root'] / f'external_2026_4h/{day}_{sys_name}.npz'
        with np.load(p_path, allow_pickle=False) as f:
            product = {k: f[k] for k in ('x', 'time_s', 'positions_km', 'satellites')}
        pairs, visible, distance = topology(product['positions_km'], cfg['public_protocol']['neighbors'], 6371.0)

        if suite == 'core_4h':
            sc_list = freeze['core_scenarios']
            net_list = freeze['core_networks']
            reps = freeze['core_repetitions']
            methods = freeze['methods']
        elif suite == 'rand_4h':
            sc_list = freeze['randomized_scenarios']
            net_list = freeze['randomized_networks']
            reps = freeze['randomized_repetitions']
            methods = freeze['methods']
        else:
            sc_list = freeze['oosm_sensitivity_scenarios']
            net_list = freeze['oosm_sensitivity_networks']
            reps = freeze['oosm_sensitivity_repetitions']
            methods = ['student_t_q0.001_a0.5', 'student_t_oosm', 'bdsr_async_plus', 'bdsr_async_plus_oosm']

        for sc_name in sc_list:
            for rep in range(reps):
                if suite == 'rand_4h':
                    raw, t0_s = _make_randomized_obs(cfg, seed_day, sc_name, rep, product)
                    eval_cfg = deepcopy(cfg)
                    eval_cfg['fault']['epoch_s'] = t0_s
                else:
                    raw = construct_observations(cfg, seed_day, scenarios_map[sc_name], rep, product)
                    eval_cfg = cfg
                du = np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'], seed_day, rep, 260])).random(visible.shape)
                for net in net_list:
                    deliv = simulate_delivery(pairs, raw['x'].shape[1], raw['time_s'], visible, distance,
                                              raw['available'], raw['z'], raw['sigma'], proto['modes'][net], du)
                    obs_phys = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                                    z=deliv['z'], sigma=deliv['sigma'],
                                    geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
                    obs_norm = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                                    z=deliv['z'] / scale, sigma=deliv['sigma'] / scale,
                                    geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
                    calc_stab = (rep == 0 and sc_name in ('normal', 'clock_jump', 'storm_100', 'rand_compound')
                                 and net in ('T0_geometry', 'T1_cap4', 'T1_cap1', 'T2_cap4'))
                    for m in methods:
                        est, extra = _run_method(m, obs_norm, obs_phys, cfg, scale, freeze, deliv=deliv, raw=raw)
                        vals = compute_aerospace_metrics(est, raw['x'], raw['time_s'], eval_cfg, extra_result=extra,
                                                         compute_stability=calc_stab, taus_s=(30, 60, 120, 300, 600))
                        rows.append(dict(suite=suite, date=date_str, system=sys_name, scenario=sc_name,
                                         network=net, repetition=rep, method=m,
                                         nodes=int(raw['x'].shape[1]),
                                         fresh_support_fraction=float(deliv['available'].sum() / max(deliv['capture'].sum(), 1)),
                                         **vals))

    elif suite == 'long_24h':
        p_path = _G['proc_root'] / f'external_2026_24h/{day}_{sys_name}.npz'
        with np.load(p_path, allow_pickle=False) as f:
            product = {k: f[k] for k in ('x', 'time_s', 'positions_km', 'satellites')}
        pairs, visible, distance = topology(product['positions_km'], cfg['public_protocol']['neighbors'], 6371.0)
        for sc_name in freeze['long24h_scenarios']:
            if sc_name == 'normal':
                raw = construct_observations(cfg, seed_day, scenarios_map['normal'], 0, product)
                eval_cfg = deepcopy(cfg)
            else:
                raw, t0_s = _make_randomized_obs(cfg, seed_day, sc_name, 0, product)
                eval_cfg = deepcopy(cfg)
                eval_cfg['fault']['epoch_s'] = t0_s
            eval_cfg['metrics']['tail_steps'] = 240  # last 2 hours of 24h
            du = np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'], seed_day, 0, 260])).random(visible.shape)
            for net in freeze['long24h_networks']:
                deliv = simulate_delivery(pairs, raw['x'].shape[1], raw['time_s'], visible, distance,
                                          raw['available'], raw['z'], raw['sigma'], proto['modes'][net], du)
                obs_phys = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                                z=deliv['z'], sigma=deliv['sigma'],
                                geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
                obs_norm = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                                z=deliv['z'] / scale, sigma=deliv['sigma'] / scale,
                                geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
                for m in freeze['methods']:
                    est, extra = _run_method(m, obs_norm, obs_phys, cfg, scale, freeze)
                    vals = compute_aerospace_metrics(est, raw['x'], raw['time_s'], eval_cfg, extra_result=extra,
                                                     compute_stability=True,
                                                     taus_s=(30, 60, 120, 300, 600, 1200, 3600, 7200))
                    rows.append(dict(suite='long_24h', date=date_str, system=sys_name, scenario=sc_name,
                                     network=net, repetition=0, method=m, nodes=int(raw['x'].shape[1]), **vals))

    elif suite == 'matched_gfz':
        p_path = _G['proc_root'] / f'external_2026_matched/{day}_{sys_name}.npz'
        with np.load(p_path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        pairs, visible, distance = topology(data['positions_km'], cfg['public_protocol']['neighbors'], 6371.0)
        for center in ('CODE', 'GFZ'):
            product = dict(x=data[center + '_x'], time_s=data['time_s'],
                           positions_km=data['positions_km'], satellites=data['satellites'])
            for sc_name in freeze['matched_gfz_scenarios']:
                for rep in range(freeze['matched_gfz_repetitions']):
                    raw = construct_observations(cfg, seed_day, scenarios_map[sc_name], rep, product)
                    du = np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'], seed_day, rep, 260])).random(visible.shape)
                    for net in freeze['matched_gfz_networks']:
                        deliv = simulate_delivery(pairs, raw['x'].shape[1], raw['time_s'], visible, distance,
                                                  raw['available'], raw['z'], raw['sigma'], proto['modes'][net], du)
                        obs_phys = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                                        z=deliv['z'], sigma=deliv['sigma'],
                                        geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
                        obs_norm = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                                        z=deliv['z'] / scale, sigma=deliv['sigma'] / scale,
                                        geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
                        for m in freeze['methods']:
                            est, extra = _run_method(m, obs_norm, obs_phys, cfg, scale, freeze)
                            vals = compute_aerospace_metrics(est, raw['x'], raw['time_s'], cfg, extra_result=extra)
                            rows.append(dict(suite='matched_gfz', center=center, date=date_str, system=sys_name,
                                             scenario=sc_name, network=net, repetition=rep, method=m,
                                             nodes=int(raw['x'].shape[1]), **vals))
    return rows


def date_cluster_bootstrap(df_all: pd.DataFrame, contrasts: list, n_boot=10000, seed=2026120301):
    """Hierarchical date-cluster paired bootstrap across 20 independent 2026 dates + Holm adjustment."""
    rng = np.random.default_rng(seed)
    dates = sorted(df_all['date'].unique())
    D = len(dates)
    idx_boot = rng.integers(0, D, size=(n_boot, D))
    results = []
    for c in contrasts:
        net, sc, m1, m2, metric = c['network'], c['scenario'], c['method'], c['comparator'], c['metric']
        sub1 = df_all[(df_all['network'] == net) & (df_all['scenario'] == sc) & (df_all['method'] == m1)]
        sub2 = df_all[(df_all['network'] == net) & (df_all['scenario'] == sc) & (df_all['method'] == m2)]
        merged = pd.merge(
            sub1[['date', 'system', 'repetition', metric]],
            sub2[['date', 'system', 'repetition', metric]],
            on=['date', 'system', 'repetition'], suffixes=('_1', '_2'),
        )
        # Per-date mean difference (20 independent date-level observations)
        by_date = merged.groupby('date').apply(lambda g: float((g[metric + '_1'] - g[metric + '_2']).mean()))
        diffs = np.array([by_date[d] for d in dates], dtype=float)
        obs_mean = float(diffs.mean())
        boot_means = diffs[idx_boot].mean(axis=1)
        ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])
        # Two-sided bootstrap p-value centered around zero difference
        centered = boot_means - obs_mean
        p_raw = float((np.abs(centered) >= abs(obs_mean)).mean())
        p_raw = max(p_raw, 1.0 / (n_boot + 1))
        results.append(dict(
            network=net, scenario=sc, method=m1, comparator=m2, metric=metric,
            independent_dates=D, mean_diff=obs_mean, ci95_low=float(ci_lo), ci95_high=float(ci_hi),
            p_raw=p_raw,
        ))
    # Holm-Bonferroni adjustment
    order = np.argsort([r['p_raw'] for r in results])
    M = len(results)
    prev_p = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(prev_p, (M - rank) * results[idx]['p_raw']))
        results[idx]['p_holm'] = float(adj)
        prev_p = adj
    return pd.DataFrame(results)


def aggregate_summary(df: pd.DataFrame, group_cols):
    agg = df.groupby(group_cols, as_index=False).agg(
        records=('offline_attained', 'count'),
        attained_count=('offline_attained', 'sum'),
        attained_pct=('offline_attained', lambda x: 100.0 * np.mean(x)),
        tail_mean_ns=('tail_mean_rmse_ns', 'mean'),
        tail_sd_ns=('tail_mean_rmse_ns', 'std'),
        tail_median_ns=('tail_mean_rmse_ns', 'median'),
        tail_q95_ns=('tail_mean_rmse_ns', lambda x: float(np.quantile(x, 0.95))),
        post_mean_ns=('post_fault_mean_rmse_ns', 'mean'),
        post_p95_mean_ns=('post_fault_rmse_p95_ns', 'mean'),
        post_p99_mean_ns=('post_fault_rmse_p99_ns', 'mean'),
        restricted_confirmation_s=('restricted_confirmation_s', 'mean'),
        drift_tail_ns_s=('drift_tail_mean_rmse_ns_s', 'mean'),
        drift_post_ns_s=('drift_post_mean_rmse_ns_s', 'mean'),
        worst_node_tail_max_ns=('worst_node_tail_max_ns', 'mean'),
        worst_node_post_p95_ns=('worst_node_post_p95_ns', 'mean'),
        re_loss_pct=('re_loss_after_attain', lambda x: 100.0 * np.mean(x)),
        total_outage_s=('total_outage_post_s', 'mean'),
        max_consec_outage_s=('max_consec_outage_post_s', 'mean'),
        detection_events_mean=('detection_events', 'mean'),
        drift_reset_events_mean=('drift_reset_events', 'mean'),
    )
    for col in [c for c in df.columns if c.startswith(('oadev_', 'tdev_'))]:
        stab = df.groupby(group_cols, as_index=False)[col].mean()
        agg[col] = stab[col]
    return agg


def build_rand_compound_by_date(df_rand: pd.DataFrame) -> pd.DataFrame:
    """Build per-date paired summary CSV for Contrast 5 (T0_geometry, rand_compound: bdsr_async_plus vs dkcf)."""
    sub = df_rand[(df_rand['network'] == 'T0_geometry') & (df_rand['scenario'] == 'rand_compound')]
    s1 = sub[sub['method'] == 'bdsr_async_plus'][['date', 'system', 'repetition', 'tail_mean_rmse_ns']]
    s2 = sub[sub['method'] == 'dkcf'][['date', 'system', 'repetition', 'tail_mean_rmse_ns']]
    merged = pd.merge(s1, s2, on=['date', 'system', 'repetition'], suffixes=('_bdsr', '_dkcf'))
    if merged.empty:
        raise ValueError('No paired T0_geometry/rand_compound rows found for bdsr_async_plus vs dkcf.')
    merged['diff_ns'] = merged['tail_mean_rmse_ns_bdsr'] - merged['tail_mean_rmse_ns_dkcf']
    out = (
        merged.groupby('date', as_index=False)
        .agg(
            n_pairs=('diff_ns', 'count'),
            bdsr_async_plus_mean_ns=('tail_mean_rmse_ns_bdsr', 'mean'),
            dkcf_mean_ns=('tail_mean_rmse_ns_dkcf', 'mean'),
            mean_diff_ns=('diff_ns', 'mean'),
        )
        .sort_values('date')
        .reset_index(drop=True)
    )
    return out


def check_manifests():
    """Read-only integrity check of 2026 freeze manifest hashes, date split, and saved summary CSVs."""
    freeze = json.loads((ROOT / 'configs/external_2026_freeze.json').read_text(encoding='utf-8'))
    assert freeze['status'] == 'FROZEN_BEFORE_2026_EXTERNAL_OUTCOMES'
    hist_prep = ROOT / 'src/frozen_historical/prepare_external_2026_products_frozen_20261203.py'
    source_mismatches = []
    for rel, expected in freeze['source_sha256'].items():
        if rel == 'src/prepare_external_2026_products.py':
            act_hist = sha(hist_prep) if hist_prep.exists() else ''
            if act_hist != expected:
                source_mismatches.append(f'{rel} (historical copy mismatch)')
            continue
        if sha(ROOT / rel) != expected:
            source_mismatches.append(rel)
    if source_mismatches:
        raise ValueError('Frozen source hash mismatch: ' + ', '.join(source_mismatches))
    assert sha(ROOT / 'configs/external_2026_products.csv') == freeze['products_manifest_sha256']

    split25 = json.loads((ROOT / 'configs/test_split.json').read_text(encoding='utf-8'))
    all25 = set(split25['development'] + split25['validation'] + split25['reserved_test'])
    assert not (all25 & set(freeze['dates_4h'])), 'Date overlap detected between 2025 and 2026'

    ver = json.loads((SUMMARY_DIR / 'external_2026_verification.json').read_text(encoding='utf-8'))
    assert ver['freeze_sha256'] == sha(ROOT / 'configs/external_2026_freeze.json')
    suite_files = [
        'external_2026_core_summary.csv',
        'external_2026_random_fault_summary.csv',
        'external_2026_24h_summary.csv',
        'external_2026_matched_gfz_summary.csv',
        'external_2026_oosm_sensitivity.csv',
    ]
    total_records = 0
    for fn in suite_files:
        df_s = pd.read_csv(SUMMARY_DIR / fn)
        total_records += int(df_s['records'].sum())
        assert np.isfinite(df_s['tail_mean_ns']).all(), f'Non-finite tail_mean_ns in {fn}'
    assert total_records == int(ver['total_trajectories']) == 78660
    rc_by_date = pd.read_csv(SUMMARY_DIR / 'external_2026_rand_compound_by_date.csv')
    assert len(rc_by_date) == 20 and list(rc_by_date.columns) == [
        'date', 'n_pairs', 'bdsr_async_plus_mean_ns', 'dkcf_mean_ns', 'mean_diff_ns'
    ], 'external_2026_rand_compound_by_date.csv schema/row mismatch'
    print(
        f"[PASS] Manifest/hash & summary integrity check passed (NOT output-by-output replay): "
        f"sources=11/11 + historical prep OK (portable prepare_external_2026_products.py sha256={sha(ROOT / 'src/prepare_external_2026_products.py')[:12]}), "
        f"date_overlap=0, summary_records={total_records}",
        flush=True,
    )


def run_smoke_replay(proc_root: Path, date_str: str, sys_name: str, sc_name: str, net: str, rep: int, methods: list[str]):
    """Small numerical replay on one existing prepared 2026 4h .npz input (writes no files)."""
    _init_worker(str(proc_root))
    proto = _G['proto']
    cfg = _G['cfg']
    freeze = _G['freeze']
    scale = _G['scale']
    scenarios_map = _G['scenarios']
    day = date_str.replace('-', '')
    p_path = proc_root / f'external_2026_4h/{day}_{sys_name}.npz'
    if not p_path.exists():
        raise FileNotFoundError(f'Prepared 2026 product not found: {p_path}. Supply --proc-dir or prepare local products first.')
    with np.load(p_path, allow_pickle=False) as f:
        product = {k: f[k] for k in ('x', 'time_s', 'positions_km', 'satellites')}
    pairs, visible, distance = topology(product['positions_km'], cfg['public_protocol']['neighbors'], 6371.0)
    seed_day = int(day) * 10 + SYSTEMS[sys_name]
    raw = construct_observations(cfg, seed_day, scenarios_map[sc_name], rep, product)
    du = np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'], seed_day, rep, 260])).random(visible.shape)
    deliv = simulate_delivery(pairs, raw['x'].shape[1], raw['time_s'], visible, distance,
                              raw['available'], raw['z'], raw['sigma'], proto['modes'][net], du)
    obs_phys = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                    z=deliv['z'], sigma=deliv['sigma'],
                    geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
    obs_norm = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                    z=deliv['z'] / scale, sigma=deliv['sigma'] / scale,
                    geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
    print(f'[SMOKE-REPLAY] {date_str} {sys_name} {sc_name} {net} rep={rep} (nodes={raw["x"].shape[1]}):')
    for m in methods:
        est, extra = _run_method(m, obs_norm, obs_phys, cfg, scale, freeze, deliv=deliv, raw=raw)
        vals = compute_aerospace_metrics(est, raw['x'], raw['time_s'], cfg, extra_result=extra, compute_stability=False)
        assert np.isfinite(vals['tail_mean_rmse_ns']) and np.isfinite(vals['restricted_confirmation_s'])
        print(
            f"  method={m:20s} tail_rmse={vals['tail_mean_rmse_ns']:.4f} ns "
            f"attained={int(vals['offline_attained'])} conf={vals['restricted_confirmation_s']:.1f} s "
            f"re_loss={int(vals['re_loss_after_attain'])} outage={vals['total_outage_post_s']:.1f} s",
            flush=True,
        )


def run_full_campaign(proc_root: Path, out_dir: Path, workers: int):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((ROOT / 'configs/external_2026_freeze.json').read_text(encoding='utf-8'))
    assert freeze['status'] == 'FROZEN_BEFORE_2026_EXTERNAL_OUTCOMES'
    hist_prep = ROOT / 'src/frozen_historical/prepare_external_2026_products_frozen_20261203.py'
    for rel, expected in freeze['source_sha256'].items():
        if rel == 'src/prepare_external_2026_products.py':
            if not hist_prep.exists() or sha(hist_prep) != expected:
                raise ValueError('Frozen historical prepare script modified: ' + str(hist_prep))
            continue
        if sha(ROOT / rel) != expected:
            raise ValueError('Frozen source modified before external execution: ' + rel)
    assert sha(ROOT / 'configs/external_2026_products.csv') == freeze['products_manifest_sha256']

    split25 = json.loads((ROOT / 'configs/test_split.json').read_text(encoding='utf-8'))
    all25 = set(split25['development'] + split25['validation'] + split25['reserved_test'])
    assert not (all25 & set(freeze['dates_4h']))

    tasks = []
    for d in freeze['dates_4h']:
        for s in freeze['systems']:
            tasks.append(('core_4h', d, s))
            tasks.append(('rand_4h', d, s))
            tasks.append(('oosm_4h', d, s))
    for d in freeze['dates_24h']:
        for s in freeze['systems']:
            tasks.append(('long_24h', d, s))
    for d in freeze['dates_matched_gfz']:
        for s in ('gps', 'galileo'):
            tasks.append(('matched_gfz', d, s))

    print(f'Launching frozen 2026 external recomputation: {len(tasks)} shards on {workers} workers -> {out_dir}...', flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(proc_root),)) as pool:
        futs = [pool.submit(_run_date_system_shard, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(f'EXT2026 progress: {done}/{len(tasks)} shards ({time.time()-t0:.1f}s)', flush=True)

    df = pd.DataFrame(all_rows)
    df_core = df[df['suite'] == 'core_4h']
    df_rand = df[df['suite'] == 'rand_4h']
    df_24h = df[df['suite'] == 'long_24h']
    df_gfz = df[df['suite'] == 'matched_gfz']
    df_oosm = df[df['suite'] == 'oosm_4h']

    aggregate_summary(df_core, ['network', 'scenario', 'method']).to_csv(out_dir / 'external_2026_core_summary.csv', index=False)
    aggregate_summary(df_core, ['date', 'network', 'scenario', 'method']).to_csv(out_dir / 'external_2026_by_date.csv', index=False)
    aggregate_summary(df_rand, ['network', 'scenario', 'method']).to_csv(out_dir / 'external_2026_random_fault_summary.csv', index=False)
    build_rand_compound_by_date(df_rand).to_csv(out_dir / 'external_2026_rand_compound_by_date.csv', index=False)
    aggregate_summary(df_24h, ['network', 'scenario', 'method']).to_csv(out_dir / 'external_2026_24h_summary.csv', index=False)
    aggregate_summary(df_gfz, ['center', 'network', 'scenario', 'method']).to_csv(out_dir / 'external_2026_matched_gfz_summary.csv', index=False)
    aggregate_summary(df_oosm, ['network', 'scenario', 'method']).to_csv(out_dir / 'external_2026_oosm_sensitivity.csv', index=False)

    df_4h_all = pd.concat([df_core, df_rand], ignore_index=True)
    boot_df = date_cluster_bootstrap(
        df_4h_all, freeze['statistical_plan']['primary_contrasts'],
        n_boot=freeze['statistical_plan']['bootstrap_resamples'],
        seed=freeze['statistical_plan']['bootstrap_seed'],
    )
    boot_df.to_csv(out_dir / 'external_2026_hierarchical_bootstrap_holm.csv', index=False)

    ver = {
        'executed_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_s': float(time.time() - t0),
        'total_trajectories': int(len(df)),
        'counts_by_suite': df['suite'].value_counts().to_dict(),
        'all_finite': bool(np.isfinite(df['tail_mean_rmse_ns']).all()),
        'freeze_sha256': sha(ROOT / 'configs/external_2026_freeze.json'),
    }
    (out_dir / 'external_2026_verification.json').write_text(json.dumps(ver, indent=2), encoding='utf-8')
    print(f'EXTERNAL_2026_COMPLETE total_trajectories={len(df)} elapsed={time.time()-t0:.1f}s out={out_dir}', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Frozen 2026 external validation CLI (prints help cleanly when no mode flag is passed).')
    ap.add_argument('--check-manifests', action='store_true', help='Verify frozen hashes, date split, and saved summary CSV receipts (read-only).')
    ap.add_argument('--smoke-replay', action='store_true', help='Replay a single prepared 2026 4h input without modifying summary CSVs.')
    ap.add_argument('--run-full', action='store_true', help='Run the full 78,660-trajectory 2026 campaign.')
    ap.add_argument('--proc-dir', type=Path, default=DEFAULT_PROC_ROOT, help='Directory containing processed external_2026_* folders (default: data/processed).')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'results/external_2026_repro', help='Output directory for --run-full (default keeps results_summary/ intact).')
    ap.add_argument('--overwrite-summaries', action='store_true', help='Allow --run-full to overwrite results_summary/.')
    ap.add_argument('--workers', type=int, default=12, help='Worker processes for --run-full.')
    ap.add_argument('--date', type=str, default='2026-01-10', help='Date YYYY-MM-DD for --smoke-replay.')
    ap.add_argument('--system', type=str, default='galileo', choices=('gps', 'galileo', 'bds3'), help='Constellation for --smoke-replay.')
    ap.add_argument('--scenario', type=str, default='clock_jump', help='Scenario for --smoke-replay.')
    ap.add_argument('--network', type=str, default='T0_geometry', help='Network mode for --smoke-replay.')
    ap.add_argument('--rep', type=int, default=0, help='Repetition index (0..2) for --smoke-replay.')
    ap.add_argument('--methods', nargs='+', default=['bdsr', 'rdif'], help='Methods to evaluate in --smoke-replay.')
    args = ap.parse_args()

    if not (args.check_manifests or args.smoke_replay or args.run_full):
        ap.print_help()
        return

    proc_root = args.proc_dir if args.proc_dir.is_absolute() else (ROOT / args.proc_dir)
    if args.check_manifests:
        check_manifests()
    if args.smoke_replay:
        run_smoke_replay(proc_root, args.date, args.system, args.scenario, args.network, args.rep, args.methods)
    if args.run_full:
        out_dir = SUMMARY_DIR if args.overwrite_summaries else (args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir))
        run_full_campaign(proc_root, out_dir, args.workers)


if __name__ == '__main__':
    main()
