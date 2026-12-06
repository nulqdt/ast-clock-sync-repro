"""Evaluate newly added methods (dkcf, rdif, bdsr_async_plus) + aerospace metrics
on the exact 2025 reserved 4-date paired benchmark (1,200 shared inputs, 4 dates x 3 systems
x 8 scenarios x 5 networks x 10 reps), AND run unified S10 compute/memory/comm benchmark.

Zero modifications to any of the 25 locked baseline files or existing frozen CSVs.
Outputs:
  02_Public_Reproducibility_Package/results_summary/reserved_2025_extended_methods.csv
  02_Public_Reproducibility_Package/results_summary/reserved_2025_aerospace_metrics.csv
  02_Public_Reproducibility_Package/results_summary/v2_computational_cost.csv
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import json
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'baseline/实验'))

from src.error_aware_observer import run as orig_run
from constructive_observers import run as constructive_run
from external_filter_observers import run as ext_filter_run
from external_sota_observers import run as sota_run, LOCKED_SOTA_CONFIG
from dynamic_link_transport import simulate_delivery
from product_observations import topology
from formal_study import construct_observations, SYSTEMS, DESIGN
from aerospace_metrics_helper import compute_aerospace_metrics

SUMMARY_DIR = ROOT / 'results_summary'
DEFAULT_PROC_RES = ROOT / 'data/processed/code_reserved'

_G = {}


def _init_w(proc_res_str: str):
    proto = json.loads((ROOT / 'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))
    design = json.loads(DESIGN.read_text(encoding='utf-8'))
    _G['proto'] = proto
    _G['cfg'] = proto['base_configuration']
    _G['design'] = design
    _G['scale'] = float(_G['cfg']['public_protocol']['reference_ns'])
    _G['proc_res'] = Path(proc_res_str)


def _run_shard(task):
    date_str, sys_name = task
    proto = _G['proto']
    cfg = _G['cfg']
    design = _G['design']
    scale = _G['scale']
    day = date_str.replace('-', '')
    seed_day = int(day) * 10 + SYSTEMS[sys_name]

    with np.load(_G['proc_res'] / f'{day}_{sys_name}.npz', allow_pickle=False) as f:
        product = {k: f[k] for k in ('x', 'time_s', 'positions_km', 'satellites')}
    pairs, visible, distance = topology(product['positions_km'], cfg['public_protocol']['neighbors'], 6371.0)
    modes = list(proto['modes'].items())

    methods_ext = ('dkcf', 'rdif', 'bdsr_async_plus')
    methods_aero = ('ea_adts', 'recovery_huber', 'student_t_q0.001_a0.5', 'dkcf', 'rdif', 'bdsr', 'bdsr_async', 'bdsr_async_plus')

    rows_ext = []
    rows_aero = []
    for case in design['scenarios']:
        sc_name = case['name']
        for rep in range(case['repetitions_per_date_system']):
            raw = construct_observations(cfg, seed_day, case, rep, product)
            du = np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'], seed_day, rep, 260])).random(visible.shape)
            for net, mode in modes:
                deliv = simulate_delivery(pairs, raw['x'].shape[1], raw['time_s'], visible, distance,
                                          raw['available'], raw['z'], raw['sigma'], mode, du)
                obs_phys = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                                z=deliv['z'], sigma=deliv['sigma'],
                                geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
                obs_norm = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                                z=deliv['z'] / scale, sigma=deliv['sigma'] / scale,
                                geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))

                # Evaluate aerospace metrics across all key methods on rep < 3 (all 4 dates x 3 sys x 8 sc x 5 net x 3 = 1,440 inputs)
                # and evaluate new methods (dkcf, rdif, bdsr_async_plus) across all 10 reps (1,200 inputs)
                run_set = methods_aero if rep < 3 else methods_ext
                for m in run_set:
                    extra = None
                    if m in ('ea_adts', 'recovery_huber'):
                        local_cfg = deepcopy(cfg)
                        internal = 'no_error' if m == 'recovery_huber' else m
                        if m == 'recovery_huber':
                            local_cfg['algorithm']['history_rate'] = 0.0
                        res = orig_run(obs_norm, local_cfg, internal)
                        est = res['estimate'] * scale
                        extra = res
                    elif m == 'student_t_q0.001_a0.5':
                        est = ext_filter_run(obs_phys, family='student_t', process_sd_ns_per_step=0.001, consensus_gain=0.5)['estimate']
                    elif m in ('dkcf', 'rdif'):
                        sp = LOCKED_SOTA_CONFIG[m]
                        kw = dict(process_sd_ns_per_step=sp['process_sd_ns_per_step'], consensus_gain=sp['consensus_gain'])
                        if m == 'rdif':
                            kw['huber_c'] = sp['huber_c']; kw['irls_iters'] = sp['irls_iters']
                        est = sota_run(obs_phys, method=m, **kw)['estimate']
                    else:
                        res = constructive_run(obs_norm, cfg, m)
                        est = res['estimate'] * scale
                        extra = res

                    vals = compute_aerospace_metrics(est, raw['x'], raw['time_s'], cfg, extra_result=extra,
                                                     compute_stability=(rep == 0 and sc_name in ('normal', 'clock_jump', 'storm_100')))
                    row = dict(date=date_str, system=sys_name, scenario=sc_name, network=net, repetition=rep, method=m, **vals)
                    if m in methods_ext:
                        rows_ext.append(row)
                    if rep < 3:
                        rows_aero.append(row)
    return rows_ext, rows_aero


def benchmark_compute_cost(proc_res: Path, out_dir: Path):
    """Unified single-core timing, peak memory (tracemalloc), and per-link message payload budget."""
    proto = json.loads((ROOT / 'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))
    cfg = proto['base_configuration']
    scale = float(cfg['public_protocol']['reference_ns'])
    with np.load(proc_res / '20251210_galileo.npz', allow_pickle=False) as f:
        product = {k: f[k] for k in ('x', 'time_s', 'positions_km', 'satellites')}
    pairs, visible, distance = topology(product['positions_km'], cfg['public_protocol']['neighbors'], 6371.0)
    sc = next(s for s in json.loads(DESIGN.read_text(encoding='utf-8'))['scenarios'] if s['name'] == 'storm_100')
    raw = construct_observations(cfg, 20251210 * 10 + 2, sc, 0, product)
    du = np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'], 20251210 * 10 + 2, 0, 260])).random(visible.shape)
    deliv = simulate_delivery(pairs, raw['x'].shape[1], raw['time_s'], visible, distance,
                              raw['available'], raw['z'], raw['sigma'], proto['modes']['T0_geometry'], du)
    obs_phys = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                    z=deliv['z'], sigma=deliv['sigma'],
                    geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
    obs_norm = dict(ij=pairs, time_s=raw['time_s'], available=deliv['available'],
                    z=deliv['z'] / scale, sigma=deliv['sigma'] / scale,
                    geom=np.zeros_like(deliv['sigma']), hw=np.zeros_like(deliv['sigma']))
    K = len(raw['time_s'])
    n_nodes = raw['x'].shape[1]
    m_edges = pairs.shape[1]

    comm_scalars = {
        'fixed': 2, 'robust': 2, 'ea_adts': 4, 'recovery_huber': 4,
        'kalman_q0.001_a0.5': 6, 'student_t_q0.001_a0.5': 6,
        'dkcf': 3, 'rdif': 3, 'bdsr': 4, 'bdsr_async': 5, 'bdsr_async_plus': 6,
    }
    cost_rows = []
    for m in comm_scalars:
        def invoke():
            if m in ('fixed', 'robust', 'ea_adts', 'recovery_huber'):
                lc = deepcopy(cfg)
                internal = 'no_error' if m == 'recovery_huber' else m
                if m == 'recovery_huber':
                    lc['algorithm']['history_rate'] = 0.0
                return orig_run(obs_norm, lc, internal)
            if m == 'kalman_q0.001_a0.5':
                return ext_filter_run(obs_phys, family='kalman', process_sd_ns_per_step=0.001, consensus_gain=0.5)
            if m == 'student_t_q0.001_a0.5':
                return ext_filter_run(obs_phys, family='student_t', process_sd_ns_per_step=0.001, consensus_gain=0.5)
            if m in ('dkcf', 'rdif'):
                sp = LOCKED_SOTA_CONFIG[m]
                kw = dict(process_sd_ns_per_step=sp['process_sd_ns_per_step'], consensus_gain=sp['consensus_gain'])
                if m == 'rdif':
                    kw['huber_c'] = sp['huber_c']; kw['irls_iters'] = sp['irls_iters']
                return sota_run(obs_phys, method=m, **kw)
            return constructive_run(obs_norm, cfg, m)

        # Warmup + 5 timed repeats + tracemalloc
        invoke()
        times_ms = []
        for _ in range(5):
            t1 = time.perf_counter()
            invoke()
            times_ms.append((time.perf_counter() - t1) * 1000.0)
        tracemalloc.start()
        invoke()
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        med_ms = float(np.median(times_ms))
        cost_rows.append(dict(
            method=m, nodes=n_nodes, edges=m_edges, epochs=K,
            window_runtime_ms=med_ms,
            ms_per_epoch=med_ms / K,
            peak_memory_kb=peak_bytes / 1024.0,
            scalars_per_active_link_epoch=comm_scalars[m],
            bytes_per_active_link_epoch=comm_scalars[m] * 8,
        ))
        print(f"[Cost] {m:22s}: {med_ms:6.2f} ms/4h ({med_ms/K:5.3f} ms/step) | mem={peak_bytes/1024.0:6.1f} KB | comm={comm_scalars[m]*8} B/link", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cost_rows).to_csv(out_dir / 'v2_computational_cost.csv', index=False)


def main():
    ap = argparse.ArgumentParser(description='2025 reserved extended-SOTA and aerospace-metrics reproduction.')
    ap.add_argument('--proc-dir', type=Path, default=DEFAULT_PROC_RES, help='Directory containing prepared 2025 reserved .npz files (default: data/processed/code_reserved).')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'results/reserved_2025_extended_repro', help='Output directory (default keeps results_summary/ intact).')
    ap.add_argument('--workers', type=int, default=12, help='Worker process count for --run-full.')
    ap.add_argument('--run-full', action='store_true', help='Execute all 1,200 reserved inputs across extended/aerospace methods.')
    ap.add_argument('--cost-only', action='store_true', help='Execute only the 2025-12-10 Galileo host-PC runtime/memory benchmark.')
    ap.add_argument('--overwrite-summaries', action='store_true', help='Write outputs directly into results_summary/ instead of --out-dir.')
    args = ap.parse_args()

    if not args.run_full and not args.cost_only:
        ap.print_help()
        print('\nSpecify --run-full or --cost-only to run (default prints help without overwriting summaries).')
        return

    proc_res = args.proc_dir if args.proc_dir.is_absolute() else (ROOT / args.proc_dir)
    out_dir = SUMMARY_DIR if args.overwrite_summaries else (args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir))
    if not (proc_res / '20251210_galileo.npz').exists():
        raise FileNotFoundError(f'Prepared reserved products not found in {proc_res}. Run prepare_final_products.py or pass --proc-dir.')

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmark_compute_cost(proc_res, out_dir)
    if args.cost_only and not args.run_full:
        print(f'COST_BENCHMARK_COMPLETE out={out_dir / "v2_computational_cost.csv"} elapsed={time.time()-t0:.1f}s', flush=True)
        return

    design = json.loads(DESIGN.read_text(encoding='utf-8'))
    tasks = [(d, s) for d in design['reserved_dates'] for s in design['systems']]
    rows_ext, rows_aero = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_w, initargs=(str(proc_res),)) as pool:
        for re, ra in pool.map(_run_shard, tasks):
            rows_ext.extend(re)
            rows_aero.extend(ra)

    df_ext = pd.DataFrame(rows_ext)
    df_aero = pd.DataFrame(rows_aero)
    from run_external_2026_study import aggregate_summary
    aggregate_summary(df_ext, ['network', 'scenario', 'method']).to_csv(out_dir / 'reserved_2025_extended_methods.csv', index=False)
    aggregate_summary(df_aero, ['network', 'scenario', 'method']).to_csv(out_dir / 'reserved_2025_aerospace_metrics.csv', index=False)
    print(f'RESERVED_2025_EXTENDED_COMPLETE ext_rows={len(df_ext)} aero_rows={len(df_aero)} out={out_dir} elapsed={time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
