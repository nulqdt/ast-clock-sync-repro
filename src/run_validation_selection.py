"""Registered validation grid, using ordinary Python and project-relative paths.

All parameter arms share saved observations, delivery masks and metrics. The
reserved dates cannot enter this runner. --verify re-executes numerical work.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse, csv, itertools, json, platform
import numpy as np
from product_observations import make_raw, topology
from dynamic_link_transport import simulate_delivery
from coherence_history_observer import run as candidate_run
from run_external_baseline_development import metrics, compare, sha, original_run, external_run

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = ROOT/'configs/validation_selection_protocol.json'
OUTPUT = ROOT/'results/validation_selection'
SYSTEMS = {'gps': 1, 'galileo': 2, 'bds3': 3}
SOURCES = ['src/run_validation_selection.py', 'src/prepare_validation_products.py',
           'src/prepare_development_products.py', 'src/product_observations.py',
           'src/dynamic_link_transport.py', 'src/link_scheduler.py',
           'src/coherence_history_observer.py', 'src/external_filter_observers.py',
           'src/run_external_baseline_development.py',
           'baseline/实验/src/error_aware_observer.py',
           'baseline/实验/src/network_model.py', 'baseline/实验/src/numerics.py']


def inside(relative):
    path = (ROOT/relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Path outside project')
    return path


def evaluate(estimate, truth, times, cfg):
    curve, values = metrics(estimate, truth, times, cfg)
    post = times >= cfg['fault']['epoch_s']
    values['post_fault_mean_rmse_ns'] = float(curve[post].mean())
    horizon = float(times[-1]-cfg['fault']['epoch_s'])
    values['restricted_confirmation_s'] = (values['offline_confirmation_s']
        if values['offline_attained'] else horizon)
    values['confirmation_horizon_s'] = horizon
    return curve, values


def execute(task):
    entry, scenario_name, repetition, identity, verify = task
    p = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    base = json.loads((ROOT/p['dynamic_protocol']).read_text(encoding='utf-8'))
    ext = json.loads((ROOT/p['external_protocol']).read_text(encoding='utf-8'))
    chrp = json.loads((ROOT/p['candidate_protocol']).read_text(encoding='utf-8'))
    cfg = base['base_configuration']
    day = entry['date'].replace('-', '')
    source = inside(entry['file'])
    if sha(source) != entry['sha256']:
        raise ValueError('Prepared input checksum mismatch')
    expected = dict(identity, product_file=entry['file'], product_sha256=entry['sha256'])
    path = OUTPUT/f'{day}_{entry["system"]}_{scenario_name}_{repetition:04d}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            oldmeta = json.loads(str(old['metadata_json']))
        compare(expected, oldmeta['identity'], path.name)
        if not verify:
            return path.name, oldmeta['rows'], 'reused'
    elif verify:
        raise FileNotFoundError(path)
    with np.load(source, allow_pickle=False) as f:
        product = {k: f[k] for k in ('x', 'time_s', 'positions_km', 'satellites')}
        assert json.loads(str(f['metadata_json']))['role'] == 'validation'
    scenario = next(s for s in base['scenarios'] if s['name'] == scenario_name)
    seed_day = int(day)*10+SYSTEMS[entry['system']]
    raw = make_raw(cfg, seed_day, scenario, repetition, product)
    pairs, visible, distance = topology(product['positions_km'], cfg['public_protocol']['neighbors'], 6371.)
    np.testing.assert_array_equal(pairs, raw['ij'])
    delay_rng = np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'], seed_day, repetition, 260]))
    delay_uniform = delay_rng.random(visible.shape)
    arrays = {k: raw[k] for k in ('x', 'ij', 'time_s', 'satellites', 'z', 'sigma',
                                'available', 'beta', 'contamination', 'original_available')}
    arrays.update(distance_km=distance, delay_uniform=delay_uniform)
    variants = [dict(name=f'{family}_q{q:g}_a{alpha:g}', family=family, q=q, alpha=alpha)
                for family, q, alpha in itertools.product(p['families'], p['process_sd_ns_per_step'], p['consensus_gain'])]
    method_order = p['original_controls'] + [a['name'] for a in chrp['arms']] + [v['name'] for v in variants]
    scale = cfg['public_protocol']['reference_ns']
    common = dict(day=day, system=entry['system'], scenario=scenario_name,
                  repetition=repetition, nodes=raw['x'].shape[1])
    rows = []
    for ni, (network, mode) in enumerate(base['modes'].items()):
        delivery = simulate_delivery(pairs, raw['x'].shape[1], raw['time_s'], visible, distance,
                                     raw['available'], raw['z'], raw['sigma'], mode, delay_uniform)
        for key, value in delivery.items():
            if key not in ('z', 'sigma'):
                arrays[f'network{ni}_{key}'] = value
        obs = dict(ij=pairs, time_s=raw['time_s'], available=delivery['available'],
                   z=delivery['z'], sigma=delivery['sigma'],
                   geom=np.zeros_like(delivery['sigma']), hw=np.zeros_like(delivery['sigma']))
        norm = dict(obs)
        for key in ('z', 'sigma', 'geom', 'hw'):
            norm[key] = obs[key]/scale

        def save(result, method, family, q=None, alpha=None, normalized=False):
            estimate = result['estimate']*scale if normalized else result['estimate']
            if not np.isfinite(estimate).all():
                raise FloatingPointError('Non-finite estimate; retain partial files and investigate '+method)
            curve, values = evaluate(estimate, raw['x'], raw['time_s'], cfg)
            prefix = f'network{ni}_method{method_order.index(method)}_'
            for key, value in result.items():
                arrays[prefix+key] = estimate if key == 'estimate' else value
            arrays[prefix+'phase_rmse_ns'] = curve
            rows.append(dict(common, network=network, method=method, family=family,
                q=q, alpha=alpha, **values,
                detection_events=int((result['events'] == 1).sum()) if 'events' in result else None,
                release_events=int((result['events'] == 2).sum()) if 'events' in result else None))

        for method in p['original_controls']:
            local = deepcopy(cfg); internal = method
            if method in ('recovery_huber', 'quality_huber'):
                internal = 'no_error' if method == 'recovery_huber' else 'no_recovery'
                local['algorithm']['history_rate'] = 0.
            save(original_run(norm, local, internal), method, 'original', normalized=True)
        for arm in chrp['arms']:
            result = candidate_run(norm, cfg, arm['method'], release_enabled=arm['release_enabled'],
                                   hold_steps=arm['hold_steps'])
            save(result, arm['name'], 'candidate' if arm['release_enabled'] else 'ablation', normalized=True)
        for arm in variants:
            result = external_run(obs, family=arm['family'], process_sd_ns_per_step=arm['q'],
                consensus_gain=arm['alpha'], initial_phase_sd_ns=ext['initial_phase_sd_ns'],
                initial_drift_sd_ns_per_step=ext['initial_drift_sd_ns_per_step'], nu=ext['student_t_dof'])
            save(result, arm['name'], arm['family'], arm['q'], arm['alpha'])
    meta = dict(identity=expected, role='validation', python=platform.python_version(), numpy=np.__version__,
                rows=rows, method_order=method_order, network_order=list(base['modes']), seed_day=seed_day,
                units='All saved estimates: ns and ns per 30-s step. Reference x: ns and ns/s. Other observer diagnostics retain original normalization.',
                candidate_status='Fixed development candidate and one-round ablation; not tuned on validation.',
                input_information='Observers receive endpoints, current timestamps, accepted z and declared sigma only; no x, beta or contamination labels.')
    if verify:
        with np.load(path, allow_pickle=False) as old:
            assert set(old.files) == set(arrays)|{'metadata_json'}
            for key, value in arrays.items():
                if value.dtype.kind in 'fc':
                    np.testing.assert_allclose(value, old[key], rtol=1e-10, atol=1e-11, equal_nan=True, err_msg=key)
                else:
                    np.testing.assert_array_equal(value, old[key], err_msg=key)
        compare(rows, oldmeta['rows'], 'metrics')
    else:
        arrays['metadata_json'] = np.array(json.dumps(meta, ensure_ascii=False, allow_nan=False))
        with path.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f, **arrays)
        path.with_suffix('.tmp').replace(path)
    return path.name, rows, 'verified' if verify else 'computed'


def write_or_check(path, rows, verify):
    if verify:
        with path.open(encoding='utf-8-sig', newline='') as f:
            old = list(csv.DictReader(f))
        assert len(old) == len(rows)
        for new, stored in zip(rows, old):
            for key, value in new.items():
                if isinstance(value, float):
                    compare(value, float(stored[key]), key)
                else:
                    assert ('' if value is None else str(value)) == stored[key], key
    else:
        with path.open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('Positive counts required')
    p = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    split = json.loads((ROOT/'configs/test_split.json').read_text(encoding='utf-8'))
    assert p['dates'] == split['validation'] and not p['reserved_test_execution_allowed']
    assert not set(p['dates']) & set(split['development']+split['reserved_test'])
    with (ROOT/p['product_manifest']).open(encoding='utf-8-sig', newline='') as f:
        entries = list(csv.DictReader(f))
    assert len(entries) == 12
    assert {(e['date'], e['system']) for e in entries} == set(itertools.product(p['dates'], SYSTEMS))
    assert all(e['role'] == 'validation' for e in entries)
    identity = dict(protocol_sha256=sha(PROTOCOL), source_sha256={s: sha(ROOT/s) for s in SOURCES},
        dependency_protocol_sha256={p[k]: sha(ROOT/p[k]) for k in ('dynamic_protocol', 'external_protocol', 'candidate_protocol')},
        product_manifest_sha256=sha(ROOT/p['product_manifest']))
    assert identity['source_sha256'] == p['frozen_source_sha256'], 'Source changed after validation registration'
    assert identity['dependency_protocol_sha256'] == p['dependency_protocol_sha256']
    tasks = [(e, s, rep, identity, args.verify) for e in entries for s in p['scenarios'] for rep in p['repetitions']]
    assert len(tasks) == p['input_records']
    selected = tasks if args.limit is None else tasks[:args.limit]
    if not args.verify:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    elif not OUTPUT.is_dir():
        raise FileNotFoundError(OUTPUT)
    print('VALIDATION_SELECTION_START', len(selected), 'of', len(tasks), 'paired inputs', flush=True)
    rows, records = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(execute, task) for task in selected]
        for index, future in enumerate(as_completed(pending), 1):
            name, values, status = future.result()
            rows.extend(values)
            records.append(dict(file='results/validation_selection/'+name, sha256=sha(OUTPUT/name), outputs=len(values)))
            print('VALIDATION_SELECTION_PROGRESS', index, '/', len(selected), name, status, flush=True)
    if len(selected) == len(tasks):
        rows.sort(key=lambda r: (r['day'], r['system'], r['scenario'], r['repetition'], r['network'], r['method']))
        records.sort(key=lambda r: r['file'])
        assert len(rows) == p['outputs']
        write_or_check(OUTPUT/'metrics.csv', rows, args.verify)
        write_or_check(OUTPUT/'records.csv', records, args.verify)
        if args.verify:
            evidence = dict(status='PASS', scope='ALL_REGISTERED_VALIDATION_OUTPUTS_RECOMPUTED',
                            input_records=len(selected), outputs=len(rows), identity=identity,
                            completed_utc=datetime.now(timezone.utc).isoformat(),
                            metrics_sha256=sha(OUTPUT/'metrics.csv'), records_sha256=sha(OUTPUT/'records.csv'),
                            numerical_tolerance=dict(rtol=1e-10, atol=1e-11))
            (OUTPUT/'verification.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding='utf-8')
    print('VALIDATION_SELECTION_'+('VERIFIED' if args.verify else 'COMPLETE'), len(rows),
          'outputs', 'FULL' if len(selected) == len(tasks) else 'SUBSET', flush=True)


if __name__ == '__main__':
    main()
