"""Compute/replay all registered external-filter development configurations.

Common input archives are read without changing them. Standard CPython suffices.
--verify recomputes every numerical output; --limit is explicitly a subset.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
import argparse, csv, hashlib, itertools, json, platform, sys
import numpy as np
from external_filter_observers import run as external_run

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'baseline/实验'))
from src.error_aware_observer import run as original_run

PROTOCOL = ROOT/'configs/external_baseline_development.json'
OUTPUT = ROOT/'results/external_baseline_development'
SOURCES = ['src/external_filter_observers.py',
           'src/run_external_baseline_development.py',
           'baseline/实验/src/error_aware_observer.py',
           'baseline/实验/src/network_model.py',
           'baseline/实验/src/numerics.py']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inside(relative):
    path = (ROOT/relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Path outside project')
    return path


def compare(a, b, label=''):
    if isinstance(a, dict):
        assert set(a) == set(b), label
        for key in a:
            compare(a[key], b[key], label+'/'+key)
    elif isinstance(a, list):
        assert len(a) == len(b), label
        for index, (x, y) in enumerate(zip(a, b)):
            compare(x, y, label+'/'+str(index))
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11,
                                   equal_nan=True, err_msg=label)
    else:
        assert a == b, label


def metrics(estimate, truth, times, cfg):
    error = estimate[:, :, 0]-truth[:, :, 0]
    error -= error.mean(axis=1, keepdims=True)
    rmse = np.sqrt(np.mean(error**2, axis=1))
    threshold = cfg['metrics']['threshold_ns']*cfg['public_protocol']['reference_ns']
    start = int(cfg['fault']['epoch_s']/cfg['dt_s'])
    hold = cfg['metrics']['hold_steps']
    onset = None
    for index in range(start, len(times)-hold+1):
        if np.all(rmse[index:index+hold] <= threshold):
            onset = float(times[index]-times[start])
            break
    post = times >= cfg['fault']['epoch_s']
    stress = post & (times < 10800)
    return rmse, dict(
        tail_mean_rmse_ns=float(rmse[-cfg['metrics']['tail_steps']:].mean()),
        disturbance_mean_rmse_ns=float(rmse[stress].mean()),
        post_fault_rmse_p95_ns=float(np.quantile(rmse[post], .95)),
        post_fault_rmse_p99_ns=float(np.quantile(rmse[post], .99)),
        threshold_ns=threshold, offline_attained=int(onset is not None),
        offline_onset_s=onset,
        offline_confirmation_s=None if onset is None else onset+(hold-1)*cfg['dt_s'])


def execute(task):
    entry, verify, identity = task
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    cfg = json.loads((ROOT/'configs/dynamic_development_protocol.json').read_text(
        encoding='utf-8'))['base_configuration']
    source = inside(entry['file'])
    if sha(source) != entry['sha256']:
        raise ValueError('Saved input hash mismatch: '+source.name)
    expected = dict(identity, input_file=entry['file'], input_sha256=entry['sha256'])
    path = OUTPUT/source.name
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            saved_meta = json.loads(str(f['metadata_json']))
        compare(expected, saved_meta['identity'], 'identity')
        if not verify:
            return path.name, saved_meta['rows'], 'reused'
    elif verify:
        raise FileNotFoundError(path)
    with np.load(source, allow_pickle=False) as f:
        saved = {key: f[key] for key in f.files}
    old_meta = json.loads(str(saved['metadata_json']))
    compare(old_meta['network_order'], protocol['networks'], 'network order')
    input_row = old_meta['metrics'][0]
    arrays = {}
    rows = []
    common = {key: input_row[key] for key in ('day','system','scenario','repetition','nodes')}
    grid = list(itertools.product(protocol['families'],
                                 protocol['process_sd_ns_per_step'],
                                 protocol['consensus_gain']))
    config_order = [
        dict(name=f'{family}_q{q:g}_a{alpha:g}', family=family, q=q, alpha=alpha)
        for family,q,alpha in grid]
    scale = cfg['public_protocol']['reference_ns']
    for ni, network in enumerate(protocol['networks']):
        mask = saved[f'network{ni}_available']
        obs = dict(ij=saved['ij'], time_s=saved['time_s'], available=mask,
                   z=np.where(mask, saved['z'], np.nan),
                   sigma=np.where(mask, saved['sigma'], np.nan),
                   geom=np.zeros(mask.shape), hw=np.zeros(mask.shape))
        # Existing three controls: recalculate metrics, compare to saved table,
        # and reference their original arrays rather than duplicating them.
        for mi, method in enumerate(protocol['existing_reference_methods']):
            old = next(r for r in old_meta['metrics']
                       if r['network']==network and r['method']==method)
            estimate = saved[f'network{ni}_method{mi}_estimate']*scale
            _, values = metrics(estimate, saved['x'], saved['time_s'], cfg)
            for key, value in values.items():
                compare(value, old[key], network+'/'+method+'/'+key)
            rows.append(dict(common, network=network, method=method,
                             family='original', q=None, alpha=None,
                             provenance='existing paired control', **values))
        normalized = dict(obs)
        for key in ('z','sigma','geom','hw'):
            normalized[key] = obs[key]/scale
        for mi, method in enumerate(protocol['additional_original_controls']):
            local = deepcopy(cfg)
            arm = method
            if method == 'quality_huber':
                arm = 'no_recovery'
                local['algorithm']['history_rate'] = 0.
            result = original_run(normalized, local, arm)
            estimate = result['estimate']*scale
            rmse, values = metrics(estimate, saved['x'], saved['time_s'], cfg)
            prefix = f'network{ni}_control{mi}_'
            for key, value in result.items():
                arrays[prefix+key] = value
            arrays[prefix+'phase_rmse_ns'] = rmse
            rows.append(dict(common, network=network, method=method,
                             family='original', q=None, alpha=None,
                             provenance='additional paired control', **values))
        for mi, variant in enumerate(config_order):
            result = external_run(
                obs, family=variant['family'], process_sd_ns_per_step=variant['q'],
                consensus_gain=variant['alpha'],
                initial_phase_sd_ns=protocol['initial_phase_sd_ns'],
                initial_drift_sd_ns_per_step=protocol['initial_drift_sd_ns_per_step'],
                nu=protocol['student_t_dof'])
            rmse, values = metrics(result['estimate'], saved['x'], saved['time_s'], cfg)
            prefix = f'network{ni}_filter{mi}_'
            for key, value in result.items():
                arrays[prefix+key] = value
            arrays[prefix+'phase_rmse_ns'] = rmse
            rows.append(dict(common, network=network, method=variant['name'],
                             family=variant['family'], q=variant['q'],
                             alpha=variant['alpha'],
                             provenance='independent filter adapter', **values))
    metadata = dict(
        identity=expected, python=platform.python_version(), numpy=np.__version__,
        config_order=config_order, control_order=protocol['additional_original_controls'],
        network_order=protocol['networks'], rows=rows,
        units='External estimate: ns and ns/step. Original control estimate: normalized by reference_ns.',
        filter_audit_columns=['fresh_edges','maximum_NIS','maximum_t_covariance_factor',
                              'maximum_phase_variance','maximum_drift_variance',
                              'minimum_edge_covariance_determinant'],
        extra_state_payload='6 binary64 scalars per accepted undirected edge; excludes measurement/ID/timestamp overhead')
    if verify:
        with np.load(path, allow_pickle=False) as old:
            assert set(old.files) == set(arrays)|{'metadata_json'}
            for key, value in arrays.items():
                if value.dtype.kind in 'fc':
                    np.testing.assert_allclose(value, old[key], rtol=1e-10,
                                               atol=1e-11, equal_nan=True, err_msg=key)
                else:
                    np.testing.assert_array_equal(value, old[key], err_msg=key)
        compare(rows, saved_meta['rows'], path.name)
    else:
        arrays['metadata_json'] = np.array(json.dumps(metadata, ensure_ascii=False,
                                                       allow_nan=False))
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.savez_compressed(f, **arrays)
        temp.replace(path)
    return path.name, rows, 'verified' if verify else 'computed'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('Positive workers and limit required')
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    split = json.loads((ROOT/'configs/test_split.json').read_text(encoding='utf-8'))
    if protocol['reserved_test_execution_allowed']:
        raise ValueError('Development cannot authorize reserved test execution')
    manifest = inside(protocol['input_manifest'])
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        entries = list(csv.DictReader(f))
    assert len(entries) == protocol['input_records']
    allowed = {day.replace('-','') for day in split['development']}
    if any(Path(row['file']).name[:8] not in allowed for row in entries):
        raise ValueError('Non-development date in input manifest')
    identity = dict(protocol_sha256=sha(PROTOCOL), input_manifest_sha256=sha(manifest),
                    base_protocol_sha256=sha(ROOT/'configs/dynamic_development_protocol.json'),
                    source_sha256={s:sha(ROOT/s) for s in SOURCES},
                    reference_pdf_sha256=sha(ROOT/protocol['sources'][0]['local_pdf']))
    selected = entries if args.limit is None else entries[:args.limit]
    if not args.verify:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    print('EXTERNAL_DEVELOPMENT_START',len(selected),'of',len(entries),
          'inputs; 105 new outputs per input', flush=True)
    allrows, recordrows = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(execute,(row,args.verify,identity)) for row in selected]
        for index,future in enumerate(as_completed(pending),1):
            name,rows,status = future.result()
            allrows.extend(rows)
            recordrows.append(dict(file='results/external_baseline_development/'+name,
                                   sha256=sha(OUTPUT/name), new_outputs=105, existing_outputs=15))
            print('EXTERNAL_DEVELOPMENT_PROGRESS',index,'/',len(selected),name,status,flush=True)
    if len(selected) == len(entries):
        allrows.sort(key=lambda r:(r['day'],r['system'],r['scenario'],r['network'],r['method']))
        for filename,content in [('metrics.csv',allrows),
                                 ('records.csv',sorted(recordrows,key=lambda r:r['file']))]:
            path = OUTPUT/filename
            if args.verify:
                with path.open(encoding='utf-8-sig',newline='') as f:
                    old = list(csv.DictReader(f))
                assert len(old) == len(content)
                for a,b in zip(content,old):
                    for key,value in a.items():
                        if isinstance(value,float):
                            compare(value,float(b[key]),filename+'/'+key)
                        else:
                            assert ('' if value is None else str(value)) == b[key]
            else:
                with path.open('w',encoding='utf-8-sig',newline='') as f:
                    writer = csv.DictWriter(f,fieldnames=list(content[0]))
                    writer.writeheader()
                    writer.writerows(content)
    print('EXTERNAL_DEVELOPMENT_'+('VERIFIED' if args.verify else 'COMPLETE'),
          105*len(selected),'new outputs;',15*len(selected),'existing paired controls;',
          'FULL' if len(selected)==len(entries) else 'SUBSET',flush=True)


if __name__ == '__main__':
    main()
