"""Select one global setting per external family using the registered rule.

All grid settings and unfavorable outcomes remain in the output tables.
Validation selection is not a reserved-test performance estimate.
"""
from pathlib import Path
import itertools, json
import numpy as np
import pandas as pd
from run_validation_selection import ROOT, PROTOCOL, OUTPUT, sha

KEY = ['day', 'system', 'scenario', 'repetition', 'network']


def rank_grid(df, protocol):
    data = df[df.family.isin(protocol['families'])]
    scores = data.groupby(['family', 'method', 'q', 'alpha'], as_index=False).agg(
        records=('method', 'size'), selection_score_ns=('post_fault_mean_rmse_ns', 'mean'),
        tail_mean_ns=('tail_mean_rmse_ns', 'mean'),
        post_p99_mean_ns=('post_fault_rmse_p99_ns', 'mean'),
        restricted_confirmation_mean_s=('restricted_confirmation_s', 'mean'),
        attained=('offline_attained', 'sum'))
    scores['not_attained'] = scores['records']-scores['attained']
    scores = scores.sort_values(['family']+protocol['selection']['sort_columns'], kind='stable')
    scores['rank_within_family'] = scores.groupby('family').cumcount()+1
    scores['selected'] = scores.rank_within_family.eq(1)
    return scores.reset_index(drop=True)


def main():
    p = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    if sha(Path(__file__)) != p['analysis_source_sha256']:
        raise ValueError('Analysis differs from registered source')
    records = pd.read_csv(OUTPUT/'records.csv')
    df = pd.read_csv(OUTPUT/'metrics.csv')
    assert len(records) == p['input_records'] and len(df) == p['outputs']
    assert not df.duplicated(KEY+['method']).any()
    methods = set(df.method)
    assert len(methods) == p['methods_per_network']
    expected_keys = set(itertools.product([int(x.replace('-', '')) for x in p['dates']],
        p['systems'], p['scenarios'], p['repetitions'], p['networks'], methods))
    actual_keys = set(df[KEY+['method']].itertuples(index=False, name=None))
    assert actual_keys == expected_keys, 'Incomplete parameter/scenario pairing'
    for row in records.itertuples():
        path = (ROOT/row.file).resolve()
        assert path.is_relative_to(ROOT) and sha(path) == row.sha256
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f['metadata_json']))
        assert meta['identity']['protocol_sha256'] == sha(PROTOCOL)
        assert len(meta['rows']) == row.outputs
        local = df[(df.day == int(path.name[:8])) & (df.system == meta['rows'][0]['system'])
                   & (df.scenario == meta['rows'][0]['scenario'])
                   & (df.repetition == meta['rows'][0]['repetition'])].sort_values(['network', 'method'])
        stored = pd.DataFrame(meta['rows']).sort_values(['network', 'method'])
        stored['day'] = stored['day'].astype(int)
        pd.testing.assert_frame_equal(local.reset_index(drop=True), stored.reset_index(drop=True),
                                      check_dtype=False, atol=1e-11, rtol=1e-10)
    scores = rank_grid(df, p)
    scores.to_csv(OUTPUT/'parameter_scores.csv', index=False, encoding='utf-8-sig')
    selected = scores[scores.selected]
    assert len(selected) == len(p['families'])
    summary = df.groupby(['network', 'scenario', 'method'], as_index=False).agg(
        records=('method', 'size'), mean_post_rmse_ns=('post_fault_mean_rmse_ns', 'mean'),
        mean_tail_rmse_ns=('tail_mean_rmse_ns', 'mean'),
        max_tail_rmse_ns=('tail_mean_rmse_ns', 'max'),
        median_tail_rmse_ns=('tail_mean_rmse_ns', 'median'),
        mean_post_p99_ns=('post_fault_rmse_p99_ns', 'mean'),
        attained=('offline_attained', 'sum'),
        restricted_confirmation_s=('restricted_confirmation_s', 'mean'))
    summary['not_attained'] = summary['records']-summary['attained']
    summary.to_csv(OUTPUT/'summary.csv', index=False, encoding='utf-8-sig')
    ref = df[df.method.eq('robust')][KEY+['tail_mean_rmse_ns', 'post_fault_mean_rmse_ns', 'offline_attained']]
    paired = df.merge(ref, on=KEY, suffixes=('', '_huber'), validate='many_to_one')
    for metric in ('tail_mean_rmse_ns', 'post_fault_mean_rmse_ns'):
        paired[metric+'_difference_vs_huber'] = paired[metric]-paired[metric+'_huber']
    paired.to_csv(OUTPUT/'paired_vs_huber.csv', index=False, encoding='utf-8-sig')
    evidence_path = OUTPUT/'verification.json'
    evidence = json.loads(evidence_path.read_text(encoding='utf-8')) if evidence_path.exists() else None
    verified = bool(evidence and evidence['status'] == 'PASS' and
        evidence['metrics_sha256'] == sha(OUTPUT/'metrics.csv') and
        evidence['records_sha256'] == sha(OUTPUT/'records.csv') and
        evidence['identity']['protocol_sha256'] == sha(PROTOCOL))
    decision = dict(status='VALIDATION_SELECTION_COMPLETE', protocol_sha256=sha(PROTOCOL),
        metrics_sha256=sha(OUTPUT/'metrics.csv'), records_sha256=sha(OUTPUT/'records.csv'),
        complete_numeric_replay_pass=verified, selected=selected.to_dict(orient='records'),
        criterion=p['selection'], scope=p['scope'], reserved_test_used=False,
        chr_selected=False, candidate_status='Fixed candidate and ablations assessed without validation retuning; no superiority decision is implied.')
    (OUTPUT/'selection.json').write_text(json.dumps(decision, indent=2, allow_nan=False), encoding='utf-8')
    print(selected[['family', 'method', 'records', 'selection_score_ns', 'not_attained']].to_string(index=False))
    print('VALIDATION_SUMMARY_COMPLETE', len(df), 'outputs; complete numerical replay', verified)


if __name__ == '__main__':
    main()
