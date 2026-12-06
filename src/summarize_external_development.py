"""Integrity-checked descriptive and paired summaries of the full grid."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT/'results/external_baseline_development'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    protocol = json.loads((ROOT/'configs/external_baseline_development.json').read_text(encoding='utf-8'))
    with (FOLDER/'records.csv').open(encoding='utf-8-sig',newline='') as f:
        records = list(csv.DictReader(f))
    assert len(records) == protocol['input_records']
    for row in records:
        path = (ROOT/row['file']).resolve()
        assert path.is_relative_to(ROOT)
        assert sha(path) == row['sha256'], row['file']
    df = pd.read_csv(FOLDER/'metrics.csv')
    key = ['day','system','scenario','repetition','network','method']
    assert not df.duplicated(key).any()
    assert len(df) == 4320
    expected = set(protocol['existing_reference_methods']+
                   protocol['additional_original_controls'])
    assert set(df[df.family=='original'].method) == expected
    summaries = []
    for (network,scenario,method),group in df.groupby(['network','scenario','method']):
        assert len(group) == 12 and group.day.nunique() == 4 and group.system.nunique() == 3
        tail = group.tail_mean_rmse_ns
        confirmed = group.loc[group.offline_attained==1,'offline_confirmation_s']
        summaries.append(dict(
            network=network,scenario=scenario,method=method,
            family=group.family.iloc[0],q=group.q.iloc[0],alpha=group.alpha.iloc[0],
            records=len(group),development_dates=4,constellations=3,
            tail_mean_ns=tail.mean(),tail_median_ns=tail.median(),
            tail_between_record_sd_ns=tail.std(ddof=1),
            tail_between_record_cv=tail.std(ddof=1)/tail.mean(),
            tail_record_q95_ns=tail.quantile(.95),
            nonattained_records=int((group.offline_attained==0).sum()),
            confirmed_records=len(confirmed),
            confirmation_median_among_attained_s=confirmed.median()))
    pd.DataFrame(summaries).to_csv(FOLDER/'summary.csv',index=False,encoding='utf-8-sig')
    paired = []
    paired_key = ['day','system','scenario','repetition','network']
    for control in sorted(expected):
        base = df[df.method==control]
        for (network,scenario,method),group in df[df.family!='original'].groupby(
                ['network','scenario','method']):
            merged = group.merge(base,on=paired_key,suffixes=('_filter','_control'),
                                 validate='one_to_one')
            assert len(merged) == 12
            delta = merged.tail_mean_rmse_ns_filter-merged.tail_mean_rmse_ns_control
            paired.append(dict(
                network=network,scenario=scenario,filter=method,control=control,pairs=12,
                tail_difference_mean_ns=delta.mean(),tail_difference_median_ns=delta.median(),
                lower_tail_records=int((delta < -1e-12).sum()),
                higher_tail_records=int((delta > 1e-12).sum()),
                equal_tail_records=int((abs(delta) <= 1e-12).sum()),
                filter_attains_control_misses=int(((merged.offline_attained_filter==1)&
                                                 (merged.offline_attained_control==0)).sum()),
                filter_misses_control_attains=int(((merged.offline_attained_filter==0)&
                                                 (merged.offline_attained_control==1)).sum())))
    pd.DataFrame(paired).to_csv(FOLDER/'paired.csv',index=False,encoding='utf-8-sig')
    summary = pd.DataFrame(summaries)
    for scenario in ('normal','clock_jump','storm_100'):
        subset = summary[(summary.network=='T0_geometry')&(summary.scenario==scenario)]
        print('SCENARIO',scenario,flush=True)
        for family in ('original','kalman','student_t'):
            rows = subset[subset.family==family]
            print(family,'mean-tail range',float(rows.tail_mean_ns.min()),
                  float(rows.tail_mean_ns.max()),'nonattained range',
                  int(rows.nonattained_records.min()),int(rows.nonattained_records.max()),
                  flush=True)
    print('EXTERNAL_SUMMARY_COMPLETE 36 input hashes; 4320 rows; '
          '360 groups; 1620 paired comparisons. Descriptive development results.',
          flush=True)


if __name__ == '__main__':
    main()
