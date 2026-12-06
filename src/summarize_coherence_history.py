"""Descriptive paired development attribution; all registered arms retained."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
FOLDER=ROOT/'results/coherence_history_development'


def main():
    records=pd.read_csv(FOLDER/'records.csv')
    assert len(records)==36
    for row in records.itertuples():
        path=(ROOT/row.file).resolve()
        assert path.is_relative_to(ROOT)
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==row.sha256
    df=pd.read_csv(FOLDER/'metrics.csv')
    key=['day','system','scenario','repetition','network']
    assert len(df)==1080 and not df.duplicated(key+['method']).any()
    summary=[]
    for (network,scenario,method),g in df.groupby(['network','scenario','method']):
        assert len(g)==12 and g.day.nunique()==4 and g.system.nunique()==3
        confirmation=g.loc[g.offline_attained==1,'offline_confirmation_s']
        summary.append(dict(network=network,scenario=scenario,method=method,records=12,
            tail_mean_ns=g.tail_mean_rmse_ns.mean(),tail_median_ns=g.tail_mean_rmse_ns.median(),
            tail_between_record_sd_ns=g.tail_mean_rmse_ns.std(ddof=1),
            nonattained_records=int((g.offline_attained==0).sum()),
            confirmation_median_among_attained_s=confirmation.median(),
            released_node_epochs=int(g.released_node_epochs.sum()),
            released_edge_epochs=int(g.released_edge_epochs.sum())))
    summary=pd.DataFrame(summary)
    summary.to_csv(FOLDER/'summary.csv',index=False,encoding='utf-8-sig')
    paired=[]
    for method in ('chr','chr_one_round','no_history'):
        for control in ('ea_adts','robust','recovery_huber'):
            m=df[df.method==method].merge(df[df.method==control],on=key,
                                         suffixes=('_new','_control'),validate='one_to_one')
            for (network,scenario),g in m.groupby(['network','scenario']):
                assert len(g)==12
                d=g.tail_mean_rmse_ns_new-g.tail_mean_rmse_ns_control
                paired.append(dict(network=network,scenario=scenario,method=method,
                    control=control,pairs=12,tail_mean_difference_ns=d.mean(),
                    tail_median_difference_ns=d.median(),
                    lower_tail_records=int((d < -1e-12).sum()),
                    higher_tail_records=int((d > 1e-12).sum()),
                    equal_tail_records=int((abs(d)<=1e-12).sum()),
                    new_attains_control_misses=int(((g.offline_attained_new==1)&
                                                  (g.offline_attained_control==0)).sum()),
                    new_misses_control_attains=int(((g.offline_attained_new==0)&
                                                  (g.offline_attained_control==1)).sum())))
    pd.DataFrame(paired).to_csv(FOLDER/'paired.csv',index=False,encoding='utf-8-sig')
    print(summary[summary.network=='T0_geometry'][
        ['scenario','method','tail_mean_ns','nonattained_records',
         'confirmation_median_among_attained_s','released_node_epochs']].to_string(index=False))
    print('CHR_SUMMARY_COMPLETE 36 archives verified, 90 descriptive groups, 135 paired comparisons')


if __name__=='__main__':main()
