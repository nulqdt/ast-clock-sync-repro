"""Analytical disturbance and paired-statistic checks, without held-out data."""
from copy import deepcopy
import json
import numpy as np
import pandas as pd
from formal_study import ROOT,construct_observations
from summarize_final_study import bootstrap_difference


def main():
    base=json.loads((ROOT/'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))
    cfg=deepcopy(base['base_configuration']);cfg['fault']['epoch_s']=90.
    normal=next(s for s in cfg['scenarios'] if s['name']=='normal')
    # Simple three-node synthetic fixture, never included in study tables.
    xyz=np.array([[26000.,0,0],[25500.,2500.,0],[25000.,5000.,0]])
    product=dict(time_s=np.arange(8)*30.,x=np.zeros((8,3,2)),positions_km=np.broadcast_to(xyz,(8,3,3)),
                 satellites=np.array(['TEST1','TEST2','TEST3']))
    case=dict(observation_definition=normal,frequency_step_ns_per_sample=0.,frequency_node_index=0)
    original=construct_observations(cfg,1,case,0,product)
    changed=construct_observations(cfg,1,dict(case,frequency_step_ns_per_sample=.1),0,product)
    ramp=np.maximum(np.arange(8)-3,0)*.1;i,j=original['ij']
    np.testing.assert_allclose(changed['x'][:,0,0]-original['x'][:,0,0],ramp)
    np.testing.assert_allclose(changed['x'][4:,0,1]-original['x'][4:,0,1],.1/30)
    np.testing.assert_allclose(changed['z']-original['z'],ramp[:,None]*((i==0).astype(int)-(j==0).astype(int)),atol=1e-15)
    for k in ('sigma','available','beta','contamination'):np.testing.assert_array_equal(original[k],changed[k])
    np.testing.assert_array_equal(original['x'][:4],changed['x'][:4])
    # Deterministic difference within each of twelve strata; pairing and equal
    # stratum weights must survive unequal within-stratum replicate counts.
    rows=[]
    for day in range(4):
        for system in ('gps','galileo','bds3'):
            for rep in range(day+2):
                for method,offset in [('a',2.),('b',0.)]:
                    rows.append(dict(day=day,system=system,repetition=rep,scenario='s',network='n',method=method,
                                     tail=10*day+rep+offset))
    contrast=dict(scenario='s',network='n',method='a',comparator='b',metric='tail')
    result=bootstrap_difference(pd.DataFrame(rows),contrast,100,42)
    assert result['mean_difference']==result['ci_low']==result['ci_high']==2.
    print('FORMAL_STUDY_TESTS_PASS frequency units, onset, observation sign, unchanged random input, stratified pairing')


if __name__=='__main__':main()
