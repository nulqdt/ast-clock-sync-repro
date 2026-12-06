"""Hook-disable regression, causal inputs and coherence support contracts."""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
from coherence_history_observer import CoherentHistoryRelease,run

ROOT=Path(__file__).resolve().parent.parent


def main():
    pairs=np.array([[0,0,0],[1,2,3]])
    residual=np.array([[30.,0.],[30.,0.],[30.,0.]])
    def step(rule,rr=residual,mask=np.ones(3,bool)):
        return rule.step(pairs,rr,np.ones(3),mask,np.zeros(4,bool),2.)
    rule=CoherentHistoryRelease(4)
    assert not step(rule)[0].any()
    assert not step(rule)[0].any()
    edges,nodes,_,_=step(rule)
    assert edges.all() and nodes.tolist()==[True,False,False,False]
    assert not step(rule,-residual)[0].any()
    assert not step(rule,-residual)[0].any()
    assert step(rule,-residual)[0].all()
    assert not step(rule,mask=np.array([True,True,False]))[0].any()
    assert not step(rule,-residual)[0].any()
    bad=residual.copy();bad[:,0]=[100,0,0]
    assert not step(rule,bad)[0].any()
    cfg=json.loads((ROOT/'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))['base_configuration']
    for filename in ('20250710_galileo_normal_0000.npz','20250710_bds3_storm_100_0000.npz'):
        with np.load(ROOT/'results/dynamic_development'/filename,allow_pickle=False) as f:
            saved={k:f[k] for k in f.files}
        scale=cfg['public_protocol']['reference_ns']
        mask=saved['network0_available']
        obs=dict(ij=saved['ij'],time_s=saved['time_s'],available=mask,
                 z=np.where(mask,saved['z']/scale,np.nan),
                 sigma=np.where(mask,saved['sigma']/scale,np.nan),
                 geom=np.zeros(mask.shape),hw=np.zeros(mask.shape))
        disabled=run(obs,cfg,release_enabled=False)
        for key,value in disabled.items():
            if key.startswith('history_release_'):continue
            np.testing.assert_array_equal(value,saved['network0_method0_'+key],err_msg=key)
        actual=run(obs,cfg)
        altered=deepcopy(obs)
        altered['available'][200:]=False
        altered['z'][200:]=np.nan
        changed=run(altered,cfg)
        prefix={key:(value if key=='ij' else value[:200]) for key,value in obs.items()}
        short=run(prefix,cfg)
        for key in ('estimate','weights','events','history_release_nodes','history_release_edges'):
            np.testing.assert_array_equal(actual[key][:200],changed[key][:200],err_msg=key)
            np.testing.assert_array_equal(actual[key][:200],short[key],err_msg=key)
        pairs=obs['ij'];n=actual['estimate'].shape[1]
        for w in actual['weights']:
            degree=np.bincount(pairs[0],weights=w,minlength=n)+np.bincount(pairs[1],weights=w,minlength=n)
            assert np.all(w>=0) and degree.max()<1+1e-6
        assert actual['history_final'].min()>=cfg['algorithm']['history_floor']
        assert actual['history_final'].max()<=1.
    print('COHERENCE_HISTORY_CONTRACT_PASS disabled exact regression, support, sign, missing round, future/prefix and weight bounds')


if __name__=='__main__':main()
