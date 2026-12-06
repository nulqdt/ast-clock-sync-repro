"""Deterministic implementation checks, separate from scientific performance trials.

Run with ordinary Python from any directory. No experiment outputs are changed.
"""
from copy import deepcopy
from pathlib import Path
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
EXP=ROOT/'baseline/实验'
sys.path.insert(0,str(EXP))
from src.error_aware_observer import run,METHODS
from src.network_model import weights,laplacian

def fixture():
    cfg=json.loads((EXP/'config/study_protocol.json').read_text(encoding='utf-8'))
    ij=np.array(np.triu_indices(5,1));K=90;m=ij.shape[1]
    t=np.arange(K,dtype=float)
    # Prescribed deterministic test signal, not a product-derived experiment.
    phase=0.03*t[:,None]*np.arange(5)[None,:]
    phase[65:,2]+=30
    z=phase[:,ij[0]]-phase[:,ij[1]]
    available=np.ones((K,m),bool)
    available[18:25,::2]=False
    available[72:75]=False
    return cfg,{'ij':ij,'available':available,'z':z,'sigma':np.ones_like(z),
                'geom':np.zeros_like(z),'hw':np.zeros_like(z),'time_s':t*cfg['dt_s']}

def same_prefix(a,b,stop):
    for key in ('estimate','weights','admitted','events','states','quarantine_streak','phase_resets'):
        np.testing.assert_array_equal(a[key][:stop],b[key][:stop],err_msg=key)

def main():
    cfg,obs=fixture()
    for method in METHODS:
        reference=run(obs,cfg,method)
        masked=deepcopy(obs)
        for key in ('z','sigma','geom','hw'):masked[key][~obs['available']]=np.nan
        candidate=run(masked,cfg,method)
        same_prefix(reference,candidate,len(obs['time_s']))
        np.testing.assert_array_equal(reference['history_final'],candidate['history_final'])
        future=deepcopy(obs);stop=66
        future['available'][stop:]=~future['available'][stop:]
        future['z'][stop:]+=400
        future['sigma'][stop:]*=9
        future['x']=np.full((90,5,2),np.inf)
        future['contamination']=np.ones((90,10),bool)
        same_prefix(reference,run(future,cfg,method),stop)
        shorter={key:(value if key=='ij' else value[:stop]) for key,value in obs.items()}
        same_prefix(reference,run(shorter,cfg,method),stop)
    ij=obs['ij'];n=5
    for exponent in (-12,-4,0,4,12):
        c=10.**exponent*np.arange(1,11,dtype=float)
        w=weights(c,ij,n)
        s=np.bincount(ij[0],c,minlength=n)+np.bincount(ij[1],c,minlength=n)
        degree=np.bincount(ij[0],w,minlength=n)+np.bincount(ij[1],w,minlength=n)
        assert np.all(degree<=s/(1+s)+1e-14)
        L=laplacian(w,ij,n)
        np.testing.assert_allclose(L,L.T,rtol=0,atol=1e-15)
        np.testing.assert_allclose(L.sum(axis=1),0,atol=1e-14)
        assert np.linalg.eigvalsh(L)[-1]<=2*degree.max()+1e-14
    zero=deepcopy(obs);zero['available'][:]=False
    for key in ('z','sigma','geom','hw'):zero[key][:]=np.nan
    a=run(zero,cfg,'ea_adts')
    assert np.isfinite(a['estimate']).all() and not a['weights'].any()
    np.testing.assert_array_equal(a['history_final'],np.ones(ij.shape[1]))
    print('OBSERVER_CONTRACT_PASS 13 configurations: unavailable placeholders, future availability/data, prefix truncation; local weight bounds; all-missing input.')
    print('SCOPE deterministic software checks; no scientific trial, fitted parameter or reserved date used.')

if __name__=='__main__':main()
