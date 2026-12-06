"""Shared definitions for the locked final study; ordinary local Python."""
from pathlib import Path
import json, hashlib
import numpy as np
from product_observations import make_raw

ROOT=Path(__file__).resolve().parent.parent
DESIGN=ROOT/'configs/final_study_design.json'
FREEZE=ROOT/'configs/final_study_freeze.json'
SYSTEMS={'gps':1,'galileo':2,'bds3':3}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load_design():
    d=json.loads(DESIGN.read_text(encoding='utf-8'))
    for path,digest in d['source_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Design source changed: '+path)
    for path,digest in d['dependency_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Design dependency changed: '+path)
    return d


def require_freeze():
    d=load_design();f=json.loads(FREEZE.read_text(encoding='utf-8'))
    assert f['status']=='FROZEN_BEFORE_RESERVED_OUTCOMES' and f['design_sha256']==sha(DESIGN)
    assert f['development_check_verified'] and f['validation_selection_verified']
    split=json.loads((ROOT/'configs/test_split.json').read_text(encoding='utf-8'))
    assert d['reserved_dates']==split['reserved_test']
    assert not set(d['reserved_dates']) & set(split['development']+split['validation'])
    return d


def construct_observations(cfg,seed_day,case,rep,product):
    """Apply only the declared disturbance, leaving online inputs truth-free."""
    raw=make_raw(cfg,seed_day,case['observation_definition'],rep,product)
    increment=case['frequency_step_ns_per_sample']
    if increment:
        times=raw['time_s'];dt=cfg['dt_s'];k0=int(cfg['fault']['epoch_s']/dt)
        ramp=np.maximum(np.arange(len(times))-k0,0)*increment
        node=case['frequency_node_index']
        raw['x'][:,node,0]+=ramp
        raw['x'][k0+1:,node,1]+=increment/dt
        i,j=raw['ij']
        raw['z']+=ramp[:,None]*((i==node).astype(int)-(j==node).astype(int))[None,:]
    return raw
