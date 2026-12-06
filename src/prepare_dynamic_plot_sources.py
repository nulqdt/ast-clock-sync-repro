"""Export already computed diagnostic traces to a standard MATLAB CSV input."""
from pathlib import Path
import csv,hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
folder=ROOT/'results/dynamic_development'
with np.load(folder/'galileo_normal_diagnosis.npz',allow_pickle=False) as f:
    data={k:f[k] for k in f.files}
meta=json.loads(str(data['metadata_json']))
rows=[]
for case,(name,expected) in enumerate(sorted(meta['input_files'].items())):
    source=folder/name
    with source.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError('Input hash mismatch')
    with np.load(source,allow_pickle=False) as f:
        for mi,method in enumerate(meta['methods']):
            trace=data[f'case{case}_method{mi}_node_trace']
            spectrum=f[f'network0_method{mi}_spectral']
            lam={float(r[0]):float(r[1]) for r in spectrum}
            for k,t in enumerate(data[f'case{case}_time_s']):
                rows.append(dict(day=name[:8],method=method,time_s=float(t),
                    phase_error_ns=float(trace[k,0]),incoming_weight=float(trace[k,2]),
                    mean_history_before=float(trace[k,6]),mean_huber=float(trace[k,5]),
                    sampled_lambda2=lam.get(float(t),''),
                    error_rayleigh=float(data[f'case{case}_method{mi}_error_rayleigh'][k])))
with (folder/'galileo_diagnostic_plot.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('DYNAMIC_PLOT_SOURCE_EXPORTED',len(rows),'existing trace rows; no new simulation')
