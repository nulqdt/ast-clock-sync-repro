"""Product-driven observations with an explicit, portable input interface.

The disturbance equations and random-stream ordering retain the original
study definition. Product data are arguments; no dataset cache is patched.
All reference states and fault labels are excluded from the observer input.
"""
import numpy as np

def topology(pos,neighbors,earth_radius):
 n=pos.shape[1];ij=np.array(np.triu_indices(n,1));i,j=ij;out=[];lengths=[]
 for xyz in pos:
  delta=xyz[j]-xyz[i];ll=np.einsum('ij,ij->i',delta,delta)
  u=np.clip(-np.einsum('ij,ij->i',xyz[i],delta)/ll,0,1)
  clear=np.linalg.norm(xyz[i]+u[:,None]*delta,axis=1)>earth_radius
  length=np.sqrt(ll);dist=np.full((n,n),np.inf);dist[i[clear],j[clear]]=length[clear];dist[j[clear],i[clear]]=length[clear]
  near=np.argsort(dist,axis=1)[:,:neighbors];directed=np.zeros((n,n),bool);np.put_along_axis(directed,near,True,axis=1)
  out.append(clear&(directed[i,j]|directed[j,i]));lengths.append(length)
 return ij,np.array(out),np.array(lengths)

def base_raw(cfg,day,sc,rep,product):
    d=product
    ij,a,lengths=topology(d['positions_km'],cfg['public_protocol']['neighbors'],6371.)
    i,j=ij;pos=d['positions_km']
    los=(pos[:,j]-pos[:,i])/lengths[:,:,None]
    nadir=-pos[:,i]/np.linalg.norm(pos[:,i],axis=2)[:,:,None]
    cosine=np.einsum('kmi,kmi->km',los,nadir)
    a=a.copy();x=d['x'].copy();K,n,_=x.shape;m=len(i);t=d['time_s'];s0=cfg['public_protocol']['reference_ns']
    # Separate named random streams, identical across scenarios and all methods.
    seed=np.random.SeedSequence([cfg['experiment_seed'],int(day),rep]);rngs=[np.random.default_rng(s) for s in seed.spawn(8)]
    q=rngs[0].integers(0,3,m)
    classes=np.array(cfg['public_protocol']['sigma_classes_ns'])
    if sc['quality_ratio']>1:classes=s0*np.array([1.,np.sqrt(sc['quality_ratio']),sc['quality_ratio']])
    sigedge=classes[q] if sc['heterogeneous'] else np.full(m,s0)
    sigma=np.broadcast_to(sigedge,(K,m)).copy()
    gnoise=rngs[1].normal(size=(K,m));uout=rngs[2].random((K,m));noise=gnoise*sigma
    model=sc['noise_model'];contam=np.zeros((K,m),bool)
    if model=='mixture':
        contam=uout<sc['outlier_probability'];noise*=np.where(contam,sc['outlier_sd_multiplier'],1.)
    elif model=='additive_impulse':
        contam=uout<sc['outlier_probability'];noise+=contam*rngs[3].normal(0,sc['outlier_sd_multiplier']*s0,(K,m))
    elif model=='student_t3':noise=rngs[3].standard_t(3,size=(K,m))*sigma/np.sqrt(3.)
    elif model=='markov':
        # Stationary bad-state probability 0.1; bad-state mean duration 10 samples.
        bad=uout[0]<.1;contam[0]=bad
        for k in range(1,K):
            bad=np.where(bad,uout[k]>=.1,uout[k]<(1./90.));contam[k]=bad
        noise*=np.where(contam,sc['outlier_sd_multiplier'],1.)
    signs=rngs[4].choice([-1.,1.],m)
    beta=sc['bias_scale']*s0*(.5*signs+.5*cosine)
    if sc['gradient']:
        pattern=rngs[4].normal(0,s0,n);beta=np.broadcast_to(pattern[i]-pattern[j],(K,m)).copy()
    fault=(t>=cfg['fault']['epoch_s'])&(t<cfg['fault']['epoch_s']+cfg['fault']['duration_s'])
    ufail=rngs[5].random((K,m)) if sc['deletion_mode']=='iid' else np.broadcast_to(rngs[5].random(m),(K,m))
    original=a.copy();a[fault]&=ufail[fault]>=sc['failure_rate']
    if sc['jump']:
        nodes=np.array([0,n//3,2*n//3]);amp=np.array([10.,-20.,10.])*cfg['public_protocol']['jump_threshold_ns']
        x[np.ix_(t>=cfg['fault']['epoch_s'],nodes,[0])]+=amp[None,:,None]
    z=x[:,i,0]-x[:,j,0]+beta+noise
    return dict(x=x,ij=ij,available=a,z=z,sigma=sigma,geom=np.zeros_like(sigma),hw=np.zeros_like(sigma),time_s=t,beta=beta,contamination=contam,original_available=original,satellites=d['satellites'])

def hold_time(y,threshold,start,hold,dt):
    ok=np.convolve((y<=threshold).astype(int),np.ones(hold,dtype=int),'valid')==hold
    k=np.flatnonzero(ok&(np.arange(len(ok))>=start))
    return float((k[0]-start)*dt) if len(k) else np.nan

def make_raw(cfg,day,sc,rep,product):
    raw=base_raw(cfg,day,sc,rep,product)
    if sc['noise_model']!='node_burst':return raw
    i,j=raw['ij'];K,n,_=raw['x'].shape
    streams=np.random.SeedSequence([cfg['experiment_seed'],int(day),rep]).spawn(8)
    rng=np.random.default_rng(streams[6]);u=rng.random((K,n));node_bad=np.zeros((K,n),bool)
    node_bad[0]=u[0]<sc['bad_node_probability']
    pbg=1./sc['bad_duration_samples'];pgb=sc['bad_node_probability']*pbg/(1-sc['bad_node_probability'])
    for k in range(1,K):node_bad[k]=np.where(node_bad[k-1],u[k]>=pbg,u[k]<pgb)
    interval=(raw['time_s']>=sc['noise_event_start_s'])&(raw['time_s']<sc['noise_event_end_s'])
    bad=(node_bad[:,i]|node_bad[:,j])&interval[:,None]
    mean=raw['x'][:,i,0]-raw['x'][:,j,0]+raw['beta'];noise=raw['z']-mean
    raw['z']=mean+noise*np.where(bad,sc['outlier_sd_multiplier'],1.)
    raw['contamination']=bad
    blackout_rng=np.random.default_rng(streams[7])
    raw['available'] &= ~(bad&(blackout_rng.random(bad.shape)<sc['conditional_blackout_probability']))
    return raw
