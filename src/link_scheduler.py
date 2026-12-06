"""Causal deterministic per-slot undirected link-capacity scheduler.

The scheduler consumes only the current opportunity graph, current distances,
and its own past schedule. Terminal counts and slot length are external study
parameters; no specific flight hardware is implied. It does not implement
measurement delay, packet queues, acquisition or pointing dynamics.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class LinkScheduler:
    pairs: np.ndarray
    n_nodes: int
    terminals: int

    def __post_init__(self):
        pairs=np.asarray(self.pairs)
        if pairs.ndim!=2 or pairs.shape[0]!=2 or not np.issubdtype(pairs.dtype,np.integer):
            raise ValueError('pairs must be an integer array with shape (2, edges)')
        if self.n_nodes<1 or self.terminals<1 or not isinstance(self.terminals,int):
            raise ValueError('positive integer node and terminal counts required')
        if (pairs<0).any() or (pairs>=self.n_nodes).any() or (pairs[0]>=pairs[1]).any():
            raise ValueError('pairs must be distinct ordered endpoints inside the network')
        keys=[tuple(p) for p in pairs.T.tolist()]
        if len(set(keys))!=len(keys):raise ValueError('duplicate edges')
        self.pairs=pairs.astype(int,copy=True)
        self.last_served=np.full(pairs.shape[1],-1,dtype=np.int64)
        self.slot=0

    def step(self,visible,distance):
        """Return selected edges; degree never exceeds the per-node capacity."""
        visible=np.asarray(visible,dtype=bool)
        distance=np.asarray(distance,dtype=float)
        m=self.pairs.shape[1]
        if visible.shape!=(m,) or distance.shape!=(m,):raise ValueError('edge array shape mismatch')
        if not np.isfinite(distance[visible]).all() or (distance[visible]<=0).any():
            raise ValueError('visible links require positive finite distances')
        candidates=np.flatnonzero(visible)
        # Oldest last served first; distance and endpoint IDs break ties.
        i,j=self.pairs
        order=sorted(candidates,key=lambda e:(self.last_served[e],distance[e],i[e],j[e]))
        selected=np.zeros(m,dtype=bool);degree=np.zeros(self.n_nodes,dtype=int)
        for e in order:
            u,v=i[e],j[e]
            if degree[u]<self.terminals and degree[v]<self.terminals:
                selected[e]=True;degree[u]+=1;degree[v]+=1
        self.last_served[selected]=self.slot
        self.slot+=1
        return selected
