"""Small explicit NumPy numerical routines used by this experiment.
Cubic boundary condition: not-a-knot, as documented at
https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html
No SciPy code is copied; second-derivative interpolation system is solved directly.
"""
import numpy as np
class CubicSpline:
 def __init__(self,x,y,axis=0,extrapolate=False):
  if axis!=0 or extrapolate is not False:raise ValueError('Only axis=0, no extrapolation is supported')
  self.x=np.asarray(x,float);self.y=np.asarray(y,float)
  n=len(x);h=np.diff(self.x)
  if n<4 or len(self.y)!=n or np.any(h<=0) or not np.isfinite(self.y).all():raise ValueError('Need >=4 increasing knots and finite data')
  shape=(n,)+self.y.shape[1:];v=self.y.reshape(n,-1);a=np.zeros((n,n));rhs=np.zeros_like(v)
  a[0,:3]=[-h[1],h[0]+h[1],-h[0]]
  a[-1,-3:]=[-h[-1],h[-2]+h[-1],-h[-2]]
  idx=np.arange(1,n-1);a[idx,idx-1]=h[:-1];a[idx,idx]=2*(h[:-1]+h[1:]);a[idx,idx+1]=h[1:]
  slopes=np.diff(v,axis=0)/h[:,None];rhs[1:-1]=6*np.diff(slopes,axis=0)
  self.m=np.linalg.solve(a,rhs).reshape(shape)
 def __call__(self,t):
  t=np.asarray(t,float);j=np.clip(np.searchsorted(self.x,t,side='right')-1,0,len(self.x)-2)
  h=self.x[j+1]-self.x[j];left=self.x[j+1]-t;right=t-self.x[j]
  extra=(None,)*(self.y.ndim-1);hh=h[(...,)+extra];aa=left[(...,)+extra];bb=right[(...,)+extra]
  value=(self.m[j]*aa**3+self.m[j+1]*bb**3)/(6*hh)+(self.y[j]-self.m[j]*hh**2/6)*aa/hh+(self.y[j+1]-self.m[j+1]*hh**2/6)*bb/hh
  return np.where(((t<self.x[0])|(t>self.x[-1]))[(...,)+extra],np.nan,value)
def eigvalsh(a,check_finite=True):
 if check_finite and not np.isfinite(a).all():raise ValueError('Nonfinite matrix')
 return np.linalg.eigvalsh(a)
def connected_components(adj,directed=False,return_labels=False):
 if directed:raise ValueError('Only undirected connectivity is supported')
 a=np.asarray(adj,bool);a=a|a.T;n=len(a);labels=np.full(n,-1,int);components=0
 for seed in range(n):
  if labels[seed]>=0:continue
  labels[seed]=components;stack=[seed]
  while stack:
   u=stack.pop();neighbors=np.flatnonzero(a[u]&(labels<0));labels[neighbors]=components;stack.extend(neighbors.tolist())
  components+=1
 return (components,labels) if return_labels else components
