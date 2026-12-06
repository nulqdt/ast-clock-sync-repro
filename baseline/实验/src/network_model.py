import numpy as np
def weights(c,ij,n):
    i,j=ij; s=np.bincount(i,c,minlength=n)+np.bincount(j,c,minlength=n)
    return c/(1+np.maximum(s[i],s[j]))
def laplacian(w,ij,n):
    i,j=ij; L=np.zeros((n,n)); L[i,j]=-w; L[j,i]=-w
    np.fill_diagonal(L,-L.sum(axis=1)); return L
