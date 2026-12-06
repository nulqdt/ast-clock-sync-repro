"""Analytical counterexamples and reset checks for the offline phase budget."""
import numpy as np
from phase_correction_budget import decompose,edge_divergence,center


def main():
    # Large local weighted degree does not correct disagreement between two
    # internally well-connected components. A weak bridge only slowly helps.
    ij=np.array([[0,2,1],[1,3,2]])
    error=np.array([1.,1.,-1.,-1.]);truth=np.zeros(4)
    for epsilon in (0.,1e-6):
        w=np.array([.5,.5,epsilon]);a=w>0
        measurement=np.where(a,0.,np.nan)
        update=-.8*edge_divergence(ij,w*(error[ij[0]]-error[ij[1]]),4)
        d=decompose(ij,w,error,truth,measurement,a,np.zeros(3),.8,
                    update,np.zeros(4),np.zeros(4,bool))
        np.testing.assert_allclose(d['error_rayleigh'],epsilon,atol=1e-15)
        assert np.min(np.bincount(ij.ravel(),weights=np.tile(w,2),minlength=4))>=.5
        if epsilon==0:np.testing.assert_array_equal(d['posterior_error_ns'],error)
    # Measurement forcing can cancel corrective feedback despite positive
    # weights. A nonzero replacement reset is correctly gauge-centered.
    ij=np.array([[0],[1]]);w=np.array([.4]);p=np.array([2.,-2.])
    z=np.array([4.]);u=np.zeros(2)
    d=decompose(ij,w,p,np.zeros(2),z,np.ones(1,bool),z,.8,u,
                np.array([-2.,0.]),np.array([True,False]))
    np.testing.assert_allclose(d['feedback_ns'],-d['forcing_ns'])
    np.testing.assert_allclose(d['posterior_error_ns'],[1.,-1.])
    # General deterministic identity, including a replacement at one node.
    rng=np.random.default_rng(713)
    ij=np.array(np.triu_indices(7,1));w=rng.random(21)/20
    p=rng.normal(size=7);truth=rng.normal(size=7);z=rng.normal(size=21)
    u=.8*edge_divergence(ij,w*(z-(p[ij[0]]-p[ij[1]])),7)
    release=np.arange(7)==3;reset=np.zeros(7);reset[3]=1.25
    d=decompose(ij,w,p,truth,z,np.ones(21,bool),np.zeros(21),.8,u,reset,release)
    actual=p+u;actual[release]=p[release]+reset[release]
    np.testing.assert_allclose(d['posterior_error_ns'],center(actual-truth))
    print('PHASE_CORRECTION_BUDGET_TESTS_PASS',flush=True)


if __name__=='__main__':main()
