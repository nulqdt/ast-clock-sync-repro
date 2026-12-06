"""Small deterministic scheduler invariants, not a scientific experiment."""
import numpy as np
from link_scheduler import LinkScheduler

def test_schedule():
    n=6;pairs=np.array(np.triu_indices(n,1));m=pairs.shape[1]
    a=LinkScheduler(pairs,n,2);b=LinkScheduler(pairs,n,2)
    for k in range(12):
        visible=np.ones(m,bool);visible[(k+3)%m]=False
        dist=np.arange(m,dtype=float)+1
        selected=a.step(visible,dist);again=b.step(visible,dist)
        assert np.array_equal(selected,again)
        assert not np.any(selected&~visible)
        degree=np.bincount(pairs[:,selected].ravel(),minlength=n)
        assert np.all(degree<=2)
    try:LinkScheduler(np.array([[0,0],[1,1]]),2,1)
    except ValueError:pass
    else:raise AssertionError('Duplicate edges must fail')
    try:a.step(np.ones(m,bool),np.zeros(m))
    except ValueError:pass
    else:raise AssertionError('Invalid distances must fail')
    print('LINK_SCHEDULER_TEST_PASS capacity, visibility, determinism, invalid inputs')

if __name__=='__main__':test_schedule()
