"""Analytical, causal and relabeling checks for the two external adapters."""
from copy import deepcopy
import numpy as np
from external_filter_observers import run, scalar_update


def main():
    m = np.array([[2., -.5]])
    C = np.array([[[4., 1.], [1., 2.]]])
    z, R = np.array([5.]), np.array([2.])
    mean, cov, nis, factor = scalar_update(m, C, z, R, 'kalman')
    np.testing.assert_allclose(mean, [[4., 0.]])
    expected = C[0] - np.outer(C[0, :, 0], C[0, 0])/6.
    np.testing.assert_allclose(cov[0], expected)
    tmean, tcov, _, tfactor = scalar_update(m, C, z, R, 'student_t', 3.)
    np.testing.assert_allclose(tmean, mean)
    # Independent direct t conditioning: scale C/3, delta^2=9/(6/3),
    # posterior dof=4, covariance = 2*(3+4.5)/4*(Joseph C)/3.
    np.testing.assert_allclose(tcov[0], 1.25*expected)
    np.testing.assert_allclose(tfactor, [1.25])
    gaussian_limit = scalar_update(m, C, z, R, 'student_t', 1e10)
    np.testing.assert_allclose(gaussian_limit[1], cov, rtol=1e-9)
    pairs = np.array(np.triu_indices(5, 1))
    K = 180
    slope = np.array([-2., -1., 0., 1., 2.])
    truth = np.arange(K)[:, None]*slope[None, :]
    z = truth[:, pairs[0]]-truth[:, pairs[1]]
    obs = dict(ij=pairs, time_s=np.arange(K)*30., z=z,
               sigma=np.full(z.shape, .02), geom=np.zeros(z.shape),
               hw=np.zeros(z.shape), available=np.ones(z.shape, bool))
    for family in ('kalman', 'student_t'):
        def go(x):
            return run(x, family=family, process_sd_ns_per_step=.01,
                       consensus_gain=.8, diagnostics=True)
        actual = go(obs)
        assert np.max(np.abs(actual['estimate'][-1, :, 0]-truth[-1])) < 1e-4
        assert np.linalg.eigvalsh(actual['edge_covariance']).min() > 0
        np.testing.assert_allclose(actual['estimate'].mean(axis=1), 0., atol=1e-12)
        altered = deepcopy(obs)
        altered['z'][70:] += 1e6
        altered['available'][70:] = False
        changed = go(altered)
        for key in ('estimate', 'edge_state', 'edge_covariance', 'filter_audit'):
            np.testing.assert_array_equal(actual[key][:70], changed[key][:70])
        prefix = {k: (v if k=='ij' else v[:70]) for k,v in obs.items()}
        short = go(prefix)
        np.testing.assert_array_equal(short['estimate'], actual['estimate'][:70])
        unavailable = deepcopy(obs)
        unavailable['available'][50:100, ::2] = False
        missing = deepcopy(unavailable)
        for key in ('z', 'sigma', 'geom', 'hw'):
            missing[key][~missing['available']] = np.nan
        np.testing.assert_array_equal(go(missing)['estimate'], go(unavailable)['estimate'])
        # Reversing all edge directions and order changes no node result.
        reverse = deepcopy(obs)
        reverse['ij'] = pairs[::-1, ::-1]
        for key in ('z', 'sigma', 'geom', 'hw', 'available'):
            reverse[key] = obs[key][:, ::-1].copy()
        reverse['z'] *= -1
        np.testing.assert_allclose(go(reverse)['estimate'], actual['estimate'],
                                   rtol=1e-11, atol=1e-11)
        # Relabeling nodes leaves the physical estimate equivariant.
        perm = np.array([3, 0, 4, 1, 2])
        relabeled = deepcopy(obs)
        relabeled['ij'] = perm[pairs]
        np.testing.assert_allclose(go(relabeled)['estimate'][:, perm],
                                   actual['estimate'], rtol=1e-11, atol=1e-11)
    print('EXTERNAL_FILTER_CONTRACT_PASS analytical t/KF, Gaussian limit, '
          'linear drift, PSD, causal prefix, unavailable NaN, edge and node labels')


if __name__ == '__main__':
    main()
