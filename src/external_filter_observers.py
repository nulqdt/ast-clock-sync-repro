"""Independent relative-state filters with one causal consensus round.

State units are ns and ns per sampling interval. Input consists only of current
available relative phase, declared uncertainty, timestamps and edge endpoints.
The Gaussian and Student-t filters share F, Q, R, initialization and fusion.
The t update follows Roth et al. (ICASSP 2013), Eqs. (9), (12), with the
moment-matching option of Sec. 3.2. It does not apply Huber/history/recovery.
"""
import numpy as np


def scalar_update(mean, covariance, z, variance, family, nu=3.):
    """Vectorized scalar observation H=[1,0]; covariance, not t scale, in/out."""
    if family not in ('kalman', 'student_t'):
        raise ValueError('Unknown filter family')
    if nu <= 2 or not np.isfinite(nu):
        raise ValueError('Finite covariance requires finite nu > 2')
    if np.any(variance <= 0) or not np.isfinite(variance).all():
        raise ValueError('Positive finite observation variance required')
    residual = z - mean[:, 0]
    innovation_variance = covariance[:, 0, 0] + variance
    gain = covariance[:, :, 0] / innovation_variance[:, None]
    updated = mean + gain*residual[:, None]
    identity_minus_kh = np.broadcast_to(np.eye(2), covariance.shape).copy()
    identity_minus_kh[:, :, 0] -= gain
    joseph = (identity_minus_kh @ covariance @
              np.swapaxes(identity_minus_kh, 1, 2) +
              variance[:, None, None]*gain[:, :, None]*gain[:, None, :])
    nis = residual**2/innovation_variance
    factor = np.ones_like(nis)
    if family == 'student_t':
        # Predictive t scale = ((nu-2)/nu)*C. Conditional dof is nu+1.
        # Eq. (12c) -> posterior covariance factor (nu-2+NIS)/(nu-1).
        # Moment matching back to nu before the next prediction preserves C.
        factor = (nu-2.+nis)/(nu-1.)
    updated_covariance = factor[:, None, None]*joseph
    return updated, (updated_covariance +
                     np.swapaxes(updated_covariance, 1, 2))*.5, nis, factor


def run(obs, *, family, process_sd_ns_per_step, consensus_gain,
        initial_phase_sd_ns=10., initial_drift_sd_ns_per_step=10., nu=3.,
        diagnostics=False):
    pairs = np.asarray(obs['ij'], dtype=int)
    i, j = pairs
    if pairs.ndim != 2 or pairs.shape[0] != 2 or np.any(i == j):
        raise ValueError('Expected distinct undirected edge endpoints')
    n = int(pairs.max())+1
    edges = len(i)
    if len({tuple(sorted(p)) for p in pairs.T}) != edges:
        raise ValueError('Duplicate undirected edge')
    time = np.asarray(obs['time_s'], dtype=float)
    if len(time) < 1 or not np.isfinite(time).all():
        raise ValueError('Finite time vector required')
    if len(time) > 1 and (np.any(np.diff(time) <= 0) or
                         not np.allclose(np.diff(time), np.diff(time)[0])):
        raise ValueError('This adapter uses a regular sampling interval')
    if not 0 < consensus_gain <= 1 or process_sd_ns_per_step <= 0:
        raise ValueError('Positive process scale and gain in (0,1] required')
    if initial_phase_sd_ns <= 0 or initial_drift_sd_ns_per_step <= 0:
        raise ValueError('Positive initial uncertainty required')
    F = np.array([[1., 1.], [0., 1.]])
    Q = process_sd_ns_per_step**2*np.array([[1./3., .5], [.5, 1.]])
    edge_state = np.zeros((edges, 2))
    covariance = np.broadcast_to(np.diag(
        [initial_phase_sd_ns**2, initial_drift_sd_ns_per_step**2]),
        (edges, 2, 2)).copy()
    node_state = np.zeros((n, 2))
    trajectory = np.empty((len(time), n, 2))
    # Audit summaries, not a posterior covariance for the network estimate.
    audit = np.zeros((len(time), 6))
    if diagnostics:
        edge_trace = np.empty((len(time), edges, 2))
        covariance_trace = np.empty((len(time), edges, 2, 2))
    for k in range(len(time)):
        # k=0 is an update of the initial state, without fictitious propagation.
        if k:
            edge_state = edge_state @ F.T
            covariance = F @ covariance @ F.T + Q
            node_state = node_state @ F.T
        mask = np.asarray(obs['available'][k], dtype=bool)
        if mask.shape != (edges,):
            raise ValueError('Availability shape differs')
        active = np.flatnonzero(mask)
        factor = np.empty(0)
        nis = np.empty(0)
        if len(active):
            # Unavailable values are never read in any arithmetic.
            z = np.asarray(obs['z'][k, active], dtype=float)
            if not np.isfinite(z).all():
                raise ValueError('Nonfinite available observation')
            variance = np.zeros(len(active))
            for key in ('sigma', 'geom', 'hw'):
                value = np.asarray(obs[key][k, active], dtype=float)
                if not np.isfinite(value).all() or np.any(value < 0):
                    raise ValueError('Invalid available uncertainty: '+key)
                variance += value**2
            result = scalar_update(edge_state[active], covariance[active],
                                   z, variance, family, nu)
            edge_state[active], covariance[active], nis, factor = result
            degree = np.bincount(pairs[:, active].ravel(), minlength=n)
            w = 1./(1.+np.maximum(degree[i[active]], degree[j[active]]))
            innovation = (edge_state[active] -
                          (node_state[i[active]] - node_state[j[active]]))
            delta = np.zeros_like(node_state)
            np.add.at(delta, i[active], w[:, None]*innovation)
            np.add.at(delta, j[active], -w[:, None]*innovation)
            node_state = node_state + consensus_gain*delta
        if not np.isfinite(node_state).all() or not np.isfinite(covariance).all():
            raise FloatingPointError('Filter produced nonfinite state/covariance')
        trajectory[k] = node_state
        audit[k] = (len(active), float(nis.max()) if len(nis) else 0.,
                    float(factor.max()) if len(factor) else 0.,
                    float(covariance[:, 0, 0].max()),
                    float(covariance[:, 1, 1].max()),
                    float(np.linalg.det(covariance).min()))
        if diagnostics:
            edge_trace[k] = edge_state
            covariance_trace[k] = covariance
    out = dict(estimate=trajectory, filter_audit=audit,
               edge_state_final=edge_state, edge_covariance_final=covariance)
    if diagnostics:
        out.update(edge_state=edge_trace, edge_covariance=covariance_trace)
    return out
