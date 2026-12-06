"""Competitive distributed filtering baselines under the shared causal interface.

Implements two node-level two-state distributed Kalman-type benchmarks on the exact
normalized/physical observation interface used by ``external_filter_observers.py``
(inputs: edge indices ``ij``, timestamps ``time_s``, current mask ``available``,
accepted relative phase ``z`` in ns, declared ``sigma/geom/hw`` in ns; no truth,
no fault labels, no future observations):

  - ``dkcf``: Distributed Kalman-Consensus Information Filter adapted from
    Olfati-Saber (IEEE CDC 2009, doi:10.1109/CDC.2009.5399678) to pairwise
    relative clock measurements by exchanging predicted neighbor phase states
    and phase covariances so true inter-clock offsets are preserved.
  - ``rdif``: Robust Distributed Information Filter with IRLS Huber generalized
    M-estimation on standardized pairwise innovations, adapted from Gandhi & Mili
    (IEEE Trans. Signal Process. 2010, doi:10.1109/TSP.2009.2039731).
"""
import numpy as np

METHODS = ('dkcf', 'rdif')

LOCKED_SOTA_CONFIG = {
    'dkcf': {
        'process_sd_ns_per_step': 0.001,
        'consensus_gain': 0.2,
        'initial_phase_sd_ns': 10.0,
        'initial_drift_sd_ns_per_step': 10.0,
    },
    'rdif': {
        'process_sd_ns_per_step': 0.01,
        'huber_c': 4.0,
        'consensus_gain': 0.0,
        'irls_iters': 2,
        'initial_phase_sd_ns': 10.0,
        'initial_drift_sd_ns_per_step': 10.0,
    },
}


def run(obs, *, method='dkcf', process_sd_ns_per_step=0.01, consensus_gain=0.2,
        huber_c=2.5, irls_iters=2, initial_phase_sd_ns=10.0,
        initial_drift_sd_ns_per_step=10.0):
    """Run causal node-level DKCF or RDIF on physical-unit observations (ns)."""
    if method not in METHODS:
        raise ValueError('Unknown SOTA method: ' + str(method))
    pairs = np.asarray(obs['ij'], dtype=int)
    if pairs.ndim != 2 or pairs.shape[0] != 2 or np.any(pairs[0] == pairs[1]):
        raise ValueError('Expected distinct undirected edge endpoints')
    i, j = pairs
    n = int(pairs.max()) + 1
    edges = len(i)
    if len({tuple(sorted(p)) for p in pairs.T}) != edges:
        raise ValueError('Duplicate undirected edge')
    time = np.asarray(obs['time_s'], dtype=float)
    K = len(time)
    if K < 1 or not np.isfinite(time).all():
        raise ValueError('Finite time vector required')
    if K > 1 and (np.any(np.diff(time) <= 0) or not np.allclose(np.diff(time), np.diff(time)[0])):
        raise ValueError('Regular sampling interval required')
    if process_sd_ns_per_step <= 0 or not 0.0 <= consensus_gain <= 1.0:
        raise ValueError('Invalid process_sd or consensus_gain')
    if initial_phase_sd_ns <= 0 or initial_drift_sd_ns_per_step <= 0:
        raise ValueError('Positive initial uncertainty required')
    if method == 'rdif' and (huber_c <= 0 or irls_iters < 1):
        raise ValueError('Positive huber_c and irls_iters >= 1 required')

    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    Q = (process_sd_ns_per_step ** 2) * np.array([[1.0 / 3.0, 0.5], [0.5, 1.0]], dtype=float)

    x_hat = np.zeros((n, 2), dtype=float)
    P_hat = np.broadcast_to(
        np.diag([initial_phase_sd_ns ** 2, initial_drift_sd_ns_per_step ** 2]),
        (n, 2, 2),
    ).copy()

    trajectory = np.empty((K, n, 2), dtype=float)
    avail_all = np.asarray(obs['available'], dtype=bool)
    z_all = np.asarray(obs['z'], dtype=float)
    sig_all = np.asarray(obs['sigma'], dtype=float)
    geom_all = np.asarray(obs['geom'], dtype=float)
    hw_all = np.asarray(obs['hw'], dtype=float)

    for k in range(K):
        if k > 0:
            x_pred = x_hat @ F.T
            P_pred = F @ P_hat @ F.T + Q
        else:
            x_pred = x_hat.copy()
            P_pred = P_hat.copy()

        mask = avail_all[k]
        if mask.shape != (edges,):
            raise ValueError('Availability shape differs')
        active = np.flatnonzero(mask)

        if len(active) > 0:
            z = z_all[k, active]
            if not np.isfinite(z).all():
                raise ValueError('Nonfinite available observation')
            R_edge = np.zeros(len(active), dtype=float)
            for arr in (sig_all, geom_all, hw_all):
                vals = arr[k, active]
                if not np.isfinite(vals).all() or np.any(vals < 0):
                    raise ValueError('Invalid uncertainty input')
                R_edge += vals * vals
            R_edge = np.maximum(R_edge, 1e-12)

            ui = i[active]
            uj = j[active]
            # Directed endpoint pseudo-measurements from predicted neighbor states:
            # For edge (i -> j): b_i ~ b_pred_j + z; for (j -> i): b_j ~ b_pred_i - z
            resid_i = (x_pred[uj, 0] + z) - x_pred[ui, 0]
            resid_j = (x_pred[ui, 0] - z) - x_pred[uj, 0]
            r_eff_i = R_edge + P_pred[uj, 0, 0]
            r_eff_j = R_edge + P_pred[ui, 0, 0]

            deg = np.bincount(pairs[:, active].ravel(), minlength=n)
            metropolis_w = 1.0 / (1.0 + np.maximum(deg[ui], deg[uj]))

            if method == 'dkcf':
                info_00 = np.zeros(n, dtype=float)
                info_v0 = np.zeros(n, dtype=float)
                np.add.at(info_00, ui, 1.0 / r_eff_i)
                np.add.at(info_00, uj, 1.0 / r_eff_j)
                np.add.at(info_v0, ui, resid_i / r_eff_i)
                np.add.at(info_v0, uj, resid_j / r_eff_j)

                # Vectorized 2x2 information update: P_post = (P_pred^{-1} + S_i)^{-1}
                # Notice S_i = diag(info_00, 0): using Woodbury / analytic 2x2 inverse!
                det_p = np.maximum(P_pred[:, 0, 0] * P_pred[:, 1, 1] - P_pred[:, 0, 1] * P_pred[:, 1, 0], 1e-24)
                inv_00 = P_pred[:, 1, 1] / det_p + info_00
                inv_01 = -P_pred[:, 0, 1] / det_p
                inv_11 = P_pred[:, 0, 0] / det_p
                det_new = np.maximum(inv_00 * inv_11 - inv_01 * inv_01, 1e-24)
                P_new = np.empty_like(P_pred)
                P_new[:, 0, 0] = inv_11 / det_new
                P_new[:, 0, 1] = -inv_01 / det_new
                P_new[:, 1, 0] = P_new[:, 0, 1]
                P_new[:, 1, 1] = inv_00 / det_new

                dx = P_new[:, :, 0] * info_v0[:, None]
                if consensus_gain > 0.0:
                    cons_b = np.zeros(n, dtype=float)
                    np.add.at(cons_b, ui, metropolis_w * resid_i)
                    np.add.at(cons_b, uj, metropolis_w * resid_j)
                    dx[:, 0] += consensus_gain * cons_b * (P_new[:, 0, 0] / (P_new[:, 0, 0] + 1e-6))
                x_hat = x_pred + dx
                P_hat = P_new
            else:
                # RDIF (vectorized IRLS generalized M-estimator with Huber weights)
                x_curr = x_pred.copy()
                P_new = P_pred.copy()
                det_p = np.maximum(P_pred[:, 0, 0] * P_pred[:, 1, 1] - P_pred[:, 0, 1] * P_pred[:, 1, 0], 1e-24)
                pinv_00_base = P_pred[:, 1, 1] / det_p
                pinv_01_base = -P_pred[:, 0, 1] / det_p
                pinv_11_base = P_pred[:, 0, 0] / det_p
                s_tot = R_edge + P_pred[ui, 0, 0] + P_pred[uj, 0, 0]
                s_sqrt = np.sqrt(np.maximum(s_tot, 1e-12))

                for _it in range(irls_iters):
                    innov_i = (x_pred[uj, 0] + z) - x_curr[ui, 0]
                    innov_j = (x_pred[ui, 0] - z) - x_curr[uj, 0]
                    psi_i = np.minimum(1.0, huber_c / np.maximum(np.abs(innov_i) / s_sqrt, 1e-12))
                    psi_j = np.minimum(1.0, huber_c / np.maximum(np.abs(innov_j) / s_sqrt, 1e-12))

                    info_00 = np.zeros(n, dtype=float)
                    info_v0 = np.zeros(n, dtype=float)
                    np.add.at(info_00, ui, psi_i / r_eff_i)
                    np.add.at(info_00, uj, psi_j / r_eff_j)
                    np.add.at(info_v0, ui, (psi_i * resid_i) / r_eff_i)
                    np.add.at(info_v0, uj, (psi_j * resid_j) / r_eff_j)

                    inv_00 = pinv_00_base + info_00
                    det_new = np.maximum(inv_00 * pinv_11_base - pinv_01_base * pinv_01_base, 1e-24)
                    P_new[:, 0, 0] = pinv_11_base / det_new
                    P_new[:, 0, 1] = -pinv_01_base / det_new
                    P_new[:, 1, 0] = P_new[:, 0, 1]
                    P_new[:, 1, 1] = inv_00 / det_new

                    dx = P_new[:, :, 0] * info_v0[:, None]
                    if consensus_gain > 0.0:
                        cons_b = np.zeros(n, dtype=float)
                        np.add.at(cons_b, ui, psi_i * metropolis_w * resid_i)
                        np.add.at(cons_b, uj, psi_j * metropolis_w * resid_j)
                        dx[:, 0] += consensus_gain * cons_b * (P_new[:, 0, 0] / (P_new[:, 0, 0] + 1e-6))
                    x_curr = x_pred + dx
                x_hat = x_curr
                P_hat = P_new
        else:
            x_hat = x_pred
            P_hat = P_pred

        # Maintain strictly gauge-neutral network phase/drift mean without changing differences
        x_hat -= x_hat.mean(axis=0, keepdims=True)
        if not np.isfinite(x_hat).all() or not np.isfinite(P_hat).all():
            raise FloatingPointError('External SOTA filter produced nonfinite state/covariance')
        trajectory[k] = x_hat

    return dict(estimate=trajectory, covariance_final=P_hat)
