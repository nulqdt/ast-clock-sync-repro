"""Aerospace engineering timing & reliability metrics for distributed clock observers.

Computes per-run engineering safety and time-frequency stability metrics:
  - Drift RMSE (tail and post-fault, in ns/s and ps/s)
  - Worst-node phase bound (max_i |e_i| over post-fault and tail windows, ns)
  - Post-attainment re-loss event flag, total out-of-spec duration (s), max continuous outage (s)
  - Overlapping Allan deviation (OADEV, dimensionless) and Time deviation (TDEV, ns)
    strictly over tau values with sufficient non-overlapping degrees of freedom.
"""
import numpy as np


def oadev_and_tdev(phase_err_ns: np.ndarray, dt_s: float, taus_s):
    """Vectorized overlapping ADEV (dimensionless) and TDEV (ns) averaged across nodes.

    Parameters
    ----------
    phase_err_ns : ndarray, shape (K, n)
        Zero-mean-centered phase error trajectory in ns.
    dt_s : float
        Sampling interval in seconds (e.g., 30.0).
    taus_s : sequence of float
        Averaging times tau (must be integer multiples of dt_s).
    """
    x = np.asarray(phase_err_ns, dtype=float)
    N, n = x.shape
    out_oadev = {}
    out_tdev = {}
    for tau in taus_s:
        m = int(round(float(tau) / dt_s))
        if m < 1 or not np.isclose(m * dt_s, float(tau)):
            continue
        # Require >= 4 samples for OADEV and >= 4 samples for ModADEV/TDEV
        if N - 2 * m >= 4:
            d2 = x[2 * m:] - 2.0 * x[m:N - m] + x[:N - 2 * m]  # shape (N-2m, n)
            oavar = np.mean(d2 * d2) / (2.0 * (m * dt_s) ** 2)
            # Note: x is in ns, dt_s is in s -> oavar has units (ns/s)^2 -> 1e-18; multiply by 1e-9 before sqrt for dimensionless!
            out_oadev[int(tau)] = float(np.sqrt(max(oavar, 0.0)) * 1e-9)
        else:
            out_oadev[int(tau)] = np.nan

        if N - 3 * m + 1 >= 4:
            d2 = x[2 * m:] - 2.0 * x[m:N - m] + x[:N - 2 * m]  # shape (N-2m, n)
            # Sliding window sum of length m along axis 0 via cumsum
            cs = np.vstack([np.zeros((1, n)), np.cumsum(d2, axis=0)])
            win_sum = cs[m:] - cs[:-m]  # shape (N-3m+1, n)
            modvar_ns2_s2 = np.mean(win_sum * win_sum) / (2.0 * (m ** 4) * (dt_s ** 2))
            tdev_ns = (float(tau) / np.sqrt(3.0)) * float(np.sqrt(max(modvar_ns2_s2, 0.0)))
            out_tdev[int(tau)] = tdev_ns
        else:
            out_tdev[int(tau)] = np.nan
    return out_oadev, out_tdev


def compute_aerospace_metrics(estimate: np.ndarray, truth: np.ndarray, times: np.ndarray, cfg: dict,
                              extra_result: dict = None, compute_stability: bool = False,
                              taus_s=(30, 60, 120, 300, 600)):
    """Compute core + aerospace engineering reliability metrics from one trajectory."""
    dt = float(cfg['dt_s'])
    scale = float(cfg['public_protocol']['reference_ns'])
    threshold = float(cfg['metrics']['threshold_ns']) * scale
    hold = int(cfg['metrics']['hold_steps'])
    tail_steps = int(cfg['metrics']['tail_steps'])
    fault_epoch = float(cfg['fault']['epoch_s'])
    start = int(round(fault_epoch / dt))

    p_err = estimate[:, :, 0] - truth[:, :, 0]
    p_err = p_err - p_err.mean(axis=1, keepdims=True)
    rmse = np.sqrt(np.mean(p_err * p_err, axis=1))
    max_node_err = np.max(np.abs(p_err), axis=1)

    # Estimate drift in ns/s (observers output ns/step -> divide by dt)
    d_err = (estimate[:, :, 1] / dt) - truth[:, :, 1]
    d_err = d_err - d_err.mean(axis=1, keepdims=True)
    drift_rmse = np.sqrt(np.mean(d_err * d_err, axis=1))

    # Confirmation & post-attainment re-loss
    onset_idx = None
    for idx in range(start, len(times) - hold + 1):
        if np.all(rmse[idx:idx + hold] <= threshold):
            onset_idx = idx
            break
    attained = int(onset_idx is not None)
    onset_s = float(times[onset_idx] - times[start]) if attained else np.nan
    conf_s = onset_s + (hold - 1) * dt if attained else np.nan
    horizon = float(times[-1] - fault_epoch)
    restricted_conf_s = conf_s if attained else horizon

    re_loss = 0
    if attained:
        conf_idx = onset_idx + hold - 1
        if conf_idx + 1 < len(times) and np.any(rmse[conf_idx + 1:] > threshold):
            re_loss = 1

    post = times >= fault_epoch
    stress = post & (times < fault_epoch + 3600.0)
    exceed = rmse[post] > threshold
    total_outage_s = float(np.sum(exceed) * dt)

    # Longest consecutive out-of-spec duration after fault onset
    max_streak = 0
    cur = 0
    for flag in exceed:
        if flag:
            cur += 1
            if cur > max_streak:
                max_streak = cur
        else:
            cur = 0
    max_consec_outage_s = float(max_streak * dt)

    out = dict(
        tail_mean_rmse_ns=float(rmse[-tail_steps:].mean()),
        post_fault_mean_rmse_ns=float(rmse[post].mean()),
        disturbance_mean_rmse_ns=float(rmse[stress].mean()) if np.any(stress) else float(rmse[post].mean()),
        post_fault_rmse_p95_ns=float(np.quantile(rmse[post], 0.95)),
        post_fault_rmse_p99_ns=float(np.quantile(rmse[post], 0.99)),
        threshold_ns=threshold,
        offline_attained=attained,
        offline_onset_s=onset_s,
        offline_confirmation_s=conf_s,
        restricted_confirmation_s=restricted_conf_s,
        confirmation_horizon_s=horizon,
        # Aerospace extensions:
        drift_tail_mean_rmse_ns_s=float(drift_rmse[-tail_steps:].mean()),
        drift_post_mean_rmse_ns_s=float(drift_rmse[post].mean()),
        worst_node_tail_max_ns=float(max_node_err[-tail_steps:].max()),
        worst_node_post_p95_ns=float(np.quantile(max_node_err[post], 0.95)),
        worst_node_post_max_ns=float(max_node_err[post].max()),
        re_loss_after_attain=re_loss,
        total_outage_post_s=total_outage_s,
        max_consec_outage_post_s=max_consec_outage_s,
        detection_events=int((extra_result['events'] == 1).sum()) if (extra_result and 'events' in extra_result) else 0,
        release_events=int((extra_result['events'] == 2).sum()) if (extra_result and 'events' in extra_result) else 0,
        drift_reset_events=int((np.abs(extra_result['drift_resets']) > 0).sum()) if (extra_result and 'drift_resets' in extra_result) else 0,
    )

    if compute_stability:
        # Compute OADEV and TDEV over the final steady segment (tail_steps samples, or post-recovery 50%)
        seg = p_err[-min(len(times), max(tail_steps, len(times) // 2)):]
        oadev, tdev = oadev_and_tdev(seg, dt, taus_s)
        for tau, val in oadev.items():
            out[f'oadev_tau{tau}s'] = val
        for tau, val in tdev.items():
            out[f'tdev_tau{tau}s_ns'] = val

    return out
