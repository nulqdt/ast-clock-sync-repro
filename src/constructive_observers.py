"""Constructive budget- and drift-safe observers derived from the phase-error budget.

Implements two unified causal observers built on the exact shared input interface
of the baseline observer:
  - ``bdsr`` (Budget-/Drift-Safe Recovery): removes persistent edge-history lock-in
    and destructive coupling normalization, decouples finite-difference drift-channel
    confidence and Huber scaling from impulsive phase bursts, and performs
    post-jump slope-consistent drift resets at quarantine release.
  - ``bdsr_async`` (Asynchronous Multi-Slot BDSR): identical to ``bdsr`` whenever
    synchronous peer degree >= 3, and falls back to a causal timestamped sliding-window
    peer buffer (W = 8 epochs) under single-contact scheduling (e.g., T1/1).

No reference truth, injected fault label, or future observation enters any calculation.
"""
from pathlib import Path
import sys
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / 'baseline/实验'))
from src.network_model import weights, laplacian
from src.numerics import eigvalsh, connected_components
from external_filter_observers import scalar_update

METHODS = ('bdsr', 'bdsr_async', 'bdsr_async_plus')

LOCKED_CONFIG = {
    'bdsr': {
        'drift_scale_floor_ratio': 0.5,
        'drift_release_gate_floor_multiple': 1.5,
        'drift_slope_consistency_floor_multiple': 3.0,
        'precision_weighted_center': True,
        'async_window': 0,
        'async_drift_prop_sd': 0.25,
    },
    'bdsr_async': {
        'drift_scale_floor_ratio': 0.5,
        'drift_release_gate_floor_multiple': 1.5,
        'drift_slope_consistency_floor_multiple': 3.0,
        'precision_weighted_center': True,
        'async_window': 8,
        'async_drift_prop_sd': 0.25,
    },
    'bdsr_async_plus': {
        'drift_scale_floor_ratio': 0.5,
        'drift_release_gate_floor_multiple': 1.5,
        'drift_slope_consistency_floor_multiple': 3.0,
        'precision_weighted_center': True,
        'async_window': 8,
        'async_drift_prop_sd': 0.25,
        'edge_memory_q_ns': 0.001,
        'edge_memory_nu': 3.0,
        'edge_memory_gain': 0.5,
        'quorum_threshold': 0.50,
        'quorum_warmup_steps': 30,
    },
}


def _weighted_huber_center(values, inv_var=None, scale=2.0, kappa=2.5):
    """Robust location of peer-based phase candidates with optional precision weights."""
    values = np.asarray(values, dtype=float)
    if inv_var is None:
        base_w = np.ones_like(values)
        center = float(np.median(values))
    else:
        base_w = np.maximum(np.asarray(inv_var, dtype=float), 1e-12)
        order = np.argsort(values)
        vs, ws = values[order], base_w[order]
        cdf = np.cumsum(ws) / np.sum(ws)
        center = float(vs[np.searchsorted(cdf, 0.5)])
    denom_scale = max(float(scale), 1e-12)
    for _ in range(5):
        t = np.abs(values - center) / denom_scale
        ww = base_w * np.minimum(1.0, kappa / np.maximum(t, 1e-12))
        total_w = float(np.sum(ww))
        if total_w > 0.0:
            center = float(np.sum(ww * values) / total_w)
    return center


def _run_core(obs, cfg, method='bdsr', *, compute_spectral=False):
    """Execute locked ``bdsr`` or ``bdsr_async`` on normalized observer inputs."""
    if method not in METHODS:
        raise ValueError('Unknown constructive method: ' + str(method))
    spec = LOCKED_CONFIG[method]
    async_window = int(spec['async_window'])
    async_drift_prop_sd = float(spec['async_drift_prop_sd'])
    precision_weighted = bool(spec['precision_weighted_center'])

    ij = np.asarray(obs['ij'], dtype=int)
    i, j = ij
    n = int(ij.max() + 1)
    K, m = len(obs['time_s']), len(i)
    ac, mc = cfg['algorithm'], cfg['metrics']
    dt = float(cfg['dt_s'])

    alpha = float(ac['alpha'])
    kappa = float(ac['huber_kappa'])
    scale_floor = float(ac['scale_floor_ns'])
    drift_scale_floor = float(spec['drift_scale_floor_ratio']) * scale_floor
    drift_gate = float(spec['drift_release_gate_floor_multiple']) * scale_floor
    slope_tol = max(float(spec['drift_slope_consistency_floor_multiple']) * scale_floor, 6.0)
    acq_steps = int(ac['acquisition_steps'])
    jump_thr = float(ac['jump_threshold_ns'])
    noise_mult = float(ac.get('recovery_noise_sigma', 6.0))
    vote_frac = float(ac.get('recovery_vote_fraction', 0.6))
    min_neighbors = int(ac['min_vote_neighbors'])
    needed = int(ac['quarantine_steps'])
    max_gap = int(ac['history_max_gap_steps'])
    prob_steps = int(ac['probation_steps'])
    if needed < 1 or not 0.5 < vote_frac <= 1.0:
        raise ValueError('Recovery requires positive hold length and a strict majority.')

    avail_all = np.asarray(obs['available'], dtype=bool)
    z_all = np.asarray(obs['z'], dtype=float)
    sigma_all = np.asarray(obs['sigma'], dtype=float)
    geom_all = np.asarray(obs['geom'], dtype=float)
    hw_all = np.asarray(obs['hw'], dtype=float)

    hat = np.zeros((n, 2), dtype=float)
    prev = np.zeros(m, dtype=float)
    prev_variance = np.zeros(m, dtype=float)
    prevk = np.full(m, -10000, dtype=int)
    quarantined = np.zeros(n, dtype=bool)
    streak = np.zeros(n, dtype=int)
    probation = np.zeros(n, dtype=int)
    confidence = np.full(n, 400.0, dtype=float)
    confidence_d = np.full(n, 400.0, dtype=float)

    q_center_hist = np.zeros((n, max(needed, 2)), dtype=float)
    q_epoch_hist = np.full((n, max(needed, 2)), -10000, dtype=int)

    buf_k = np.full(m, -10000, dtype=int)
    buf_z = np.zeros(m, dtype=float)
    buf_var = np.zeros(m, dtype=float)
    buf_pred_i0 = np.zeros(m, dtype=float)
    buf_pred_j0 = np.zeros(m, dtype=float)
    buf_pred_i1 = np.zeros(m, dtype=float)
    buf_pred_j1 = np.zeros(m, dtype=float)
    buf_change_sign = np.zeros(m, dtype=np.int8)
    node_last_reset_k = np.full(n, -10000, dtype=int)
    node_det_k = np.full(n, -10000, dtype=int)
    node_jump_start_k = np.full(n, -10000, dtype=int)
    node_pre_jump_d = np.zeros(n, dtype=float)

    inc_edges = [np.flatnonzero((i == u) | (j == u)) for u in range(n)]
    inc_other = [np.where(i[es] == u, j[es], i[es]) for u, es in enumerate(inc_edges)]
    inc_sign = [np.where(i[es] == u, 1.0, -1.0) for u, es in enumerate(inc_edges)]

    trajectory = np.zeros((K, n, 2), dtype=float)
    ws = np.zeros((K, m), dtype=np.float32)
    admitted = np.zeros((K, m), dtype=bool)
    events = np.zeros((K, n), dtype=np.int8)
    states = np.zeros((K, n), dtype=np.int8)
    streak_trace = np.zeros((K, n), dtype=np.int16)
    phase_resets = np.zeros((K, n), dtype=np.float64)
    drift_resets = np.zeros((K, n), dtype=np.float64)
    metrics = []

    scale_floor_sq = scale_floor * scale_floor
    drift_floor_sq = drift_scale_floor * drift_scale_floor
    conf_floor = 0.5 * scale_floor_sq
    conf_d_floor = 0.5 * drift_floor_sq

    for k in range(K):
        predicted = hat.copy()
        predicted[:, 0] += predicted[:, 1]

        a = avail_all[k]
        z = np.zeros(m, dtype=float)
        budget = np.zeros(m, dtype=float)
        if np.any(a):
            za = z_all[k, a]
            if not np.isfinite(za).all():
                raise ValueError('Non-finite available observation')
            z[a] = za
            sa = sigma_all[k, a]
            ga = geom_all[k, a]
            ha = hw_all[k, a]
            if not (np.isfinite(sa).all() and np.isfinite(ga).all() and np.isfinite(ha).all()):
                raise ValueError('Non-finite available uncertainty')
            budget[a] = sa * sa + ga * ga + ha * ha

        gap = k - prevk
        valid = a & (gap > 0) & (gap <= max_gap)
        y = np.zeros((m, 2), dtype=float)
        y[:, 0] = z
        if np.any(valid):
            y[valid, 1] = (z[valid] - prev[valid]) / gap[valid]
        residual = y - (predicted[i] - predicted[j])

        short_now = valid & (gap <= 2)
        change_now = (z - prev) - (predicted[i, 1] - predicted[j, 1]) * gap
        thr_now = np.maximum(jump_thr, noise_mult * np.sqrt(budget + prev_variance))
        pos_now = short_now & (change_now > thr_now)
        neg_now = short_now & (change_now < -thr_now)

        if async_window > 0 and np.any(a):
            short_async = valid & (gap <= max_gap)
            thr_async = np.maximum(
                jump_thr,
                noise_mult * np.sqrt(
                    budget + prev_variance + (async_drift_prop_sd * np.maximum(gap - 1, 0)) ** 2
                ),
            )
            pos_async = short_async & (change_now > thr_async)
            neg_async = short_async & (change_now < -thr_async)
            buf_k[a] = k
            buf_z[a] = z[a]
            buf_var[a] = budget[a]
            buf_pred_i0[a] = predicted[i[a], 0]
            buf_pred_j0[a] = predicted[j[a], 0]
            buf_pred_i1[a] = predicted[i[a], 1]
            buf_pred_j1[a] = predicted[j[a], 1]
            buf_change_sign[a] = 0
            buf_change_sign[pos_async] = 1
            buf_change_sign[neg_async] = -1

        if k >= acq_steps:
            counts = np.bincount(i[short_now], minlength=n) + np.bincount(j[short_now], minlength=n)
            posvotes = np.bincount(i[pos_now], minlength=n) + np.bincount(j[neg_now], minlength=n)
            negvotes = np.bincount(i[neg_now], minlength=n) + np.bincount(j[pos_now], minlength=n)
            votes = np.maximum(posvotes, negvotes)
            detected = (
                (votes >= min_neighbors)
                & (votes >= vote_frac * np.maximum(counts, 1))
                & ~quarantined
                & (probation == 0)
            )
            for node in np.flatnonzero(detected):
                es = inc_edges[node]
                es = es[short_now[es]]
                other = np.where(i[es] == node, j[es], i[es])
                es = es[~quarantined[other]]
                if len(es) < min_neighbors:
                    detected[node] = False
                    continue
                other = np.where(i[es] == node, j[es], i[es])
                sign = np.where(i[es] == node, 1.0, -1.0)
                offset = predicted[other, 0] + sign * z[es] - predicted[node, 0]
                uncertainty = np.sqrt(budget[es])
                if precision_weighted:
                    center = _weighted_huber_center(offset, 1.0 / (1.0 + budget[es]), scale_floor, kappa)
                else:
                    center = float(np.median(offset))
                compatible = np.abs(offset - center) <= np.maximum(scale_floor, 3.0 * uncertainty)
                phase_thr = max(jump_thr, 3.0 * float(np.median(uncertainty)))
                direction = 1 if posvotes[node] >= negvotes[node] else -1
                detected[node] = (
                    direction * center > phase_thr
                    and compatible.sum() >= min_neighbors
                    and compatible.sum() >= vote_frac * len(es)
                )

            if async_window > 0 and np.any(a):
                active_nodes = np.unique(ij[:, a].ravel())
                for node in active_nodes:
                    if quarantined[node] or probation[node] > 0 or detected[node]:
                        continue
                    if counts[node] >= min_neighbors:
                        continue
                    es = inc_edges[node]
                    other = inc_other[node]
                    sign = inc_sign[node]
                    age = k - buf_k[es]
                    fresh_buf = (
                        (age >= 0)
                        & (age < async_window)
                        & (buf_k[es] > node_last_reset_k[node])
                        & (buf_k[es] > node_last_reset_k[other])
                        & ~quarantined[other]
                    )
                    if fresh_buf.sum() < min_neighbors:
                        continue
                    es_b = es[fresh_buf]
                    sign_b = sign[fresh_buf]
                    age_b = age[fresh_buf]
                    ks_b = buf_k[es_b]
                    order = np.argsort(-ks_b)
                    es_b, sign_b, age_b, ks_b = es_b[order], sign_b[order], age_b[order], ks_b[order]
                    evote = sign_b * buf_change_sign[es_b]
                    if evote[0] == 0:
                        continue
                    dir0 = int(np.sign(evote[0]))
                    sub_es = es_b[:min_neighbors]
                    sub_sign = sign_b[:min_neighbors]
                    sub_age = age_b[:min_neighbors]
                    sub_ks = ks_b[:min_neighbors]
                    if np.sum(evote[:min_neighbors] == dir0) < min_neighbors:
                        continue
                    oldest_e = sub_es[-1]
                    d_ref = float(buf_pred_i1[oldest_e] if i[oldest_e] == node else buf_pred_j1[oldest_e])
                    pred_other_ke = np.where(i[sub_es] == node, buf_pred_j0[sub_es], buf_pred_i0[sub_es])
                    implied_phi_k = pred_other_ke + sub_sign * buf_z[sub_es] + d_ref * sub_age
                    offset_b = implied_phi_k - predicted[node, 0]
                    unc_b = np.sqrt(buf_var[sub_es] + (async_drift_prop_sd * sub_age) ** 2)
                    center_b = (
                        _weighted_huber_center(offset_b, 1.0 / (1.0 + unc_b * unc_b), scale_floor, kappa)
                        if precision_weighted
                        else float(np.median(offset_b))
                    )
                    comp_b = np.abs(offset_b - center_b) <= np.maximum(scale_floor, 3.0 * unc_b)
                    phase_thr_b = max(jump_thr, 3.0 * float(np.median(unc_b)))
                    if dir0 * center_b > phase_thr_b and comp_b.sum() >= min_neighbors:
                        detected[node] = True
                        node_jump_start_k[node] = int(sub_ks.min())
                        node_pre_jump_d[node] = d_ref

            quarantined |= detected
            streak[detected] = 0
            node_det_k[detected] = k
            events[k, detected] = 1

        quarantine_snapshot = quarantined.copy()
        ready = np.zeros(n, dtype=bool)
        centers = np.zeros(n, dtype=float)
        drift_candidates = np.full(n, np.nan, dtype=float)

        for node in np.flatnonzero(quarantine_snapshot):
            es = inc_edges[node]
            other = inc_other[node]
            sign = inc_sign[node]
            sync_mask = valid[es] & ~quarantine_snapshot[other]
            if sync_mask.sum() >= min_neighbors:
                es_u = es[sync_mask]
                other_u = other[sync_mask]
                sign_u = sign[sync_mask]
                cands = predicted[other_u, 0] + sign_u * z[es_u]
                inv_v = (1.0 / (1.0 + budget[es_u])) if precision_weighted else None
                centers[node] = _weighted_huber_center(cands, inv_v, scale_floor, kappa)
                if streak[node] < q_center_hist.shape[1]:
                    q_center_hist[node, streak[node]] = centers[node]
                    q_epoch_hist[node, streak[node]] = k
                else:
                    q_center_hist[node, :-1] = q_center_hist[node, 1:]
                    q_epoch_hist[node, :-1] = q_epoch_hist[node, 1:]
                    q_center_hist[node, -1] = centers[node]
                    q_epoch_hist[node, -1] = k
                streak[node] += 1
                if streak[node] >= needed:
                    ready[node] = True
                    if needed >= 3:
                        c0, c1, c2 = q_center_hist[node, 0], q_center_hist[node, 1], q_center_hist[node, 2]
                        t0, t1, t2 = q_epoch_hist[node, 0], q_epoch_hist[node, 1], q_epoch_hist[node, 2]
                        if t2 > t1 > t0:
                            d01 = (c1 - c0) / (t1 - t0)
                            d12 = (c2 - c1) / (t2 - t1)
                            d02 = (c2 - c0) / (t2 - t0)
                            if abs(d12 - d01) <= slope_tol:
                                drift_candidates[node] = d02
            elif async_window > 0:
                age = k - buf_k[es]
                start_k = max(node_jump_start_k[node], node_det_k[node] - async_window + 1)
                post_mask = (
                    (buf_k[es] >= start_k)
                    & (age >= 0)
                    & (age <= max(async_window, 8))
                    & ~quarantine_snapshot[other]
                )
                has_post_det = np.any(post_mask & (buf_k[es] > node_det_k[node]))
                if post_mask.sum() >= min_neighbors and has_post_det:
                    es_u = es[post_mask]
                    sign_u = sign[post_mask]
                    age_u = age[post_mask]
                    d_ref = node_pre_jump_d[node]
                    pred_other_ke = np.where(i[es_u] == node, buf_pred_j0[es_u], buf_pred_i0[es_u])
                    cands = pred_other_ke + sign_u * buf_z[es_u] + d_ref * age_u
                    unc_u = np.sqrt(buf_var[es_u] + (async_drift_prop_sd * age_u) ** 2)
                    centers[node] = _weighted_huber_center(cands, 1.0 / (1.0 + unc_u * unc_u), scale_floor, kappa)
                    drift_candidates[node] = d_ref
                    ready[node] = True
                elif k - node_det_k[node] > max(async_window + 4, 10):
                    quarantined[node] = False
                    streak[node] = 0
            else:
                streak[node] = 0

        gap_pos = np.maximum(gap, 1)
        gap_sq = gap_pos * gap_pos
        variance = budget * (1.0 + 2.0 / gap_sq) * 0.5
        predscale = np.maximum(confidence[i] + confidence[j], scale_floor_sq)
        scale = variance + predscale

        admitted_now = valid & ~quarantine_snapshot[i] & ~quarantine_snapshot[j]
        reset_edge = ready[i] | ready[j]
        admitted_now &= ~reset_edge

        g_phase = np.ones(m, dtype=float)
        g_drift = np.ones(m, dtype=float)
        if np.any(admitted_now):
            r_adm = residual[admitted_now]
            t_p = np.linalg.norm(r_adm, axis=1) / np.sqrt(scale[admitted_now])
            g_phase[admitted_now] = np.minimum(1.0, kappa / np.maximum(t_p, 1e-12))

            var_d = (budget[admitted_now] + prev_variance[admitted_now]) / gap_sq[admitted_now]
            predscale_d = np.maximum(confidence_d[i[admitted_now]] + confidence_d[j[admitted_now]], drift_floor_sq)
            t_d = np.abs(r_adm[:, 1]) / np.sqrt(var_d + predscale_d)
            g_drift[admitted_now] = np.minimum(1.0, kappa / np.maximum(np.maximum(t_d, t_p), 1e-12))

        ramp = np.minimum(1.0 - probation[i] / (prob_steps + 1),
                          1.0 - probation[j] / (prob_steps + 1))
        base = ramp * admitted_now
        w_p = weights(base * g_phase, ij, n)
        w_d = weights(base * g_drift, ij, n)

        val_p = alpha * w_p * residual[:, 0]
        val_d = alpha * w_d * residual[:, 1]
        update = np.zeros((n, 2), dtype=float)
        np.add.at(update[:, 0], i, val_p)
        np.add.at(update[:, 0], j, -val_p)
        np.add.at(update[:, 1], i, val_d)
        np.add.at(update[:, 1], j, -val_d)

        hat = predicted + update

        if np.any(ready):
            phase_resets[k, ready] = centers[ready] - predicted[ready, 0]
            hat[ready, 0] = centers[ready]
            hat[ready, 1] = predicted[ready, 1]
            for node in np.flatnonzero(ready):
                dc = drift_candidates[node]
                if np.isfinite(dc):
                    if (async_window > 0 and streak[node] < needed) or abs(dc - predicted[node, 1]) > drift_gate:
                        drift_resets[k, node] = dc - predicted[node, 1]
                        hat[node, 1] = dc
            quarantined[ready] = False
            node_last_reset_k[ready] = k
            events[k, ready] = 2

        confidence = np.maximum(conf_floor, 0.9 * confidence + 0.1 * np.sum(update * update, axis=1))
        confidence_d = np.maximum(conf_d_floor, 0.9 * confidence_d + 0.1 * (update[:, 1] * update[:, 1]))

        prevk[reset_edge] = -10000
        if np.any(a):
            prev[a] = z[a]
            prev_variance[a] = budget[a]
            prevk[a] = k
        probation = np.maximum(probation - 1, 0)
        probation[ready] = prob_steps
        streak_trace[k] = streak
        streak[ready] = 0
        states[k] = np.where(
            quarantined, 2,
            np.where(probation > 0, 3, np.where(k < acq_steps, 0, 1))
        )
        trajectory[k] = hat
        ws[k] = w_p
        admitted[k] = w_p > 0

        if compute_spectral and k % mc['spectrum_every_steps'] == 0:
            L = laplacian(w_p, ij, n)
            ev = eigvalsh(L, check_finite=False)
            start = max(0, k - mc['union_window_steps'] + 1)
            union = admitted[start:k + 1].any(axis=0)
            adj = np.zeros((n, n), dtype=float)
            adj[i[union], j[union]] = 1.0
            adj[j[union], i[union]] = 1.0
            nc = connected_components(adj, directed=False, return_labels=False)
            metrics.append([
                k * dt, max(0.0, float(ev[1])), float(ev[-1]),
                float(ev[-1] / ev[1]) if ev[1] > 1e-10 else np.nan,
                int(nc), float(w_p[w_p > 0].min()) if np.any(w_p > 0) else 0.0,
            ])

    return dict(
        estimate=trajectory,
        weights=ws,
        admitted=admitted,
        events=events,
        states=states,
        spectral=np.asarray(metrics) if metrics else np.zeros((0, 6)),
        quarantine_streak=streak_trace,
        phase_resets=phase_resets,
        drift_resets=drift_resets,
    )


def _run_edge_memory_track(obs, cfg, q_ns=0.001, nu=3.0, gain=0.5,
                           use_oosm=False, arrival_epochs=None, raw_z_all=None, raw_sigma_all=None):
    """Parallel causal Student-t edge-state track + quorum-coverage monitor (normalized units)."""
    ij = np.asarray(obs['ij'], dtype=int)
    i, j = ij
    n = int(ij.max() + 1)
    K, m = len(obs['time_s']), len(i)
    ac = cfg['algorithm']
    scale = float(cfg['public_protocol']['reference_ns'])
    max_gap = int(ac['history_max_gap_steps'])
    min_neighbors = int(ac['min_vote_neighbors'])

    avail_all = np.asarray(obs['available'], dtype=bool)
    z_all = np.asarray(obs['z'], dtype=float)
    sigma_all = np.asarray(obs['sigma'], dtype=float)
    geom_all = np.asarray(obs['geom'], dtype=float)
    hw_all = np.asarray(obs['hw'], dtype=float)

    q_norm = q_ns / scale
    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    Q = (q_norm ** 2) * np.array([[1.0 / 3.0, 0.5], [0.5, 1.0]], dtype=float)
    edge_state = np.zeros((m, 2), dtype=float)
    edge_cov = np.broadcast_to(
        np.diag([(10.0 / scale) ** 2, (10.0 / scale) ** 2]), (m, 2, 2)
    ).copy()
    edge_seen = np.zeros(m, dtype=bool)
    node_state = np.zeros((n, 2), dtype=float)
    prevk = np.full(m, -10000, dtype=int)
    ema_quorum = 1.0
    quorum_trace = np.zeros(K, dtype=float)
    mem_traj = np.zeros((K, n, 2), dtype=float)

    oosm_by_arr = {}
    if use_oosm and arrival_epochs is not None and raw_z_all is not None and raw_sigma_all is not None:
        arr_idx = np.argwhere((arrival_epochs > np.arange(K)[:, None]) & (arrival_epochs < K))
        for src_k, e_idx in arr_idx:
            ak = int(arrival_epochs[src_k, e_idx])
            if ak - src_k <= 2:
                oosm_by_arr.setdefault(ak, []).append((
                    int(e_idx), int(src_k),
                    float(raw_z_all[src_k, e_idx] / scale),
                    float((raw_sigma_all[src_k, e_idx] / scale) ** 2),
                ))

    for k in range(K):
        if k > 0:
            edge_state = edge_state @ F.T
            edge_cov = F @ edge_cov @ F.T + Q
            node_state = node_state @ F.T
        a = avail_all[k]
        gap = k - prevk
        short_now = a & (gap > 0) & (gap <= 2)
        deg_short = np.bincount(i[short_now], minlength=n) + np.bincount(j[short_now], minlength=n)
        ema_quorum = 0.9 * ema_quorum + 0.1 * float((deg_short >= min_neighbors).mean())
        quorum_trace[k] = ema_quorum

        oosm_act = np.zeros(m, dtype=bool)
        if np.any(a):
            act = np.flatnonzero(a)
            za = z_all[k, act]
            var_a = sigma_all[k, act] ** 2 + geom_all[k, act] ** 2 + hw_all[k, act] ** 2
            up_m, up_P, _, _ = scalar_update(
                edge_state[act], edge_cov[act], za, np.maximum(var_a, 1e-12), 'student_t', nu=nu
            )
            edge_state[act] = up_m
            edge_cov[act] = up_P
            edge_seen[act] = True
            prevk[a] = k

        if use_oosm and k in oosm_by_arr:
            for e_idx, src_k, z_del, var_del in oosm_by_arr[k]:
                if edge_seen[e_idx]:
                    tau = k - src_k
                    z_prop = z_del + tau * edge_state[e_idx, 1]
                    var_prop = max(var_del + (tau ** 2) * edge_cov[e_idx, 1, 1] +
                                   (0.5 * tau * (tau - 1) * 0.05) ** 2, 1e-12)
                    up_m, up_P, _, _ = scalar_update(
                        edge_state[e_idx:e_idx + 1], edge_cov[e_idx:e_idx + 1],
                        np.array([z_prop]), np.array([var_prop]), 'student_t', nu=nu,
                    )
                    edge_state[e_idx] = up_m[0]
                    edge_cov[e_idx] = up_P[0]
                    oosm_act[e_idx] = True

        fuse_mask = a | oosm_act
        if np.any(fuse_mask):
            act_m = np.flatnonzero(fuse_mask)
            deg_m = np.bincount(ij[:, act_m].ravel(), minlength=n)
            w_m = 1.0 / (1.0 + np.maximum(deg_m[i[act_m]], deg_m[j[act_m]]))
            innov = edge_state[act_m] - (node_state[i[act_m]] - node_state[j[act_m]])
            d_node = np.zeros_like(node_state)
            np.add.at(d_node, i[act_m], w_m[:, None] * innov)
            np.add.at(d_node, j[act_m], -w_m[:, None] * innov)
            node_state = node_state + gain * d_node
        mem_traj[k] = node_state
    return mem_traj, quorum_trace


def run(obs, cfg, method='bdsr', *, compute_spectral=False,
        use_oosm=False, arrival_epochs=None, raw_z_all=None, raw_sigma_all=None):
    """Execute locked ``bdsr``, ``bdsr_async``, or ``bdsr_async_plus`` on normalized inputs."""
    if method not in METHODS:
        raise ValueError('Unknown constructive method: ' + str(method))
    if method in ('bdsr', 'bdsr_async'):
        return _run_core(obs, cfg, method=method, compute_spectral=compute_spectral)

    # Quorum-gated hybrid BDSR-Async+ (identical to bdsr_async when quorum >= 0.50;
    # switches smoothly to causal Student-t edge-memory track under quorum starvation).
    spec = LOCKED_CONFIG['bdsr_async_plus']
    res = _run_core(obs, cfg, method='bdsr_async', compute_spectral=compute_spectral)
    mem_traj, quorum_trace = _run_edge_memory_track(
        obs, cfg, q_ns=spec['edge_memory_q_ns'], nu=spec['edge_memory_nu'],
        gain=spec['edge_memory_gain'], use_oosm=use_oosm,
        arrival_epochs=arrival_epochs, raw_z_all=raw_z_all, raw_sigma_all=raw_sigma_all,
    )
    K = len(quorum_trace)
    k_vec = np.arange(K)
    use_mem = (k_vec >= int(spec['quorum_warmup_steps'])) & (quorum_trace < float(spec['quorum_threshold']))
    out_traj = np.where(use_mem[:, None, None], mem_traj, res['estimate'])
    res['estimate'] = out_traj
    res['quorum_trace'] = quorum_trace
    res['mem_active'] = use_mem
    return res
