"""Error-aware observer with local coupling normalization and spatial alarm confirmation.

All quantities entering this module are normalized by the reference clock
uncertainty. The second state is drift per sampling step, not drift per second.
No true clock state, injected fault label, or future observation is used.
"""
import numpy as np
from src.network_model import weights, laplacian
from src.numerics import eigvalsh, connected_components

METHODS = ['consensus', 'fixed', 'robust', 'ea_adts', 'no_error',
           'no_robust', 'no_recovery', 'no_history', 'no_quality_floor',
           'no_admission','no_probation','no_coupling','no_spatial_confirmation']


def _phase_center(values, robust, scale, kappa):
    """Location of contemporaneous peer-based phase candidates."""
    if not robust:
        return float(np.mean(values))
    center = float(np.median(values))
    for _ in range(5):
        t = np.abs(values - center) / max(float(scale), 1e-12)
        ww = np.minimum(1., kappa / np.maximum(t, 1e-12))
        center = float(np.average(values, weights=ww))
    return center


def run(obs, cfg, method, trace=False):
    candidate = method
    maps = {'M1':'robust', 'M2':'no_recovery', 'M3':'no_error', 'M4':'no_error'}
    dual_gate = candidate in ('M1', 'M3')
    adaptive_history = candidate in ('M2', 'M4')
    method = maps.get(candidate, candidate)
    if method not in METHODS:
        raise ValueError('Unknown method: ' + str(method))
    ij = np.asarray(obs['ij'], dtype=int)
    i, j = ij
    n = int(ij.max() + 1)
    K, m = len(obs['time_s']), len(i)
    ac, mc = cfg['algorithm'], cfg['metrics']
    variant='relative' if method=='no_spatial_confirmation' else 'spatial'
    dt = cfg['dt_s']
    robust = method not in ('consensus','fixed','no_robust')
    aware = method not in ('consensus','fixed','robust')
    recovery = method not in ('consensus','fixed','robust','no_recovery')
    use_history = aware and method != 'no_history'
    if candidate == 'M3': use_history = False
    noise_multiplier = float(ac.get('recovery_noise_sigma', 6.0))
    vote_fraction = float(ac.get('recovery_vote_fraction', 0.6))
    min_neighbors = int(ac['min_vote_neighbors'])
    needed = int(ac['quarantine_steps'])
    if needed < 1 or not 0.5 < vote_fraction <= 1:
        raise ValueError('Recovery requires positive hold length and a strict majority.')

    hat = np.zeros((n, 2))
    history = np.ones(m)
    prev = np.zeros(m)
    prev_variance = np.zeros(m)
    prevk = np.full(m, -10000, dtype=int)
    quarantined = np.zeros(n, dtype=bool)
    streak = np.zeros(n, dtype=int)
    probation = np.zeros(n, dtype=int)
    confidence = np.full(n, 400.)
    link_blocked = np.zeros(m, dtype=bool)
    link_bad_streak = np.zeros(m, dtype=int)
    link_good_streak = np.zeros(m, dtype=int)
    link_trace = np.zeros((K, m), dtype=bool) if trace else None
    history_trace = np.zeros((K, m), dtype=np.float32) if trace else None
    details = None
    if trace:
        details = {key: np.zeros((K,m),dtype=np.float64) for key in
                   ('innovation_phase','innovation_drift','huber','history_before',
                    'probation_factor','quality_factor','pre_normalization','final_weight')}
        details.update({key:np.zeros((K,m),dtype=bool) for key in
                        ('valid','admission','link_suspect','link_blocked')})
        details['node_update'] = np.zeros((K,n,2),dtype=np.float64)
        details['node_quarantined'] = np.zeros((K,n),dtype=bool)
        details['node_valid_neighbors'] = np.zeros((K,n),dtype=np.int16)
    trajectory = np.zeros((K, n, 2))
    ws = np.zeros((K, m), np.float32)
    admitted = np.zeros((K, m), bool)
    events = np.zeros((K, n), np.int8)
    states = np.zeros((K, n), np.int8)
    streak_trace = np.zeros((K, n), np.int16)
    phase_resets = np.zeros((K, n), np.float64)
    metrics = []

    for k in range(K):
        # Freeze one prediction for every detector, candidate and normal update.
        predicted = hat.copy()
        predicted[:, 0] += predicted[:, 1]
        a = np.asarray(obs['available'][k], dtype=bool)
        z = np.zeros(m)
        z[a] = obs['z'][k, a]
        budget = np.zeros(m)
        for key in ('sigma', 'geom', 'hw'):
            values = np.asarray(obs[key][k])[a]
            if not np.isfinite(values).all():
                raise ValueError('Non-finite available uncertainty: ' + key)
            budget[a] += values * values
        if not np.isfinite(z[a]).all():
            raise ValueError('Non-finite available observation')
        gap = k - prevk
        valid = a & (gap > 0) & (gap <= ac['history_max_gap_steps'])
        y = np.zeros((m, 2))
        y[:, 0] = z
        y[valid, 1] = (z[valid] - prev[valid]) / gap[valid]
        residual = y - (predicted[i] - predicted[j])

        # Edge evidence is computed from one frozen state. A single inconsistent
        # edge must disagree with the peer median at both endpoints; fewer than
        # four valid edges at either endpoint gives insufficient evidence.
        edge_suspect = np.zeros(m, dtype=bool)
        edge_supported = np.zeros(m, dtype=bool)
        if dual_gate or adaptive_history:
            endpoint_bad = np.zeros((2, m), dtype=bool)
            endpoint_support = np.zeros((2, m), dtype=bool)
            for node in range(n):
                edge = np.flatnonzero(valid & ((i == node) | (j == node)))
                if len(edge) < 4: continue
                sign = np.where(i[edge] == node, 1., -1.)
                offsets = sign * residual[edge, 0]
                center = float(np.median(offsets))
                mad = float(np.median(np.abs(offsets - center)))
                limit = np.maximum(4. * np.sqrt(budget[edge]), 3. * 1.4826 * mad)
                side = np.where(i[edge] == node, 0, 1)
                endpoint_support[side, edge] = True
                endpoint_bad[side, edge] = np.abs(offsets - center) > limit
            edge_supported = endpoint_support[0] & endpoint_support[1]
            edge_suspect = edge_supported & endpoint_bad[0] & endpoint_bad[1]
        if dual_gate:
            link_bad_streak = np.where(edge_suspect, link_bad_streak + 1, 0)
            gate_snapshot = link_blocked | (link_bad_streak >= 2)
            link_good_streak = np.where(gate_snapshot & valid & edge_supported & ~edge_suspect,
                                        link_good_streak + 1, 0)
            link_ready = gate_snapshot & (link_good_streak >= 3)
        else:
            gate_snapshot = np.zeros(m, dtype=bool)
            link_ready = np.zeros(m, dtype=bool)

        if recovery and k >= ac['acquisition_steps']:
            short = valid & (gap <= 2) & ~gate_snapshot
            change = (z - prev) - (predicted[i, 1] - predicted[j, 1]) * gap
            threshold = np.maximum(float(ac['jump_threshold_ns']),
                                   noise_multiplier * np.sqrt(budget + prev_variance))
            positive = short & (change > threshold)
            negative = short & (change < -threshold)
            counts = np.bincount(i[short], minlength=n) + np.bincount(j[short], minlength=n)
            # An edge has opposite orientation at its two endpoints.
            posvotes = (np.bincount(i[positive], minlength=n) +
                        np.bincount(j[negative], minlength=n))
            negvotes = (np.bincount(i[negative], minlength=n) +
                        np.bincount(j[positive], minlength=n))
            votes = np.maximum(posvotes, negvotes)
            detected = ((votes >= min_neighbors) &
                        (votes >= vote_fraction * np.maximum(counts, 1)) &
                        ~quarantined & (probation == 0))
            if variant in ('spatial','spatial_no_floor'):
                # A temporal vote is only a candidate alarm. Independent
                # contemporaneous peers must also support a common offset.
                for node in np.flatnonzero(detected):
                    edge=np.flatnonzero(short & ((i==node)|(j==node)))
                    other=np.where(i[edge]==node,j[edge],i[edge])
                    edge=edge[~quarantined[other]]
                    if len(edge)<min_neighbors:
                        detected[node]=False
                        continue
                    other=np.where(i[edge]==node,j[edge],i[edge])
                    sign=np.where(i[edge]==node,1.,-1.)
                    offset=predicted[other,0]+sign*z[edge]-predicted[node,0]
                    center=float(np.median(offset))
                    uncertainty=np.sqrt(budget[edge])
                    compatible=np.abs(offset-center)<=np.maximum(ac['scale_floor_ns'],3*uncertainty)
                    phase_threshold=max(ac['jump_threshold_ns'],3*float(np.median(uncertainty)))
                    direction=1 if posvotes[node]>=negvotes[node] else -1
                    detected[node]=(direction*center>phase_threshold and compatible.sum()>=min_neighbors and compatible.sum()>=vote_fraction*len(edge))
            quarantined |= detected
            streak[detected] = 0
            events[k, detected] = 1

        # Frozen eligibility includes all nodes quarantined in this round. A node
        # released earlier in iteration order cannot act as a peer this round.
        quarantine_snapshot = quarantined.copy()
        ready = np.zeros(n, dtype=bool)
        centers = np.zeros(n)
        for node in np.flatnonzero(quarantine_snapshot):
            incident = ((i == node) | (j == node)) & valid & ~gate_snapshot
            edge = np.flatnonzero(incident)
            other = np.where(i[edge] == node, j[edge], i[edge])
            edge = edge[~quarantine_snapshot[other]]
            if len(edge) < min_neighbors:
                # A missing supporting round breaks a consecutive sequence.
                streak[node] = 0
                continue
            other = np.where(i[edge] == node, j[edge], i[edge])
            sign = np.where(i[edge] == node, 1., -1.)
            candidates = predicted[other, 0] + sign * z[edge]
            centers[node] = _phase_center(candidates, True,
                                         ac['scale_floor_ns'], ac['huber_kappa'])
            streak[node] += 1
            ready[node] = streak[node] >= needed

        variance = budget * (1 + 2 / np.maximum(gap, 1) ** 2) / 2
        predscale = np.maximum(confidence[i] + confidence[j], ac['scale_floor_ns'] ** 2)
        scale = variance + predscale
        admitted_now = valid.copy() if method=='no_admission' else valid & ~quarantine_snapshot[i] & ~quarantine_snapshot[j]
        admitted_now &= ~gate_snapshot
        reset_edge = ready[i] | ready[j]
        admitted_now &= ~reset_edge
        g = np.ones(m)
        if robust or use_history:
            t = np.linalg.norm(residual[admitted_now], axis=1) / np.sqrt(scale[admitted_now])
            g[admitted_now] = np.minimum(1., ac['huber_kappa'] / np.maximum(t, 1e-12))
        history_score=g.copy()
        if not robust:g[:]=1.
        ramp = np.minimum(1 - probation[i] / (ac['probation_steps'] + 1),
                          1 - probation[j] / (ac['probation_steps'] + 1))
        if method=='no_probation':ramp[:]=1.
        reliability = history if use_history else np.ones(m)
        quality = 1. / (1. + variance)
        if method != 'no_quality_floor' and variant not in ('relative_no_floor','spatial_no_floor'):
            quality = np.maximum(float(ac.get('quality_floor', 0.1)), quality)
        if method=='no_error' or candidate == 'M2':quality[:]=1.
        base = (reliability * quality) if aware else np.ones(m)
        if trace:
            details['innovation_phase'][k] = residual[:,0]
            details['innovation_drift'][k] = residual[:,1]
            details['huber'][k] = g
            details['history_before'][k] = history
            details['probation_factor'][k] = ramp
            details['quality_factor'][k] = quality
            details['pre_normalization'][k] = base
            details['valid'][k] = valid
            details['admission'][k] = admitted_now
            details['link_suspect'][k] = edge_suspect
            details['link_blocked'][k] = gate_snapshot
            details['node_quarantined'][k] = quarantine_snapshot
            details['node_valid_neighbors'][k] = (np.bincount(i[valid],minlength=n)+
                                                  np.bincount(j[valid],minlength=n))
        # Local symmetric normalization removes common attenuation without
        # using unavailable observations, truth, or a global statistic.
        if aware and method!='no_coupling':
            count=np.bincount(i[admitted_now],minlength=n)+np.bincount(j[admitted_now],minlength=n)
            total=np.bincount(i,base*admitted_now,minlength=n)+np.bincount(j,base*admitted_now,minlength=n)
            mu=np.divide(total,count,out=np.zeros(n),where=count>0)
            denominator=mu[i]+mu[j]
            base=np.divide(2*base,denominator,out=np.zeros(m),where=denominator>0)
        base = base * ramp * admitted_now
        if method == 'consensus':
            w = admitted_now.astype(float) / (n - 1)
        else:
            w = weights(base * g, ij, n)
        update = np.zeros((n, 2))
        val = ac['alpha'] * w[:, None] * residual
        np.add.at(update, i, val)
        np.add.at(update, j, -val)
        if trace:
            details['final_weight'][k] = w
            details['node_update'][k] = update
        hat = predicted + update
        # Commit every completed recovery together. Do not turn a phase step
        # into a drift reset or apply an old residual after the replacement.
        phase_resets[k, ready] = centers[ready] - predicted[ready, 0]
        hat[ready, 0] = centers[ready]
        hat[ready, 1] = predicted[ready, 1]
        quarantined[ready] = False
        events[k, ready] = 2
        confidence = np.maximum(ac['scale_floor_ns'] ** 2 / 2,
                                0.9 * confidence + 0.1 * np.sum(update ** 2, axis=1))
        if use_history:
            score = np.maximum(ac['history_floor'], history_score)
            rate = np.full(m, ac['history_rate'])
            if adaptive_history:
                # Faster recovery requires an admitted current sample and
                # supported peer consistency; rejected samples do not update H.
                good = admitted_now & edge_supported & ~edge_suspect & (score >= history) & (score >= 0.8)
                rate[good] = 0.20
            history[admitted_now] = ((1 - rate[admitted_now]) * history[admitted_now] +
                                     rate[admitted_now] * score[admitted_now])
            # Recovery starts a new local edge history rather than penalizing
            # the legitimate jump throughout the subsequent probation period.
            history[reset_edge] = 1.
        prevk[reset_edge] = -10000
        # Current available measurements seed the next finite difference. An
        # unavailable reset edge remains invalid until a fresh sample arrives.
        prev[a] = z[a]
        prev_variance[a] = budget[a]
        prevk[a] = k
        probation = np.maximum(probation - 1, 0)
        probation[ready] = ac['probation_steps']
        if dual_gate:
            link_blocked = gate_snapshot & ~link_ready
            link_bad_streak[link_ready] = 0
            link_good_streak[link_ready] = 0
        if trace:
            link_trace[k] = gate_snapshot
            history_trace[k] = history
        streak_trace[k] = streak
        streak[ready] = 0
        states[k] = np.where(quarantined, 2, np.where(probation > 0, 3,
                                np.where(k < ac['acquisition_steps'], 0, 1)))
        trajectory[k] = hat
        ws[k] = w
        admitted[k] = w > 0
        if k % mc['spectrum_every_steps'] == 0:
            L = laplacian(w, ij, n)
            ev = eigvalsh(L, check_finite=False)
            start = max(0, k - mc['union_window_steps'] + 1)
            union = admitted[start:k + 1].any(axis=0)
            adj = np.zeros((n, n))
            adj[i[union], j[union]] = 1
            adj[j[union], i[union]] = 1
            nc = connected_components(adj, directed=False, return_labels=False)
            metrics.append([k * dt, max(0., ev[1]), ev[-1],
                            ev[-1] / ev[1] if ev[1] > 1e-10 else np.nan,
                            int(nc), float(w[w > 0].min()) if np.any(w > 0) else 0.])
    return dict(estimate=trajectory, weights=ws, admitted=admitted,
                events=events, states=states, spectral=np.asarray(metrics),
                quarantine_streak=streak_trace, phase_resets=phase_resets,
                history_final=history.copy(), link_blocked_trace=link_trace,
                history_trace=history_trace, diagnostic=details)
