"""Causal link reservations and timestamped delivery on an observation grid.

Capacities are contacts per observation epoch, not a BDS-3 hardware model.
Scheduling sees geometry, never the current erasure or measurement values.
The unmodified synchronous observer receives only same-epoch packets.
"""
from dataclasses import dataclass
import heapq
import numpy as np
from link_scheduler import LinkScheduler


@dataclass(frozen=True)
class Packet:
    edge: int
    source_s: float
    arrival_s: float
    value: float
    sigma: float


class DeliveryQueue:
    """Deliver once, in arrival order; apply age limit at delivery time."""
    def __init__(self, max_age_s):
        if not np.isfinite(max_age_s) or max_age_s < 0:
            raise ValueError('max_age_s must be finite and nonnegative')
        self.max_age_s = float(max_age_s)
        self.pending = []
        self.last_time = -np.inf
        self.serial = 0
        self.seen = set()

    def step(self, now, emitted=()):
        if not np.isfinite(now) or now <= self.last_time:
            raise ValueError('delivery epochs must increase strictly')
        emitted = tuple(emitted)
        keys = [(p.edge, p.source_s) for p in emitted]
        if len(set(keys)) != len(keys) or any(key in self.seen for key in keys):
            raise ValueError('duplicate source packet')
        for p in emitted:
            if p.source_s != now or not np.isfinite(p.arrival_s) or p.arrival_s < p.source_s:
                raise ValueError('emission must be current, arrival cannot precede source')
            if p.edge < 0 or not np.isfinite(p.value) or not np.isfinite(p.sigma) or p.sigma < 0:
                raise ValueError('invalid packet')
        for key, p in zip(keys, emitted):
            self.seen.add(key)
            heapq.heappush(self.pending, (p.arrival_s, self.serial, p))
            self.serial += 1
        delivered, expired = [], []
        while self.pending and self.pending[0][0] <= now:
            p = heapq.heappop(self.pending)[2]
            (delivered if now-p.source_s <= self.max_age_s else expired).append(p)
        self.last_time = now
        # Duplicate protection need only span the current source epoch because
        # future calls require a strictly newer emission time.
        self.seen = {key for key in self.seen if key[1] == now}
        return delivered, expired


def simulate_delivery(pairs, n_nodes, times, visible, distance, available, z, sigma,
                      mode, delay_uniform):
    """Return common packet records and strict synchronous-observer inputs.

    Source-indexed arrays retain capture/arrival data, including packets that
    arrive after the finite record. No repeated use of a stored observation.
    A lost geometric reservation cannot reappear before the next block.
    Acquisition counts consecutive reserved epochs and occupies capacity.
    """
    times = np.asarray(times, float)
    visible = np.asarray(visible, bool)
    available = np.asarray(available, bool)
    z, sigma, distance = map(lambda a: np.asarray(a, float), (z, sigma, distance))
    delay_uniform = np.asarray(delay_uniform, float)
    K, m = visible.shape
    if K < 2 or times.shape != (K,) or np.any(np.diff(times) <= 0):
        raise ValueError('regular increasing observation times required')
    dt = float(times[1]-times[0])
    if not np.allclose(np.diff(times), dt, rtol=0, atol=1e-10):
        raise ValueError('nonuniform grid is not supported by the original observer')
    if any(a.shape != (K, m) for a in (available, z, sigma, distance, delay_uniform)):
        raise ValueError('edge array shape mismatch')
    if np.any(available & ~visible):
        raise ValueError('availability outside the opportunity graph')
    if not np.isfinite(delay_uniform).all() or np.any((delay_uniform < 0) | (delay_uniform >= 1)):
        raise ValueError('delay uniforms must be in [0,1)')
    hold, acquisition = mode['hold_epochs'], mode['acquisition_epochs']
    if not isinstance(hold, int) or hold < 1 or not isinstance(acquisition, int) or acquisition < 0:
        raise ValueError('invalid reservation/acquisition length')
    delays = np.asarray(mode['delay_epochs'])
    prob = np.asarray(mode['delay_probabilities'], float)
    if not np.issubdtype(delays.dtype, np.integer) or np.any(delays < 0):
        raise ValueError('delay epochs must be nonnegative integers')
    if delays.shape != prob.shape or np.any(prob < 0) or not np.isclose(prob.sum(), 1):
        raise ValueError('invalid delay distribution')
    cap = mode['capacity']
    scheduler = LinkScheduler(pairs, n_nodes, cap) if cap is not None else None
    if cap is None and (hold != 1 or acquisition != 0):
        raise ValueError('unlimited mode must use instantaneous opportunity graph')
    queue = DeliveryQueue(mode['max_age_epochs']*dt)
    selected = np.zeros((K, m), bool)
    capture = np.zeros_like(selected)
    fresh = np.zeros_like(selected)
    acquisition_blocked = np.zeros_like(selected)
    arrival_epoch = np.full((K, m), -1, np.int32)
    packet_status = np.zeros((K, m), np.int8)
    # 0 not captured; 1 fresh; 2 delayed within age limit; 3 expired;
    # 4 remains in transit beyond the observation horizon.
    delivered_counts = np.zeros(K, np.int32)
    expired_counts = np.zeros(K, np.int32)
    active = np.zeros(m, bool)
    tenure = np.zeros(m, np.int32)
    previous = np.zeros(m, bool)
    cdf = np.cumsum(prob)
    cdf[-1] = 1.
    for k, now in enumerate(times):
        if scheduler is None:
            active = visible[k].copy()
        elif k % hold == 0:
            active = scheduler.step(visible[k], distance[k])
        else:
            active &= visible[k]
        tenure = np.where(active, np.where(previous, tenure+1, 1), 0)
        selected[k] = active
        ready = active & (tenure > acquisition)
        acquisition_blocked[k] = active & ~ready
        capture[k] = ready & available[k]
        edges = np.flatnonzero(capture[k])
        lag = delays[np.searchsorted(cdf, delay_uniform[k, edges], side='right')]
        arrival_epoch[k, edges] = k+lag
        packet_status[k, edges] = 4
        packets = [Packet(int(e), float(now), float(now+d*dt), float(z[k, e]),
                          float(sigma[k, e])) for e, d in zip(edges, lag)]
        arrived, expired = queue.step(float(now), packets)
        delivered_counts[k], expired_counts[k] = len(arrived), len(expired)
        for p in arrived:
            source = int(round((p.source_s-times[0])/dt))
            packet_status[source, p.edge] = 1 if source == k else 2
            if source == k:
                fresh[k, p.edge] = True
        for p in expired:
            source = int(round((p.source_s-times[0])/dt))
            packet_status[source, p.edge] = 3
        previous = active.copy()
    # Mask all unconsumed samples explicitly. NaNs expose accidental use.
    obs_z = np.where(fresh, z, np.nan)
    obs_sigma = np.where(fresh, sigma, np.nan)
    return dict(selected=selected, capture=capture, available=fresh, z=obs_z,
                sigma=obs_sigma, acquisition_blocked=acquisition_blocked,
                arrival_epoch=arrival_epoch, packet_status=packet_status,
                delivered_counts=delivered_counts, expired_counts=expired_counts)
