"""Deterministic causality, timestamp and scheduling contract checks."""
from copy import deepcopy
import numpy as np
from dynamic_link_transport import Packet, DeliveryQueue, simulate_delivery


def check():
    q = DeliveryQueue(30)
    p = Packet(0, 0., 30., 5., 1.)
    assert q.step(0., [p]) == ([], [])
    fresh = Packet(0, 30., 30., 7., 1.)
    got, expired = q.step(30., [fresh])
    assert got == [p, fresh] and not expired
    assert q.step(60.) == ([], [])
    q = DeliveryQueue(30)
    assert q.step(0., [Packet(0, 0., 60., 1., 1.)]) == ([], [])
    assert not q.step(30.)[0]
    assert len(q.step(60.)[1]) == 1
    q = DeliveryQueue(90)
    old = Packet(0, 0., 60., 1., 1.)
    new = Packet(0, 30., 30., 2., 1.)
    q.step(0., [old])
    assert q.step(30., [new])[0] == [new]
    assert q.step(60.)[0] == [old]
    for invalid in ([Packet(0, 30., 60., 1., 1.)], [p, p],
                    [Packet(0, 0., -1., 1., 1.)]):
        try:
            DeliveryQueue(30).step(0., invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid emission accepted')
    pairs = np.array(np.triu_indices(6, 1))
    K, m = 15, pairs.shape[1]
    time = np.arange(K)*30.
    visible = np.ones((K, m), bool)
    distance = np.broadcast_to(np.arange(1., m+1), (K, m)).copy()
    z = np.arange(K*m, dtype=float).reshape(K, m)
    sigma = np.ones_like(z)
    u = np.random.default_rng(261111).random((K, m))
    mode = dict(capacity=None, hold_epochs=1, acquisition_epochs=0,
                delay_epochs=[0], delay_probabilities=[1.], max_age_epochs=1)
    def simulate(mode, avail=visible, zz=z, uu=u, vv=visible, dd=distance):
        return simulate_delivery(pairs, 6, time, vv, dd, avail, zz, sigma, mode, uu)
    original = simulate(mode)
    np.testing.assert_array_equal(original['available'], visible)
    np.testing.assert_array_equal(original['z'], z)
    assert np.all(original['packet_status'] == 1)
    mode.update(capacity=1, hold_epochs=3, acquisition_epochs=1,
                delay_epochs=[0,1,2], delay_probabilities=[.8,.15,.05])
    actual = simulate(mode)
    assert not actual['capture'][0].any()
    assert actual['capture'][1].any()
    for mask in actual['selected']:
        assert np.bincount(pairs[:, mask].ravel(), minlength=6).max() <= 1
    blackout = visible.copy(); blackout[2:8] = False
    a = simulate(mode, avail=blackout)
    np.testing.assert_array_equal(a['selected'], actual['selected'])
    assert not a['capture'][2:8].any()
    altered = z.copy(); altered[~blackout] = np.nan
    b = simulate(mode, avail=blackout, zz=altered)
    np.testing.assert_array_equal(a['z'], b['z'])
    stop = 7
    avail = visible.copy(); avail[stop:] = False
    zz = z.copy(); zz[stop:] += 1e10
    uu = u.copy(); uu[stop:] = .9999
    vv = visible.copy(); vv[stop:] = False
    dd = distance.copy(); dd[stop:] = np.nan
    b = simulate(mode, avail, zz, uu, vv, dd)
    for key in ('selected','capture','available','z','sigma','acquisition_blocked',
                'arrival_epoch','delivered_counts','expired_counts'):
        np.testing.assert_array_equal(actual[key][:stop], b[key][:stop], err_msg=key)
    # Eventual packet disposition is an offline outcome, not an online input.
    s = simulate_delivery(pairs, 6, time[:stop], visible[:stop], distance[:stop],
                          visible[:stop], z[:stop], sigma[:stop], mode, u[:stop])
    np.testing.assert_array_equal(actual['available'][:stop], s['available'])
    vv = visible.copy(); selected_edge = np.flatnonzero(actual['selected'][0])[0]
    vv[1, selected_edge] = False
    b = simulate(mode, avail=vv, vv=vv)
    assert not b['selected'][2, selected_edge]
    late = deepcopy(mode); late.update(capacity=None, hold_epochs=1,
                                      acquisition_epochs=0, delay_epochs=[1],
                                      delay_probabilities=[1.])
    b = simulate(late)
    assert not b['available'].any() and np.all(b['packet_status'][:-1] == 2)
    assert np.all(b['packet_status'][-1] == 4)
    print('DYNAMIC_TRANSPORT_CONTRACT_PASS timestamps, expiry, overtaking, no reuse, '
          'capacity, acquisition, outage-blind scheduling, future and prefix checks')


if __name__ == '__main__':
    check()
