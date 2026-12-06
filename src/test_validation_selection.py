"""Check physical units, nonattainment censoring and global selection rules."""
import numpy as np
import pandas as pd
from run_validation_selection import evaluate
from summarize_validation_selection import rank_grid


def main():
    cfg = dict(dt_s=30, public_protocol=dict(reference_ns=.1), fault=dict(epoch_s=30),
               metrics=dict(threshold_ns=2., hold_steps=3, tail_steps=2))
    times = np.arange(6)*30.
    truth = np.zeros((6, 2, 2)); estimate = truth.copy()
    estimate[:, :, 0] = np.array([1., 1., .1, .1, .1, .1])[:, None]*np.array([1., -1.])
    curve, values = evaluate(estimate, truth, times, cfg)
    np.testing.assert_allclose(curve, [1., 1., .1, .1, .1, .1])
    assert values['threshold_ns'] == .2 and values['offline_onset_s'] == 30.
    assert values['offline_confirmation_s'] == 90. and values['restricted_confirmation_s'] == 90.
    assert values['confirmation_horizon_s'] == 120.
    np.testing.assert_allclose(values['post_fault_mean_rmse_ns'], .28)
    estimate[:, :, 0] = np.array([1., -1.])
    _, failed = evaluate(estimate, truth, times, cfg)
    assert failed['offline_attained'] == 0 and failed['offline_confirmation_s'] is None
    assert failed['restricted_confirmation_s'] == 120.
    # Two scenarios favor different settings; choose a single global setting,
    # not the unachievable mean of the per-scenario minima.
    rows = []
    for family in ('kalman', 'student_t'):
        for method, q, alpha, errors in [('a', .01, .5, [1., 9.]), ('b', .1, .2, [4., 4.])]:
            for error in errors:
                rows.append(dict(family=family, method=family+method, q=q, alpha=alpha,
                    post_fault_mean_rmse_ns=error, tail_mean_rmse_ns=error,
                    post_fault_rmse_p99_ns=error, restricted_confirmation_s=120., offline_attained=0))
    p = dict(families=['kalman', 'student_t'], selection=dict(sort_columns=[
        'selection_score_ns', 'tail_mean_ns', 'post_p99_mean_ns',
        'restricted_confirmation_mean_s', 'q', 'alpha']))
    scores = rank_grid(pd.DataFrame(rows), p)
    assert set(scores[scores.selected].method) == {'kalmanb', 'student_tb'}
    assert all(scores[scores.selected].selection_score_ns == 4.)
    print('VALIDATION_SELECTION_TESTS_PASS: physical threshold, confirmation window, failed-run cap, global paired selection')


if __name__ == '__main__':
    main()
