"""Offline, gauge-centered decomposition of a frozen phase update.

Truth is used here only for diagnostics after observer execution. No term in
this module is passed to the online observer or used to select a recovery.
"""
import numpy as np


def center(x):
    return x-np.mean(x,axis=-1,keepdims=True)


def edge_divergence(ij,flow,n):
    out=np.zeros(n,dtype=float)
    np.add.at(out,ij[0],flow)
    np.add.at(out,ij[1],-flow)
    return out


def decompose(ij,weights,predicted_phase,reference_phase,measurement,
              admitted,bias,alpha,ordinary_update,phase_reset,release):
    """All phase quantities in ns; weights are the actual frozen double values.

    Unavailable measurements may be NaN and are never read. A release replaces
    the ordinary update, so the supervisor term subtracts that update before
    adding the saved replacement relative to the frozen prediction.
    """
    n=len(predicted_phase);i,j=ij
    if np.any(weights<0) or np.any(weights[~admitted]!=0):
        raise ValueError('Nonnegative, admitted-only frozen weights required')
    ep=center(predicted_phase-reference_phase)
    noise=np.zeros(len(i));known_bias=np.zeros(len(i))
    noise[admitted]=measurement[admitted]-(reference_phase[i[admitted]]-reference_phase[j[admitted]])
    known_bias[admitted]=bias[admitted]
    feedback=-alpha*edge_divergence(ij,weights*(ep[i]-ep[j]),n)
    forcing=alpha*edge_divergence(ij,weights*noise,n)
    bias_forcing=alpha*edge_divergence(ij,weights*known_bias,n)
    np.testing.assert_allclose(feedback+forcing,ordinary_update,rtol=2e-10,atol=2e-10)
    supervisor=np.where(release,phase_reset-ordinary_update,0.)
    total=center(feedback+forcing+supervisor)
    post=ep+total
    energy=float(ep@ep)
    rayleigh=float(np.sum(weights*(ep[i]-ep[j])**2)/energy) if energy>0 else np.nan
    delta=float(post@post-energy)
    energy_budget=float(2*ep@total+total@total)
    np.testing.assert_allclose(delta,energy_budget,rtol=2e-10,atol=2e-9)
    return dict(prediction_error_ns=ep,feedback_ns=feedback,forcing_ns=forcing,
                bias_forcing_ns=bias_forcing,supervisor_ns=center(supervisor),
                posterior_error_ns=post,error_rayleigh=rayleigh,
                energy_change_ns2=delta,feedback_energy_cross_ns2=float(2*ep@feedback),
                forcing_energy_cross_ns2=float(2*ep@forcing),
                reset_energy_cross_ns2=float(2*ep@center(supervisor)),
                update_squared_norm_ns2=float(total@total))
