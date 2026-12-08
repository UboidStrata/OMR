"""Additive experimental route objective, in seconds and metres.

Failure exposure is an empirical spatial hazard surrogate, not a certified
probability. Its correlation distance must be calibrated. Summed uncertainty
is the fully correlated standard-deviation upper bound, keeping graph search
and response scoring on the same additive objective.
"""
import numpy as np


def vertex_weights(path, res):
    """Trapezoidal weights matching MCP_Geometric edge integration."""
    weights = np.zeros(len(path))
    if len(path)>1:
        steps = np.linalg.norm(np.diff(path,axis=0),axis=1)/res
        weights[:-1] += steps/2
        weights[1:] += steps/2
    return weights


def exposure_per_cell(probability, res, cfg):
    p = np.clip(probability,0.,1.-1e-9)
    return -np.log1p(-p)*res/cfg.get("risk_correlation_m",3.)


def components(mean, std, probability, weights, res, cfg):
    exposure = float(np.dot(exposure_per_cell(probability,res,cfg),weights))
    traversal = float(np.dot(mean,weights))
    uncertainty = float(np.dot(std,weights))
    charge = cfg.get("failure_cost_s",90.)*exposure
    return dict(mean=traversal+charge,std=uncertainty,risk=float(-np.expm1(-exposure)),
                traversal_time_s=traversal,failure_charge_s=charge,exposure=exposure)
