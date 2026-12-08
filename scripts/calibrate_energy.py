#!/usr/bin/env python3
"""Fit an electrical-loss model to bench data, with disjoint held-out traces.

CSV columns: split, trace_id, positive_shaft_power_w,
negative_shaft_power_w, torque_squared_sum_nm2,
speed_squared_sum_rad2_s2, measured_battery_power_w.

Rows are synchronized steady or short-window averages over all driven wheels.
Use calibrated motor torque and speed measurements, not commanded torque.
This motoring-only calibration intentionally rejects braking data. Regeneration
needs independent measurements; its default credit is zero.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import math
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import calibration as c
from omr.energy import ElectricalModel

NUMERIC = ('positive_shaft_power_w', 'negative_shaft_power_w',
           'torque_squared_sum_nm2', 'speed_squared_sum_rad2_s2',
           'measured_battery_power_w')


def fit(rows, *, motoring_efficiency, source):
    rows = list(rows)
    if not math.isfinite(motoring_efficiency) or not 0 < motoring_efficiency <= 1:
        raise ValueError('motoring_efficiency must be in (0,1]')
    if not isinstance(source, str) or not source.strip():
        raise ValueError('A measurement source is required')
    groups = {'calibration': [], 'validation': []}
    traces = {key: set() for key in groups}
    for index, row in enumerate(rows):
        split = row.get('split')
        trace = row.get('trace_id')
        if split not in groups or not isinstance(trace, str) or not trace.strip():
            raise ValueError(f'Row {index}: require split calibration/validation and nonempty trace_id')
        try:
            numbers = {key: float(row[key]) for key in NUMERIC}
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f'Row {index}: missing or invalid measured fields') from error
        if not all(math.isfinite(value) and value >= 0 for value in numbers.values()):
            raise ValueError(f'Row {index}: powers and squared sums must be finite and nonnegative')
        if numbers['negative_shaft_power_w'] > 1e-9:
            raise ValueError('Motoring-only calibration rejects braking and mixed motoring/braking windows')
        traces[split].add(trace)
        groups[split].append(numbers)
    if traces['calibration'] & traces['validation']:
        raise ValueError('Trace leakage: split entire bench traces, not adjacent time samples')
    if len(groups['calibration']) < 3 or not groups['validation']:
        raise ValueError('Need at least three calibration windows and a disjoint validation trace')

    def arrays(data):
        features = np.array([[r['torque_squared_sum_nm2']/motoring_efficiency,
                              r['speed_squared_sum_rad2_s2']/motoring_efficiency, 1.] for r in data])
        shaft = np.array([r['positive_shaft_power_w'] for r in data])
        observed = np.array([r['measured_battery_power_w'] for r in data])
        return features, shaft, observed
    design, shaft, observed = arrays(groups['calibration'])
    # Scale before the condition check and optimizer: differently dimensioned
    # physical features otherwise make the fit numerically fragile.
    scales = np.linalg.norm(design, axis=0)
    if (scales == 0).any():
        raise ValueError('Calibration must excite torque and wheel speed independently')
    normalized = design / scales
    if np.linalg.matrix_rank(normalized) < 3 or np.linalg.cond(normalized) > 1e6:
        raise ValueError('Unidentifiable loss coefficients: vary torque, speed and idle conditions independently')
    scaled, residual = nnls(normalized, observed - shaft/motoring_efficiency)
    coefficients = scaled/scales
    calibration_id = c.digest(dict(source=source, rows=rows, motoring_efficiency=motoring_efficiency))
    model = ElectricalModel(float(coefficients[0]), float(coefficients[1]), float(coefficients[2]),
                            motoring_efficiency, 0., 0., source, calibration_id)
    def error(actual, estimate):
        residual = estimate-actual
        return dict(n=len(actual), mae_w=float(np.abs(residual).mean()),
                    rmse_w=float(np.sqrt(np.mean(residual**2))), bias_w=float(residual.mean()),
                    max_absolute_error_w=float(np.abs(residual).max()))
    validation, val_shaft, val_observed = arrays(groups['validation'])
    predicted = val_shaft/motoring_efficiency + validation@coefficients
    from dataclasses import asdict
    return dict(schema=1, energy_model=asdict(model),
                calibration=dict(windows=len(shaft), traces=sorted(traces['calibration']),
                    residual_l2_w=float(residual), normalized_design_condition=float(np.linalg.cond(normalized))),
                validation=dict(traces=sorted(traces['validation']),
                    loss_model=error(val_observed,predicted), shaft_work_proxy=error(val_observed,val_shaft),
                    predictions=[dict(measured_battery_power_w=float(y),estimated_battery_power_w=float(p))
                                 for y,p in zip(val_observed,predicted)]),
                qualification='Fit on synchronized motoring bench windows. Held-out power error is evidence only for this operating domain. Validate mission energy independently; no regeneration credit.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',required=True)
    parser.add_argument('--source',required=True,help='Bench instrument / dataset and calibration provenance')
    parser.add_argument('--motoring-efficiency',type=float,required=True,help='Independently known bus conversion efficiency; not a fitted motor efficiency')
    parser.add_argument('--out',default='results/energy_calibration')
    args=parser.parse_args(argv)
    with Path(args.csv).open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    try:
        report=fit(rows,motoring_efficiency=args.motoring_efficiency,source=args.source)
    except ValueError as error:
        parser.error(str(error))
    report['input_sha256']=hashlib.sha256(Path(args.csv).read_bytes()).hexdigest()
    from omr.runtime import destination
    folder=destination(args.out)
    c.write_json(folder/'calibration.json',report)
    c.write_json(folder/'energy_config.json',dict(energy_model=report['energy_model']))
    print(f"Validation RMSE {report['validation']['loss_model']['rmse_w']:.3f} W; {folder}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
