"""Read-only evidence for failed native plans; never an acceptance decision."""
import json
from pathlib import Path
import time

import numpy as np


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def constraint_summary(metrics):
    """Keep native constraint names, seeds and the first violating horizon.

    None means metrics are unavailable, NOT that constraints were absent or
    satisfied. The pinned native get_topk_seeds strips metrics and interpolated
    metrics from its returned result; the standalone GPU diagnostic observes
    them before that selection without changing native acceptance.
    """
    if metrics is None:
        return None
    collection = metrics.costs_and_constraints.constraints
    report = []
    for name, value in zip(collection.names, collection.values):
        array = _array(value)
        if array.ndim < 2:
            array = array.reshape(-1, 1)
        per_step = array.reshape(array.shape[0], array.shape[1], -1)
        finite = np.isfinite(per_step)
        positive = (per_step > 0.) | ~finite
        seeds = []
        for values, violations in zip(per_step, positive):
            indices = np.argwhere(violations)
            seeds.append(dict(maximum=float(np.max(values)) if np.isfinite(values).all() else None,
                initial_maximum=float(np.max(values[0])) if np.isfinite(values[0]).all() else None,
                violating_values=int(np.count_nonzero(violations)),
                first_violation=None if not len(indices) else dict(
                    horizon=int(indices[0, 0]), component=int(indices[0, 1]))))
        report.append(dict(name=name, shape=list(_array(value).shape), seeds=seeds))
    return report


def state_limit_summary(state, limits, names):
    """Compare recorded q/v/a/j to the same native, named joint limits."""
    if state is None:
        return None
    state_names = getattr(state, 'joint_names', None) or names
    indices = [state_names.index(name) for name in names]
    report = {}
    for key in ('position', 'velocity', 'acceleration', 'jerk'):
        value = getattr(state, key, None)
        bound = getattr(limits, key, None)
        if value is None or bound is None:
            continue
        values = _array(value)[..., indices].reshape(-1, len(names))
        bounds = _array(bound)
        if bounds.shape != (2, len(names)):
            raise ValueError('Native limit dimensions do not match active joint names')
        low, high = bounds
        # Position is normalized about the middle of its interval. Derivative
        # limits use their signed endpoints, including asymmetric bounds.
        if key == 'position':
            ratio = np.abs((values - (high + low) / 2.) / ((high - low) / 2.))
        else:
            ratio = np.where(values >= 0., values / high, values / low)
        finite = np.isfinite(values) & np.isfinite(ratio)
        peak = np.max(np.where(finite, ratio, np.inf), axis=0)
        worst = int(np.argmax(peak))
        clearance = np.minimum(values - low, high - values)
        report[key] = dict(lower=low.tolist(), upper=high.tolist(),
            initial=[float(x) if np.isfinite(x) else None for x in values[0]],
            per_joint_peak_ratio=[float(x) if np.isfinite(x) else None for x in peak],
            maximum_ratio=float(peak[worst]) if np.isfinite(peak[worst]) else None,
            worst_joint=names[worst], nonfinite_values=int(np.count_nonzero(~finite)),
            minimum_clearance=float(np.min(clearance)) if np.isfinite(clearance).all() else None)
    return report


def native_failure_diagnostics(engine, planner, current, result, request):
    """Best-effort telemetry after failure, with no solver writes or retries.

    The actual measured start is checked for evidence only. A blocked check
    does not replace the original native result. Diagnostic errors must never
    turn a planning failure into an exception or a different accepted result.
    """
    report = dict(acceptance_unchanged=True, joint_names=list(planner.joint_names),
        request=request, stages={}, errors={})
    try:
        scope=({'collision_arm':request['arm']} if request.get('whole_body') is False else {})
        report['initial_configuration_check'] = engine.check(
            np.asarray(request['proprio'], float), [request['pose']], native_only=True,**scope)
    except Exception as error:
        report['errors']['initial_configuration_check'] = repr(error)
    try:
        world = getattr(engine, 'world', None)
        if world is not None:
            report['observed_world'] = dict(occupied_keys=_array(world.keys).tolist(),
                revision=world.revision, report=world.report)
        contact = getattr(engine, 'contact', None)
        if contact is not None:
            report['observed_contact'] = dict(intent=contact.intent,
                frozen_keys=_array(contact.keys).tolist(), report=contact.report)
    except Exception as error:
        report['errors']['observed_world'] = repr(error)
    try:
        limits = planner.trajopt_solver.transition_model.get_state_bounds()
        report['measured_start'] = state_limit_summary(current, limits, planner.joint_names)
        validation = (getattr(result, 'debug_info', None) or {}).get('validation')
        if validation is not None:
            report['native_validation'] = {name: _array(value).tolist()
                for name, value in validation.items()}
        for name, metrics, state in (
                ('optimized', getattr(result, 'metrics', None), getattr(result, 'js_solution', None)),
                ('interpolated', getattr(result, 'interpolated_metrics', None),
                 getattr(result, 'interpolated_trajectory', None))):
            report['stages'][name] = dict(constraints=constraint_summary(metrics),
                state_limits=state_limit_summary(state, limits, planner.joint_names))
    except Exception as error:
        report['errors']['native_metrics'] = repr(error)
    try:
        directory = Path(engine.directory) / 'manipulation_diagnostics'
        directory.mkdir(exist_ok=True)
        path = directory / (str(time.time_ns()) + '.json')
        path.write_text(json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False,
            default=lambda value: _array(value).tolist()) + '\n')
        report['artifact_path'] = str(path)
    except Exception as error:
        report['errors']['artifact'] = repr(error)
    # Full public replay inputs belong in the artifact, not in every repeated
    # exception/IPC message. Keep constraint evidence in the returned result.
    report.pop('request', None)
    for field, key in (('observed_world', 'occupied_keys'), ('observed_contact', 'frozen_keys')):
        if field in report:
            report[field]['recorded_voxels'] = len(report[field].pop(key))
    return report
