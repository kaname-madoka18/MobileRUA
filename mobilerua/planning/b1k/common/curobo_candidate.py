"""Export native candidates for review without changing solver acceptance."""
import numpy as np


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def review_candidate(result, planner, export_names, locked_values):
    """Keep an actual timed lane, including rejected lanes, separate from plans.

    Only pose/path acceptance may be waived by an explicit agent verdict.
    Native joint/dynamic and collision-policy masks remain authoritative.
    Missing native evidence cannot authorize execution.
    """
    if result is None:
        return None
    native = getattr(result, 'interpolated_trajectory', None)
    if native is None:
        return None
    position = _array(native.position)
    if position.ndim != 4 or position.shape[0] != 1:
        return None
    lanes = position.shape[1]
    validation = (getattr(result, 'debug_info', None) or {}).get('validation', {})
    masks = {name: _array(value).astype(bool).reshape(-1)
             for name, value in validation.items()}
    success = _array(result.success).astype(bool).reshape(-1)
    constraints = np.zeros(lanes, bool)
    if all(name in masks and len(masks[name]) == lanes for name in
           ('limits_and_dynamics_valid', 'collision_valid')):
        constraints = masks['limits_and_dynamics_valid'] & masks['collision_valid']
    # Preserve native rank within each acceptance class; never optimize a
    # different path or clip joints while exporting a rejected candidate.
    choices = np.flatnonzero(success)
    if not len(choices):
        choices = np.flatnonzero(constraints)
    seed = int(choices[0]) if len(choices) else 0
    count = position.shape[-2]
    counts = getattr(result, 'interpolated_last_tstep', None)
    if counts is not None:
        count = int(_array(counts).reshape(-1)[seed])
    names = list(native.joint_names or planner.joint_names)
    if not 0 < count <= position.shape[-2] or len(names) != position.shape[-1]:
        return None
    arrays = {}
    for key in ('position', 'velocity', 'acceleration'):
        value = getattr(native, key, None)
        if value is None:
            return None
        value = _array(value)[0, seed, :count]
        columns = []
        for name in export_names:
            if name in names:
                columns.append(value[:, names.index(name)])
            elif name in locked_values:
                columns.append(np.full(count, locked_values[name] if key == 'position' else 0.))
            else:
                return None
        arrays[key] = np.column_stack(columns)
        if not np.isfinite(arrays[key]).all():
            return None
    dt = getattr(native, 'dt', None)
    if dt is None:
        return None
    dt = float(_array(dt).reshape(-1)[seed])
    if not np.isfinite(dt) or dt <= 0.:
        return None
    selected = {name: bool(value[seed]) for name, value in masks.items() if len(value) == lanes}
    errors={}
    for name in ('position_error','rotation_error','path_position_error','path_rotation_error'):
        value=getattr(result,name,None)
        if value is not None:
            value=_array(value)
            if value.shape[:2]==(1,lanes)and np.isfinite(value[0,seed]).all():
                errors[name]=float(np.max(value[0,seed]))
    constraint_peaks={}
    solver=getattr(planner,'trajopt_solver',None)
    if solver is not None:
        from types import SimpleNamespace
        from mobilerua.manipulation.b1k.common.manipulation_diagnostics import state_limit_summary
        values={key:None if getattr(native,key,None)is None else _array(getattr(native,key))[0,seed,:count]
            for key in ('position','velocity','acceleration','jerk')}
        state=SimpleNamespace(joint_names=names,**values)
        summary=state_limit_summary(state,solver.transition_model.joint_limits,planner.joint_names)
        constraint_peaks={key:{name:row[name]for name in ('maximum_ratio','worst_joint')}
            for key,row in summary.items()}
    return dict(source='native_interpolated_trajectory', joint_names=list(export_names),
        active_joint_names=list(planner.joint_names),
        trajectory=arrays['position'].tolist(), velocity=arrays['velocity'].tolist(),
        acceleration=arrays['acceleration'].tolist(), dt=dt, selected_seed=seed,
        native_success=bool(success[seed]), native_validation=selected,
        execution_eligible=bool(success[seed] or constraints[seed]),
        acceptance_override='pose_and_path_only', samples=count,
        error_max=errors,constraint_peaks=constraint_peaks)


def retain_candidate(reply, candidate):
    """A failed fallback with no curve must not erase an earlier native curve."""
    if reply.get('status') == 'planned':
        return reply
    current = reply.get('review_candidate')
    if candidate is not None and (current is None or
            candidate['execution_eligible'] and not current['execution_eligible']):
        reply['review_candidate'] = candidate
    return reply
