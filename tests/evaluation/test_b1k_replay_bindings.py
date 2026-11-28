"""Replay substitutions preserve recorded intent and expose state divergence."""
import ast
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mobilerua.evaluation.b1k.replay_bindings import (
    BoundPrimitiveReplay, ReplayDivergence, audited_codes, bind_plan, matrix, translate,
)
from mobilerua.runtime.b1k import replay_sync


def command(code, **context):
    return dict(code=code, sha256=hashlib.sha256(code.encode()).hexdigest(), context=dict(
        session_id='reference', head_image_id='img_0046', step=100, base_link_pose=[0., 0., 0.],
        command_odometry=[1., 2., 0.], tracking_status='ok', **context))


def current():
    return dict(session_id='candidate', head_image_id='img_0043', step=105,
        base_link_pose=[-2., 3., .5], command_odometry=[1., 2., 0.])


def test_only_current_image_handle_changes_and_click_is_exact():
    source = command("robo.plan_grasp_point_filter_rgbd_lite('img_0046', 832, 443, plan_arm='left')")
    code, evidence = translate(source, current(), {})
    call = ast.parse(code).body[0].value
    assert [ast.literal_eval(p) for p in call.args] == ['img_0043', 832, 443]
    assert ast.literal_eval(call.keywords[0].value) == 'left'
    assert evidence['handles'] == {'img_0046': 'img_0043'}
    assert source['code'].endswith("plan_arm='left')")
    with pytest.raises(ReplayDivergence, match='Historical image'):
        translate(command("robo.plan_press_point('img_0010', 400, 500)"), current(), {})


def test_missing_plan_is_never_replaced_by_last_successful_plan():
    source = command("robo.exec_plan_pose('plan_0003')")
    with pytest.raises(ReplayDivergence, match='not produced'):
        translate(source, current(), {'plan_0001': 'plan_0007'})
    assert translate(source, current(), {'plan_0003': 'plan_0007'})[0] == "robo.exec_plan_pose('plan_0007')"


def test_navigation_rebases_the_same_odometry_point_and_yaw():
    source = command('robo.navigate_to([4., 5.], yaw=.3, max_steps=400)')
    target = current()
    code, _ = translate(source, target, {})
    call = ast.parse(code).body[0].value
    xy = ast.literal_eval(call.args[0])
    src_odom_point = matrix(source['context']['command_odometry']) @ np.linalg.inv(
        matrix(source['context']['base_link_pose'])) @ [4., 5., 1.]
    dst_odom_point = matrix(target['command_odometry']) @ np.linalg.inv(
        matrix(target['base_link_pose'])) @ [*xy, 1.]
    np.testing.assert_allclose(dst_odom_point, src_odom_point, atol=1e-12)
    keywords = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    assert keywords['yaw'] == pytest.approx(.8)
    assert keywords['max_steps'] == 400


@pytest.mark.parametrize('code', [
    "robo.retreat(.3, direction=[1.,0.])", "robo.close_gripper('left')",
    'robo.adjust_right_eef_pose_in_head_frame(delta_forward=.1)',
])
def test_body_relative_physical_arguments_do_not_change(code):
    actual, _ = translate(command(code), current(), {})
    assert ast.dump(ast.parse(actual)) == ast.dump(ast.parse(code))


def test_reference_successful_plan_requires_real_matching_output():
    source = command("robo.plan_press_point('img_0046', 400, 500)")
    source['tool_result'] = dict(tool='plan_press_point', ok=True, plan_id='plan_0001')
    plans = {}
    with pytest.raises(ReplayDivergence, match='planning diverged'):
        bind_plan(source, {}, plans)
    receipt = {'result': {'state': {'roboharness': {'last_tool_result': {
        'tool': 'plan_press_point', 'ok': True, 'plan_id': 'plan_0008'}}}}}
    bind_plan(source, receipt, plans)
    assert plans == {'plan_0001': 'plan_0008'}


def test_probe_sync_is_opt_in_and_rejects_main_evaluation():
    runtime = SimpleNamespace(policy=SimpleNamespace(config={}))
    replay_sync.poll(runtime, lambda _: pytest.fail('Disabled sync read a request'))
    runtime.policy.config = {'primitive_replay_sync': True, 'purpose': 'main_evaluation'}
    with pytest.raises(ValueError, match='infrastructure probes'):
        replay_sync.poll(runtime, lambda _: {})


def test_sync_waits_for_fusion_without_capture_or_physics(tmp_path, monkeypatch):
    from mobilerua.envs.b1k.primitives import backend
    from mobilerua.commands.b1k.protocol import observation_token
    clock = [10.]
    monkeypatch.setattr(replay_sync.time, 'monotonic', lambda: clock[0])
    fusion = SimpleNamespace(stats=dict(busy=True, applied=0, submitted=1), _pending=None)
    nav = SimpleNamespace(_orb_tracking_stream=SimpleNamespace(
        latest=dict(step=10, finished=9.), tracking_period_steps=5),
        _dense_fusion=fusion, map_epoch=1, tracking_status='ok', localization={})
    controller = SimpleNamespace(image_id='img_0001', policy_local_base_pose=lambda: np.zeros(3))
    policy = SimpleNamespace(config=dict(primitive_replay_sync=True, purpose='infrastructure_probe'),
        nav=nav, t=10, roboharness=controller)
    refresh = []
    runtime = SimpleNamespace(policy=policy, root=tmp_path, session='s', previous=None, obs={},
        refresh_completed_localization=lambda: refresh.append(1))
    monkeypatch.setattr(backend, 'public_state', lambda p, o: dict(base_link_pose=[0.,0.,0.]))
    request = dict(observation_id=observation_token('s',10), session_id='s', require_localization=True)
    replay_sync.poll(runtime, lambda _: request)
    clock[0] += 1
    replay_sync.poll(runtime, lambda _: request)
    assert not (tmp_path/'replay_boundary_response.json').exists()
    fusion.stats.update(busy=False, applied=1)
    replay_sync.poll(runtime, lambda _: request)
    clock[0] += .4
    replay_sync.poll(runtime, lambda _: request)
    result = json.loads((tmp_path/'replay_boundary_response.json').read_text())
    assert result['quiescent'] and result['physics_steps_added'] == 0
    assert policy.t == 10 and len(refresh) == 4
    replay_sync.poll(runtime, lambda _: request)
    assert len(refresh) == 4
    request['observation_id'] = 'stale'
    with pytest.raises(ValueError, match='another session'):
        replay_sync.poll(runtime, lambda _: request)


def test_binding_audit_recomputes_translation_instead_of_trusting_code(tmp_path):
    job = tmp_path/'job';job.mkdir();episode=tmp_path/'episode';episode.mkdir()
    (job/'state.json').write_text(json.dumps(dict(episode=str(episode))))
    (job/'replay_boundaries').mkdir()
    source = command("robo.plan_press_point('img_0046', 400, 500)")
    code, binding = translate(source, current(), {})
    boundary = json.dumps(dict(observation_id='o1', context=current()))
    (job/'replay_boundaries/o1.json').write_text(boundary)
    entry = dict(index=0, code=code, binding=binding, reference_sha256=source['sha256'],
        boundary_sha256=hashlib.sha256(boundary.encode()).hexdigest())
    (job/'replay_bindings.jsonl').write_text(json.dumps(entry)+'\n')
    rows = [dict(observation_id='o1', code=code, request_id='r1')]
    assert audited_codes(job, dict(primitives=[source]), rows) == ([source['code']], [])
    rows[0]['code'] = code.replace('400', '401')
    assert audited_codes(job, dict(primitives=[source]), rows)[1]


def test_recorded_navigation_binds_frozen_rgbd_without_waiting_for_slam(tmp_path,monkeypatch):
    from mobilerua.evaluation.b1k import replay_bindings
    job=tmp_path/'jobs/job_0000';(job/'agent').mkdir(parents=True)
    (job/'inputs/o1').mkdir(parents=True)
    (job/'state.json').write_text(json.dumps(dict(episode=str(tmp_path/'episode'))))
    (job/'agent/pending.json').write_text(json.dumps(dict(observation_id='o1',session_id='s')))
    (job/'inputs/o1/input.json').write_text('{}')
    ref=dict(primitives=[command('robo.wait(1)')],navigation_replay=dict(mode='recorded_navigation_live_manipulation'))
    replay=BoundPrimitiveReplay(tmp_path,ref)
    monkeypatch.setattr(replay_bindings,'public_context',lambda *_:current())
    boundaries=[]
    replay.submit=lambda j,p,c,b:boundaries.append(b)or c+1
    assert replay.step(0)==1 and boundaries[0]['physical_pause']
    assert boundaries[0]['quiescent'] is None
    assert not (tmp_path/'episode/primitives/replay_boundary_request.json').exists()
