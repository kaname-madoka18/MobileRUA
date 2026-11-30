"""Preserve a recorded deadline event while recomputing real tool actions."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

if not (Path(__file__).resolve().parents[2] / 'mobilerua/robots/r1_pro/geometry/assets/r1pro_gripper_geometry_3mm.npz').is_file():
    pytest.skip('External R1 Pro asset bundle not bound; run mobilerua.robots.r1_pro.asset_cache bind', allow_module_level=True)

from mobilerua.envs.b1k.primitives.recorded_deadline import RecordedDeadline, for_job
from mobilerua.manipulation.b1k.r1_pro_control import RoboHarnessControl
from mobilerua.robots.r1_pro.tools import reset_body


@pytest.fixture
def controller():
    c=SimpleNamespace(policy=SimpleNamespace(config=dict(purpose='infrastructure_probe')),
        session_id='s1',_official_adapter=SimpleNamespace(current=SimpleNamespace(sequence=43)),
        trunk_qpos=lambda:np.zeros(4),hold_action=lambda:np.zeros(27),
        make_action=lambda **kw:np.r_[kw['trunk'],np.zeros(23)],
        adopt_targets=lambda:None,raise_if_cancelled=lambda *args:None,
        _primitive_execution_clock=None,result=None,last_result=None)
    c.set_result=lambda value:setattr(c,'result',value)
    return c


def event(steps=3):
    return dict(action_steps=steps,timeout_s=45.,source_receipt_sha256='a'*64)


def test_actual_reset_generator_uses_recorded_deadline_but_keeps_live_actions(controller,monkeypatch):
    # A slow real wall clock would expire before the first body action.
    reads=iter([0.,100.])
    monkeypatch.setattr(reset_body,'time',SimpleNamespace(monotonic=lambda:next(reads)))
    clock=RecordedDeadline(controller,event())
    execution=RoboHarnessControl.start(controller,'reset_body',{},deadline_clock=clock)
    actions=[]
    while not execution.done:
        result=execution.advance()
        if result is None:
            actions.append(execution.action.copy())
            controller._official_adapter.current.sequence+=1
    assert len(actions)==4  # Three computed body actions and the final hold.
    assert any(np.any(a) for a in actions[:3])
    assert controller.last_result['timed_out'] is True
    assert controller.last_result['action_steps']==3
    assert controller.last_result['timeout_s']==45.
    assert controller.last_result['primitive_replay_deadline']['triggered_at_action']==3
    assert controller._primitive_execution_clock is None


def test_without_replay_clock_original_wall_deadline_remains(controller,monkeypatch):
    reads=iter([0.,100.])
    monkeypatch.setattr(reset_body,'time',SimpleNamespace(monotonic=lambda:next(reads)))
    execution=RoboHarnessControl.start(controller,'reset_body',{})
    while not execution.done:
        if execution.advance() is None:controller._official_adapter.current.sequence+=1
    assert controller.last_result['timed_out'] is True
    assert controller.last_result['action_steps']==0
    assert 'primitive_replay_deadline' not in controller.last_result


def test_clock_cannot_be_enabled_for_online_or_another_tool(controller):
    clock=RecordedDeadline(controller,event())
    with pytest.raises(ValueError,match='reset_body probes'):
        RoboHarnessControl.start(controller,'close_gripper',{},deadline_clock=clock)
    controller.policy.config['purpose']='main_evaluation'
    with pytest.raises(ValueError,match='reset_body probes'):
        RoboHarnessControl.start(controller,'reset_body',{},deadline_clock=clock)


def test_cancellation_releases_clock_without_reporting_a_timeout(controller):
    clock=RecordedDeadline(controller,event())
    execution=RoboHarnessControl.start(controller,'reset_body',{},deadline_clock=clock)
    execution.cancel('cancelled by test')
    assert controller._primitive_execution_clock is None
    assert controller.last_result['primitive_replay_deadline']['triggered_at_action'] is None


def test_manifest_binding_and_probe_guard(controller,tmp_path):
    entry=dict(name='reset_body',args={'keep_ori_arm':'left'},wall_deadline=event())
    path=tmp_path/'reference.json';raw=json.dumps(dict(commands=[entry])).encode();path.write_bytes(raw)
    policy=controller.policy;policy.roboharness=controller
    policy.config.update(primitive_replay_navigation=str(path),
        primitive_replay_navigation_sha256=hashlib.sha256(raw).hexdigest())
    job=dict(name='reset_body',args={'keep_ori_arm':'left'},request_id='job_0000_000002_000000')
    assert isinstance(for_job(policy,job),RecordedDeadline)
    with pytest.raises(ValueError,match='another primitive'):
        for_job(policy,dict(job,args={}))
    policy.config['purpose']='main_evaluation'
    with pytest.raises(ValueError,match='infrastructure probes'):for_job(policy,job)
    policy.config['purpose']='infrastructure_probe';path.write_bytes(raw+b' ')
    with pytest.raises(ValueError,match='manifest changed'):for_job(policy,job)


def test_preparation_binds_original_timeout_receipt_and_action_boundary(tmp_path):
    from mobilerua.evaluation.b1k.navigation_fixture import prepare
    job=tmp_path/'job';job.mkdir();episode=tmp_path/'episode';episode.mkdir()
    (job/'state.json').write_text(json.dumps(dict(episode=str(episode))))
    np.save(episode/'actions.npy',np.zeros((5,27),np.float32))
    receipts=episode/'primitives/results';receipts.mkdir(parents=True)
    receipt=dict(result=dict(state=dict(roboharness=dict(last_tool_result=dict(
        tool='reset_body',timed_out=True,action_steps=3,timeout_s=45.)))))
    raw=json.dumps(receipt).encode();(receipts/'r1.json').write_bytes(raw)
    ref=dict(source_job=str(job),primitives=[
        dict(code='robo.reset_body()',reference_request_id='r1',context=dict(step=1)),
        dict(code="robo.close_gripper('left')",reference_request_id='r2',context=dict(step=5))])
    out=tmp_path/'out';out.mkdir();path=prepare(out,ref)
    entry=json.loads(path.read_text())['commands'][0]
    assert entry['wall_deadline']['action_steps']==3
    assert entry['wall_deadline']['source_receipt_sha256']==hashlib.sha256(raw).hexdigest()
    assert 'first' not in entry  # Body motor actions are never loaded as a fixture.
    assert ref['primitives'][0]['deadline_fixture']['action_range']==[0,4]
    ref['primitives'][1]['context']['step']=4
    other=tmp_path/'other';other.mkdir()
    with pytest.raises(ValueError,match='one final hold'):prepare(other,ref)
