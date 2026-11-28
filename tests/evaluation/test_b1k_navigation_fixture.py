"""Recorded navigation uses exact native actions and never claims a new goal verdict."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mobilerua.evaluation.b1k.navigation_fixture import prepare
from mobilerua.envs.b1k.primitives.recorded_navigation import RecordedNavigation, begin
from mobilerua.evaluation.b1k.replay_bindings import translate


@pytest.fixture
def fixture(tmp_path):
    job=tmp_path/'reference/job';job.mkdir(parents=True)
    episode=tmp_path/'episode';episode.mkdir()
    actions=np.arange(5*27,dtype=np.float32).reshape(5,27)/200
    np.save(episode/'actions.npy',actions)
    (job/'state.json').write_text(json.dumps(dict(episode=str(episode))))
    ref=dict(source_job=str(job),primitives=[
        dict(reference_request_id='source_0',code='robo.wait(2)',context=dict(step=2),
            primitive_calls=[dict(tool='wait',status='completed')],receipt_status='completed'),
        dict(reference_request_id='source_1',code="robo.close_gripper('left')",context=dict(step=4),
            primitive_calls=[],receipt_status='completed')])
    output=tmp_path/'output';output.mkdir();path=prepare(output,ref)
    sent=[];adopted=[]
    planner_frame=np.array([1.84,1.83,.85])
    def commit(action):
        sent.append(action.copy())
        planner_frame[:]+=action[:3]/30.
    policy=SimpleNamespace(config=dict(purpose='infrastructure_probe',primitive_replay_navigation=str(path),
        primitive_replay_navigation_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        roboharness=SimpleNamespace(commit_navigation_action_prediction=commit,
            planner_frame=planner_frame,adopt_targets=lambda:adopted.append(1)))
    job=dict(name='wait',args=dict(max_steps=2),request_id='job_0000_000002_000000')
    return path,ref,actions,policy,job,sent,adopted


def test_fixture_preserves_exact_slice_and_does_not_claim_arrival(fixture):
    path,ref,actions,policy,job,sent,adopted=fixture
    assert ref['primitives'][0]['navigation_action_range']==[1,3]
    assert begin(policy,job)
    execution=job['roboharness']
    planner_frame=policy.roboharness.planner_frame.copy()
    for expected in actions[1:3]:
        assert execution.advance() is None
        np.testing.assert_array_equal(execution.action,expected)
        np.testing.assert_array_equal(policy.roboharness.planner_frame,planner_frame)
    result=execution.advance()
    assert result['status']=='recorded_navigation_replayed' and result['steps_used']==2
    assert not result['reached'] and not result['navigation_goal_verified']
    assert sent==[]
    assert adopted==[1]


def test_fixture_rejects_modified_actions_wrong_command_and_online_use(fixture):
    path,ref,actions,policy,job,*_=fixture
    wrong=dict(job,args=dict(max_steps=3))
    with pytest.raises(ValueError,match='another primitive'):RecordedNavigation(policy,wrong,path)
    policy.config['purpose']='main_evaluation'
    with pytest.raises(ValueError,match='infrastructure probes'):begin(policy,job)
    policy.config['purpose']='infrastructure_probe'
    actions[1,0]+=1;np.save(path.parent/'actions.npy',actions)
    with pytest.raises(ValueError,match='action file changed'):RecordedNavigation(policy,job,path)


def test_recorded_navigation_keeps_literal_goal_instead_of_rebasing():
    source=dict(code='robo.navigate_to([1.,2.], yaw=.3)',navigation_fixture=True,
        context=dict(head_image_id='img_0001'))
    code,evidence=translate(source,dict(head_image_id='img_0003'),{})
    assert code=='robo.navigate_to([1.0, 2.0], yaw=0.3)'
    np.testing.assert_array_equal(evidence['map_from_reference_map'],np.eye(3))
