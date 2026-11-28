"""检查重放引用完整性与拒绝伪造计分成功的行为。"""
from pathlib import Path
import json
import numpy as np

import pytest

from mobilerua.evaluation.b1k.replay import reference_manifest, audit_replay


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def recorded_job(tmp_path):
    job = tmp_path/'run/jobs/job_0000'
    episode = job/'evaluation/episode_001'
    save(job/'state.json', {'episode':str(episode)})
    save(episode/'result.json', {'status':'completed','seed':5,'native_result':{
        'task':'picking_up_trash','instance_id':301,'success':False,'q_score':{'final':1/3}}})
    save(job.parent.parent/'config.json', {'selection':{'tasks':[1],'instances':[0],'rollouts':1,'seed_base':5}})
    save(job.parent.parent/'manifest.json', {'main_revision':'reference-source'})
    code = 'robo.wait(1)'
    save(job/'submission_attempts.jsonl', {'accepted':True,'request_id':'r1','code':code})
    (job/'actions').mkdir()
    (job/'actions/r1.py').write_text(code+'\n')
    np.save(episode/'actions.npy',np.zeros((1,27),dtype=np.float32))
    save(episode/'primitives/results/r1.json',{'status':'completed','result':{'primitive_calls':[]}})
    return job


def test_reference_accepts_partial_official_score_and_validates_source(recorded_job):
    ref = reference_manifest(recorded_job)
    assert ref['expected_q'] == 1/3
    assert ref['expected_success'] is False
    assert len(ref['primitives']) == 1
    (recorded_job/'actions/r1.py').write_text('robo.wait(2)')
    with pytest.raises(ValueError, match='differs'):
        reference_manifest(recorded_job)


def test_duplicate_accepted_command_is_rejected(recorded_job):
    p=recorded_job/'submission_attempts.jsonl'
    p.write_text(p.read_text()+'\n'+p.read_text())
    with pytest.raises(ValueError, match='Duplicate'):
        reference_manifest(recorded_job)


def test_score_alone_does_not_certify_replay(recorded_job):
    ref = reference_manifest(recorded_job)
    report = audit_replay(recorded_job, ref, returncode=0)
    assert report['sequence_matches']
    assert report['passed']
    save(recorded_job/'submission_attempts.jsonl', {'accepted':True,'request_id':'r1','code':'robo.wait(2)'})
    assert not audit_replay(recorded_job, ref, returncode=0)['passed']


def test_native_success_may_end_a_valid_prefix(recorded_job):
    state=json.loads((recorded_job/'state.json').read_text())
    path=Path(state['episode'])/'result.json'
    value=json.loads(path.read_text())
    value['native_result'].update(success=True,q_score={'final':1.})
    save(path,value)
    ref=reference_manifest(recorded_job)
    ref['primitives'].append({'code':'robo.wait(2)'})
    result=audit_replay(recorded_job,ref,returncode=0)
    assert result['passed'] and result['early_native_success']
    assert result['prefix_matches'] and not result['sequence_matches']
    save(recorded_job/'submission_attempts.jsonl',{'accepted':True,'request_id':'r1','code':'robo.wait(3)'})
    assert not audit_replay(recorded_job,ref,returncode=0)['passed']


def test_partial_score_cannot_justify_an_incomplete_sequence(recorded_job):
    ref=reference_manifest(recorded_job)
    ref['primitives'].append({'code':'robo.wait(2)'})
    assert not audit_replay(recorded_job,ref,returncode=0)['passed']


def test_wrong_native_identity_and_fusion_failures_are_not_certified(recorded_job):
    ref=reference_manifest(recorded_job)
    ref['seed']+=1
    assert not audit_replay(recorded_job,ref,returncode=0)['passed']
    ref['seed']-=1
    state=json.loads((recorded_job/'state.json').read_text())
    save(Path(state['episode'])/'primitives/results/r1.json',{
        'status':'completed','result':{'value':'Navigation localization unavailable: fusion_error'}})
    result=audit_replay(recorded_job,ref,returncode=0)
    assert result['infrastructure_errors'] and not result['passed']


def test_model_calls_and_failed_launcher_invalidate_replay(recorded_job):
    ref = reference_manifest(recorded_job)
    assert not audit_replay(recorded_job, ref, returncode=1)['passed']
    save(recorded_job/'agent/calls.jsonl', {'model':'unexpected'})
    assert not audit_replay(recorded_job, ref, returncode=0)['passed']


def test_recorded_navigation_audit_checks_actual_native_action_bytes(recorded_job,tmp_path):
    ref=reference_manifest(recorded_job)
    source=tmp_path/'baseline';source.mkdir();episode=source/'episode';episode.mkdir()
    save(source/'state.json',dict(episode=str(episode)))
    np.save(episode/'actions.npy',np.zeros((1,27),dtype=np.float32))
    ref['source_job']=str(source)
    ref['primitives'][0].update(navigation_fixture=True,navigation_action_range=[0,1])
    save(recorded_job/'submission_attempts.jsonl',dict(accepted=True,request_id='r1',
        observation_id='o1',code='robo.wait(1)'))
    save(recorded_job/'inputs/o1/input.json',dict(step=1))
    actual_episode=Path(json.loads((recorded_job/'state.json').read_text())['episode'])
    save(actual_episode/'primitives/results/r1.json',dict(status='completed',
        result=dict(primitive_calls=[dict(tool='wait',steps_used=1)])))
    assert audit_replay(recorded_job,ref,returncode=0)['passed']
    ref['primitives'][0]['navigation_action_range']=[0,2]
    np.save(episode/'actions.npy',np.zeros((2,27),dtype=np.float32))
    assert not audit_replay(recorded_job,ref,returncode=0)['passed']
    ref['primitives'][0]['navigation_action_range']=[0,1]
    np.save(episode/'actions.npy',np.zeros((1,27),dtype=np.float32))
    bad=np.ones((1,27),dtype=np.float32);np.save(actual_episode/'actions.npy',bad)
    report=audit_replay(recorded_job,ref,returncode=0)
    assert not report['passed'] and not report['navigation_action_checks'][0]['exact_native_actions_match']


def test_deadline_audit_requires_authentic_source_and_actual_timeout_event(recorded_job,tmp_path):
    import hashlib
    ref=reference_manifest(recorded_job)
    source=tmp_path/'source';source.mkdir();source_episode=source/'episode';source_episode.mkdir()
    save(source/'state.json',dict(episode=str(source_episode)))
    np.save(source_episode/'actions.npy',np.zeros((4,27),np.float32))
    payload=dict(tool='reset_body',timed_out=True,timeout_s=45.,action_steps=3)
    path=source_episode/'primitives/results/source_r1.json'
    save(path,dict(result=dict(state=dict(roboharness=dict(last_tool_result=payload)))))
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    ref['source_job']=str(source)
    ref['primitives'][0].update(code='robo.reset_body()',reference_request_id='source_r1',
        deadline_fixture=dict(source_receipt_sha256=sha,action_steps=3,timeout_s=45.,action_range=[0,4]))
    save(recorded_job/'submission_attempts.jsonl',dict(accepted=True,request_id='r1',
        observation_id='o1',code='robo.reset_body()'))
    save(recorded_job/'inputs/o1/input.json',dict(step=1))
    episode=Path(json.loads((recorded_job/'state.json').read_text())['episode'])
    np.save(episode/'actions.npy',np.zeros((4,27),np.float32))
    actual=dict(payload,primitive_replay_deadline=dict(mode='recorded_wall_deadline_live_actions',
        source_receipt_sha256=sha,expected_action_steps=3,timeout_s=45.,triggered_at_action=3))
    receipt=dict(result=dict(primitive_calls=[dict(steps_used=4)],
        state=dict(roboharness=dict(last_tool_result=actual))))
    target=episode/'primitives/results/r1.json';save(target,receipt)
    report=audit_replay(recorded_job,ref,returncode=0)
    assert report['passed'] and report['deadline_event_checks'][0]['exact_live_actions_match']
    assert report['primitives_expected']==report['primitives_submitted']==1
    actual['primitive_replay_deadline']['triggered_at_action']=2;save(target,receipt)
    assert not audit_replay(recorded_job,ref,returncode=0)['passed']
    actual['primitive_replay_deadline']['triggered_at_action']=3;save(target,receipt)
    path.write_text(path.read_text()+' ')
    assert not audit_replay(recorded_job,ref,returncode=0)['passed']
