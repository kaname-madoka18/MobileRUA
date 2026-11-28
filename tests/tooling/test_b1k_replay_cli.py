"""回放外层读取共享文件时，不把瞬态 inode 更新当成执行失败。"""
import errno
import importlib.util
from pathlib import Path


def entry():
    path=Path(__file__).resolve().parents[2]/'scripts/evaluation/b1k/reproduce.py'
    spec=importlib.util.spec_from_file_location('b1k_replay_entry',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metadata_reopens_an_atomically_replaced_inode(tmp_path,monkeypatch):
    module=entry();path=tmp_path/'state.json';path.write_text('{"state":"completed"}')
    original=Path.read_text;attempts=[]
    def replace_once(self,*args,**kwargs):
        if self==path:
            attempts.append(1)
            if len(attempts)==1:raise OSError(errno.ESTALE,'replaced inode')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',replace_once)
    assert module.read(path)=={'state':'completed'}
    assert len(attempts)==2


def test_closed_pending_observation_never_submits_an_action(tmp_path):
    module=entry();folder=tmp_path/'jobs/job_0000/agent';folder.mkdir(parents=True)
    (folder/'pending.json').write_text('{}')
    assert module.replay_pending(tmp_path,{'primitives':[{'code':'robo.wait(1)'}]},0)==0


def test_divergence_requests_native_finalization(tmp_path):
    import json
    module=entry();job=tmp_path/'jobs/job_0000';job.mkdir(parents=True)
    episode=tmp_path/'episode';(episode/'primitives').mkdir(parents=True)
    (job/'state.json').write_text(json.dumps(dict(episode=str(episode))))
    (episode/'run_config.json').write_text(json.dumps(dict(human_session_id='s')))
    (episode/'result.json').write_text(json.dumps(dict(status='running')))
    module.finish_replay(tmp_path,'primitive_replay_divergence')
    finish=json.loads((episode/'primitives/finish.json').read_text())
    assert finish['session_id']=='s' and finish['reason']=='primitive_replay_divergence'
    assert not (tmp_path/'STOP').exists()


def test_terminal_acknowledgement_only_unblocks_ended_external_agent(tmp_path):
    import json
    module=entry();job=tmp_path/'jobs/job_0000';(job/'agent').mkdir(parents=True)
    episode=tmp_path/'episode';episode.mkdir()
    (tmp_path/'config.json').write_text(json.dumps(dict(agent=dict(backend='external'))))
    (job/'state.json').write_text(json.dumps(dict(episode=str(episode))))
    (job/'agent/pending.json').write_text(json.dumps(dict(observation_id='o',session_id='s')))
    (episode/'run_config.json').write_text(json.dumps(dict(human_session_id='s')))
    native=episode/'result.json';native.write_text(json.dumps(dict(status='running')))
    assert not module.acknowledge_terminal_external(tmp_path)
    native.write_text(json.dumps(dict(status='completed')))
    assert module.acknowledge_terminal_external(tmp_path)
    response=json.loads((job/'agent/responses/o.json').read_text())
    assert response['terminal_native_acknowledgement'] and response['session_id']=='s'
    assert not module.acknowledge_terminal_external(tmp_path)
    assert not (job/'submission_attempts.jsonl').exists()
    assert not (tmp_path/'STOP').exists()
