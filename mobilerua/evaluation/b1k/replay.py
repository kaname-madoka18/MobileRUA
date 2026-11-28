"""Freeze and audit recorded B1K primitive submissions without model calls."""
from pathlib import Path
import hashlib
import json

import numpy as np

from mobilerua.commands.b1k.protocol import validate_action
from mobilerua.evaluation.b1k.replay_bindings import public_context, tool_result, audited_codes


def reference_manifest(job):
    job = Path(job).resolve(strict=True)
    state = json.loads((job / 'state.json').read_text())
    episode = Path(state['episode'])
    result_path = episode / 'result.json'
    result_bytes = result_path.read_bytes()
    result = json.loads(result_bytes)
    native = result.get('native_result') or result.get('official_result') or {}
    if result.get('status') != 'completed' or (native.get('q_score') or {}).get('final') is None:
        raise ValueError('A completed native reference with a final Q-score is required')
    run = job.parent.parent
    config = json.loads((run / 'config.json').read_text())
    run_manifest = json.loads((run / 'manifest.json').read_text())
    commands = []
    identities = set()
    for line in (job / 'submission_attempts.jsonl').read_text().splitlines():
        submission = json.loads(line)
        if not submission.get('accepted'):
            continue
        identifier = submission['request_id']
        if identifier in identities:
            raise ValueError('Duplicate accepted primitive identity in the reference')
        if submission.get('context_control'):
            raise ValueError('This replay profile requires physical primitives without context rollback')
        code = submission['code']
        validate_action(code)
        original = job / 'actions' / (identifier + '.py')
        if original.read_text().strip() != code.strip():
            raise ValueError('Recorded primitive differs from its accepted source file')
        receipt_path=episode/'primitives/results'/(identifier+'.json')
        receipt=json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
        command = dict(reference_request_id=identifier, code=code,
                             sha256=hashlib.sha256(code.encode()).hexdigest(),
                             receipt_status=receipt.get('status'),
                             primitive_calls=(receipt.get('result') or {}).get('primitive_calls',[]),
                             tool_result=tool_result(receipt))
        if submission.get('observation_id'):
            input_path = job/'inputs'/submission['observation_id']/'input.json'
            raw = input_path.read_bytes()
            command.update(context=public_context(json.loads(raw), episode),
                input_sha256=hashlib.sha256(raw).hexdigest(),
                reference_observation_id=submission['observation_id'])
        commands.append(command)
        identities.add(identifier)
    if not commands:
        raise ValueError('The completed reference contains no accepted primitives')
    return dict(
        schema_version=1,
        mode='primitive_replay',
        source_job=str(job),
        source_revision=run_manifest['main_revision'],
        source_result_sha256=hashlib.sha256(result_bytes).hexdigest(),
        task=native['task'],
        instance_id=native['instance_id'],
        seed=result['seed'],
        selection=config['selection'],
        expected_q=native['q_score']['final'],
        expected_success=native['success'],
        primitives=commands,
    )


def audit_replay(job, reference, *, returncode):
    job = Path(job)
    state = json.loads((job / 'state.json').read_text())
    result = json.loads((Path(state['episode']) / 'result.json').read_text())
    native = result.get('native_result') or result.get('official_result') or {}
    submissions=job/'submission_attempts.jsonl'
    actual = [json.loads(line) for line in submissions.read_text().splitlines()] if submissions.exists() else []
    accepted = [row for row in actual if row.get('accepted')]
    codes, binding_errors = audited_codes(job, reference, accepted)
    expected = [row['code'] for row in reference['primitives']]
    model_calls = job / 'agent/calls.jsonl'
    no_model_calls = not model_calls.exists() or not model_calls.read_text().strip()
    sequence_matches = codes == expected
    receipt_counts={}
    missing_receipts=[]
    infrastructure_errors=[]
    for row in actual:
        if not row.get('accepted'):continue
        path=Path(state['episode'])/'primitives/results'/(row['request_id']+'.json')
        if not path.is_file():
            missing_receipts.append(row['request_id'])
            continue
        receipt=json.loads(path.read_text())
        status=receipt.get('status','unknown')
        receipt_counts[status]=receipt_counts.get(status,0)+1
        payload=str(receipt.get('result',{}))
        if 'fusion_error' in payload or 'cuRobo worker exited' in payload:
            infrastructure_errors.append(dict(request_id=row['request_id'],code=row['code'],status=status))
    actions_path=Path(state['episode'])/'actions.npy'
    actions=baseline=None
    action_evidence=dict(path=str(actions_path),valid=False)
    if actions_path.is_file():
        actions=np.load(actions_path,allow_pickle=False)
        action_evidence.update(shape=list(actions.shape),dtype=str(actions.dtype),
            sha256=hashlib.sha256(actions_path.read_bytes()).hexdigest(),
            valid=actions.ndim==2 and actions.shape[1]==27 and len(actions)>0
                  and str(actions.dtype)=='float32' and bool(np.isfinite(actions).all()))
    source_actions=Path(reference['source_job'])
    source_episode=None
    if (source_actions/'state.json').is_file():
        source_episode=Path(json.loads((source_actions/'state.json').read_text())['episode'])
        if (source_episode/'actions.npy').is_file():
            baseline=np.load(source_episode/'actions.npy',allow_pickle=False)
            action_evidence['reference_shape']=list(baseline.shape)
            action_evidence['exact_bytes_match']=action_evidence.get('sha256')==hashlib.sha256((source_episode/'actions.npy').read_bytes()).hexdigest()
    q = (native.get('q_score') or {}).get('final')
    score_matches = q is not None and abs(q - reference['expected_q']) <= 1e-9
    success_matches = native.get('success') is reference['expected_success']
    identity_matches=(native.get('task')==reference['task']
        and native.get('instance_id')==reference['instance_id'] and result.get('seed')==reference['seed'])
    prefix_matches=codes==expected[:len(codes)]
    early_native_success=(0<len(codes)<len(expected) and prefix_matches
        and native.get('success') is True and reference['expected_success'] is True and score_matches)
    sequence_valid=sequence_matches or early_native_success
    navigation_actions=[]
    for index,row in enumerate(accepted):
        command=reference['primitives'][index] if index<len(reference['primitives']) else {}
        if not command.get('navigation_fixture'):continue
        receipt_path=Path(state['episode'])/'primitives/results'/(row['request_id']+'.json')
        receipt=json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
        calls=(receipt.get('result')or{}).get('primitive_calls')or[]
        steps=calls[0].get('steps_used') if calls else None
        first,last=command['navigation_action_range']
        start=json.loads((job/'inputs'/row['observation_id']/'input.json').read_text())['step']-1
        valid=False
        if isinstance(steps,int) and 0<=steps<=last-first and actions is not None and baseline is not None:
            a=actions[start:start+steps];b=baseline[first:first+steps]
            complete=steps==last-first or (early_native_success and index==len(accepted)-1)
            valid=complete and len(a)==len(b)==steps and a.tobytes()==b.tobytes()
        navigation_actions.append(dict(index=index,source_range=[first,last],candidate_start=start,
            steps=steps,expected_steps=last-first,exact_native_actions_match=valid))
    deadline_checks=[]
    for index,row in enumerate(accepted):
        command=reference['primitives'][index] if index<len(reference['primitives']) else {}
        event=command.get('deadline_fixture')
        if event is None:continue
        receipt_path=Path(state['episode'])/'primitives/results'/(row['request_id']+'.json')
        receipt=json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
        payload=(((receipt.get('result')or{}).get('state')or{}).get('roboharness')or{}).get('last_tool_result')or{}
        expected_deadline=dict(mode='recorded_wall_deadline_live_actions',
            source_receipt_sha256=event['source_receipt_sha256'],
            expected_action_steps=event['action_steps'],timeout_s=event['timeout_s'],
            triggered_at_action=event['action_steps'])
        if source_episode is None:
            deadline_checks.append(dict(index=index,deadline_reproduced=False,reason='missing source episode'))
            continue
        source_path=source_episode/'primitives/results'/(command['reference_request_id']+'.json')
        if not source_path.is_file():
            deadline_checks.append(dict(index=index,deadline_reproduced=False,reason='missing source deadline receipt'))
            continue
        source_raw=source_path.read_bytes()
        source_payload=(((json.loads(source_raw).get('result')or{}).get('state')or{}).get('roboharness')or{}).get('last_tool_result')or{}
        valid=(hashlib.sha256(source_raw).hexdigest()==event['source_receipt_sha256']
            and source_payload.get('tool')==payload.get('tool')=='reset_body'
            and source_payload.get('timed_out') is True and payload.get('timed_out') is True
            and source_payload.get('action_steps')==payload.get('action_steps')==event['action_steps']
            and source_payload.get('timeout_s')==payload.get('timeout_s')==event['timeout_s']
            and payload.get('primitive_replay_deadline')==expected_deadline)
        calls=(receipt.get('result')or{}).get('primitive_calls')or[]
        steps=calls[0].get('steps_used') if calls else None
        first,last=event['action_range']
        start=json.loads((job/'inputs'/row['observation_id']/'input.json').read_text())['step']-1
        exact=(actions is not None and baseline is not None and steps==last-first
            and actions[start:start+steps].tobytes()==baseline[first:last].tobytes())
        deadline_checks.append(dict(index=index,deadline_reproduced=bool(valid and steps==event['action_steps']+1),
            live_action_steps=payload.get('action_steps'),expected_action_steps=event['action_steps'],
            timeout_s=payload.get('timeout_s'),exact_live_actions_match=bool(exact)))
    acknowledgements=job/'terminal_acknowledgements.jsonl'
    acknowledgements=[json.loads(line) for line in acknowledgements.read_text().splitlines()] if acknowledgements.is_file() else []
    accepted_observations={row.get('observation_id') for row in accepted}
    acknowledgement_applied=any(row.get('observation_id') in accepted_observations for row in acknowledgements)
    return dict(
        passed=returncode == 0 and result.get('status') == 'completed'
               and sequence_valid and identity_matches and score_matches and success_matches and no_model_calls
               and action_evidence['valid'] and not missing_receipts and not infrastructure_errors and not binding_errors
               and all(row['exact_native_actions_match'] for row in navigation_actions)
               and all(row['deadline_reproduced'] for row in deadline_checks) and not acknowledgement_applied,
        mode='primitive_replay',
        primitives_expected=len(expected),
        primitives_submitted=len(codes),
        sequence_matches=sequence_matches,
        prefix_matches=prefix_matches,
        early_native_success=early_native_success,
        sequence_valid=sequence_valid,
        identity_matches=identity_matches,
        receipt_status_counts=receipt_counts,
        missing_receipts=missing_receipts,
        infrastructure_errors=infrastructure_errors,
        binding_errors=binding_errors,
        session_bindings=(job/'replay_bindings.jsonl').is_file(),
        navigation_mode=(reference.get('navigation_replay')or{}).get('mode','live_navigation'),
        navigation_action_checks=navigation_actions,
        deadline_event_checks=deadline_checks,
        terminal_acknowledgements=len(acknowledgements),
        terminal_acknowledgement_applied_as_primitive=acknowledgement_applied,
        physical_actions=action_evidence,
        new_model_calls=0 if no_model_calls else None,
        native_q=q,
        expected_q=reference['expected_q'],
        native_success=native.get('success'),
        expected_success=reference['expected_success'],
        source_job=reference['source_job'],
    )
