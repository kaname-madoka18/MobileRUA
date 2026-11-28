"""Freeze the simulator's visual proposal and deliver its explicit agent verdict."""
import hashlib
import json
from pathlib import Path
import shutil
from string import Template

from mobilerua.transport.b1k.files import write_json
from mobilerua.config.b1k.paths import local_path
from mobilerua.policies.b1k.prompts import load_prompts, prompt_version, render_prompt
from mobilerua.policies.b1k.state_file import write_state_file
from mobilerua.transport.b1k.events import read


def snapshot_review(episode, destination, preview):
    folder=Path(destination)/preview['review_id'];folder.mkdir(parents=True,exist_ok=True)
    result=dict(preview,images={})
    for role,value in preview['images'].items():
        target=folder/(role+'.png');shutil.copyfile(local_path(value),target)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=preview['image_sha256'][role]:
            raise ValueError('Review image changed before it was frozen')
        result['images'][role]=str(target)
    if preview.get('component_images'):
        components=folder/'components';components.mkdir(exist_ok=True)
        result['component_images']={}
        for role,value in preview['component_images'].items():
            target=components/(role+'.png');shutil.copyfile(local_path(value),target)
            if hashlib.sha256(target.read_bytes()).hexdigest()!=preview['component_image_sha256'][role]:
                raise ValueError('Review component changed before it was frozen')
            result['component_images'][role]=str(target)
    if preview.get('background_artifact'):
        target=folder/'background.npz'
        shutil.copyfile(local_path(preview['background_artifact']),target)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=preview['background_sha256']:
            raise ValueError('Review point cloud changed before it was frozen')
        result['background_artifact']=str(target)
    if preview.get('candidate_artifact'):
        target=folder/'native_candidate.json'
        shutil.copyfile(local_path(preview['candidate_artifact']),target)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=preview['candidate_sha256']:
            raise ValueError('Review candidate changed before it was frozen')
        result['candidate_artifact']=str(target)
    current=read(Path(episode)/'primitives/review.json')
    if current!=preview:raise ValueError('Visual review is no longer current')
    write_json(folder/'input.json',result)
    return result


def review_observation(observation, preview):
    prompts=observation.get('prompt_templates') or load_prompts()
    details={k:v for k,v in preview.items() if k not in ('images','image_sha256','preparation_timing')}
    if 'collision_diagnostic' in details:
        details['collision_diagnostic']={k:v for k,v in details['collision_diagnostic'].items() if k!='timing'}
    images=preview['images'];hashes=preview['image_sha256']
    state_file=None
    uses_state_file='state_file' in Template(prompts['templates']['review']).get_identifiers()
    if observation.get('public_state_file') and 'state' in preview:
        root=Path(local_path(observation['public_state_file']['path'])).parent
        state_file=write_state_file(root/'reviews'/preview['review_id']/'public_state.json',preview['state'],
            session_id=observation['session_id'],observation_id=observation['observation_id'],
            review_id=preview['review_id'])
        if state_file['step']!=preview['observed_step']:
            raise ValueError('Review JSON state differs from the observed preview step')
    elif uses_state_file:
        raise ValueError('Review template requires the latest public state JSON snapshot')
    if prompt_version(prompts)==1:
        prompt=render_prompt('review',prompts=prompts,observation_prompt=observation['prompt'],
            details=json.dumps(details,ensure_ascii=False),review_id=preview['review_id'])
    elif observation.get('review_feedback'):
        prompt=render_prompt('feedback',prompts=prompts,kind='review',identifier=preview['review_id'],
            error=observation['review_feedback'])
        images={};hashes={}
    else:
        details={k:v for k,v in details.items() if k not in ('component_images','component_image_sha256',
            'trajectory_artifact','trajectory_sha256','route_sha256','background_artifact','background_sha256',
            'candidate_artifact','candidate_sha256',
            'review_id','status','physics_steps_during_review')}
        if details.get('mode')=='optional_fine_tuning':
            details['background']={k:v for k,v in details.get('background',{}).items() if k!='captures'}
        if uses_state_file:
            details.pop('state',None)
            # Mesh provenance and measured joints remain in the immutable
            # archive / public JSON; they are not new review context.
            details.pop('rendering',None)
            details.pop('measured_joint_positions',None)
            if details.get('name')=='set_joint_state':
                planned=details.get('planned_joint_positions',{})
                details['planned_joint_positions']={name:planned[name]
                    for name in details.get('requested_joint_positions',{}) if name in planned}
        elif 'state' in details:
            state={k:v for k,v in details['state'].items() if k not in ('task','step','head_affordance')}
            if 'image_layout' in details:state.pop('image_layout',None)
            details['state']=state
        prompt=render_prompt('review',prompts=prompts,details=json.dumps(details,ensure_ascii=False,separators=(',',':')),
            observation_id=observation.get('observation_id'),review_id=preview['review_id'],
            state_file=json.dumps(None if state_file is None else state_file['path'],ensure_ascii=False),
            state_sha256='' if state_file is None else state_file['sha256'])
    return dict(observation,prompt=prompt,images=images,input_kind='review',
        image_layout=preview.get('image_layout',observation.get('image_layout')),
        public_state_file=state_file,
        **({} if state_file is None else dict(review_observed_step=preview['observed_step'])),
        review_id=preview['review_id'],input_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        image_sha256=hashes)


def parse_review(response, preview):
    from mobilerua.commands.b1k.protocol import action_arguments
    if isinstance(response,str) and response.strip()=='accept':
        return dict(review_id=preview['review_id'],reject=False,approve=True,
            accept_current=True,code='accept',reason='Codex accepted the current candidate')
    if isinstance(response,str) and response.strip()=='reject':
        return dict(review_id=preview['review_id'],reject=True,approve=False,code=None,
            reason='Codex rejected the proposed primitive during fine tuning')
    parsed=action_arguments(response)
    allowed=('move_waypoints',) if preview['name'] in ('move_to','move_delta','move_waypoints') else ('navigate_waypoints',)
    if parsed['name'] not in allowed:
        raise ValueError('Return accept, a revised waypoint primitive, or reject')
    return dict(review_id=preview['review_id'],reject=False,approve=True,code=response.strip(),
        refined_name=parsed['name'],refined_args=parsed['args'],review_requested=parsed['review_requested'],
        reason='Codex returned a refined primitive')


def deliver_decision(episode, preview, verdict, *, thread_id):
    current=read(Path(episode)/'primitives/review.json')
    if current.get('review_id')!=preview['review_id'] or current.get('status')!='pending':
        raise ValueError('Fine-tuning proposal expired before its response was delivered')
    decision={key:preview[key] for key in ('review_id','session_id','request_id','observed_step','map_epoch')}
    decision.update(verdict,thread_id=thread_id)
    write_json(Path(episode)/'primitives/reviews'/preview['review_id']/'decision.json',decision)
    return decision
