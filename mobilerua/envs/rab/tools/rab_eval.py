"""Public task input and current observation for a single RAB session."""
import hashlib
import json
from pathlib import Path
from mobilerua.transport.rab.files import write_json
from mobilerua.robots.agibot_g1.model import TCP
from mobilerua.envs.rab.profile import GEOMETRY_BACKEND, MOTION_BACKEND


def public_status(session):
    obs=session.observation
    frozen=session.run/'task_input.json'
    if not frozen.exists():
        skill_path = Path(__file__).resolve().parents[3] / 'policies/rab/assets/skills/general.md'
        skill=skill_path.read_text()
        value=dict(geometry_backend=GEOMETRY_BACKEND,motion_backend=MOTION_BACKEND,collision_checking=True,
                   collision_scope='public_g1_arm_pair_primitives',
                   instruction=obs['instruction'],context=obs.get('context',''),skill=skill,
                   skill_source=str(skill_path),
                   instruction_source='unchanged original RAB public instruction',
                   context_source='unchanged original RAB public context',
                   instruction_sha256=hashlib.sha256(obs['instruction'].encode()).hexdigest(),
                   context_sha256=hashlib.sha256(str(obs.get('context','')).encode()).hexdigest(),
                   skill_sha256=hashlib.sha256(skill.encode()).hexdigest(),agent_backend='external_current_session')
        write_json(frozen,value)
    task=json.loads(frozen.read_text())
    if task['instruction']!=obs['instruction']or task['context']!=obs.get('context',''):
        raise ValueError('Native public task input changed within an episode')
    initial=session.run/'initial_targets.json'
    if not initial.exists():write_json(initial,session.state['held'])
    value=dict(episode_id=session.state['episode_id'],observation_id=session.state['observation_id'],step=obs['step'],time_s=obs['time_s'],
        instruction=task['instruction'],context=task['context'],skill_path=str(frozen),
        input_sources={k:v for k,v in task.items()if k.endswith(('_source','_sha256'))},
        native_joint_limits=session.state['contract']['joint_limits'],
        images=session.state['images'],public_state=session.model.state(obs),
        previous_primitive=session.state.get('previous_primitive'),episode_finished=session.state['finished'],
        primitive_count=session.state['primitive_count'],
        grasp_candidates=session.state.get('grasp_candidates',{}),
        support_planes=session.state.get('support_planes',{}),
        interaction_intent=session.state.get('interaction_intent'),
        interaction_preview=session.state.get('interaction_preview'))
    if value['interaction_preview'] is not None:
        value['interaction_preview']=dict(value['interaction_preview'],
            measurement_is_current=value['interaction_preview']['observation_id']==value['observation_id'])
    if session.state.get('joint_tracking'):
        value['joint_tracking'] = session.state['joint_tracking']
    for key in ('object_masks','rgb_measurements'):
        value[key]={ident:{k:v for k,v in meta.items()if k!='path'}
            for ident,meta in session.state.get(key,{}).items()if meta['observation_id']==value['observation_id']}
    if 'navigation'in obs:value['navigation']={k:v for k,v in obs['navigation'].items()if k!='map_png'}
    from PIL import Image
    from mobilerua.perception.rab.calibrated_rays import project
    sizes={}
    for name in ('head','left','right'):
        with Image.open(session.state['images'][name])as image:sizes[name]=list(image.size)
    value['image_dimensions_wh']=sizes
    value['tcp_pixels']={}
    for arm,link in TCP.items():
        point=session.model.fk(obs,link)[:3,3]
        value['tcp_pixels'][arm]={camera:project(session.model.intrinsic(camera,*sizes[camera]),
            session.model.camera(obs,camera),point)for camera in sizes}
    from mobilerua.policies.rab.wait_feedback import waiting_feedback
    feedback = waiting_feedback(session)
    if feedback is not None:
        value['execution_efficiency'] = feedback
    from mobilerua.policies.rab.posture_feedback import articulation_feedback
    posture=articulation_feedback(session)
    if posture is not None:
        value['articulation_geometry']=posture
    write_json(session.run/'pending.json',value)
    return value
