"""B1K rollout prompt and explicitly bound action validation."""
import ast
import hashlib
import json
from pathlib import Path
from string import Template
from mobilerua.config.b1k.paths import ROOT
from mobilerua.commands.b1k.cell_protocol import MOTIONS as COMMON_MOTIONS, validate_motion
from mobilerua.policies.b1k.prompts import load_prompts, prompt_version, render_prompt
from mobilerua.commands.b1k.robot import BehaviorRobot
from mobilerua.policies.b1k.subtasks import RolloutRobot, CONTEXT_PRIMITIVES
from mobilerua.envs.b1k.tasks.instructions import episode_skills, PRIMITIVE_SKILL

from mobilerua.commands.b1k.r1_pro_tools import TOOL_NAMES, NAVIGATION_NAMES

MOTIONS = (*TOOL_NAMES, *NAVIGATION_NAMES, *sorted(CONTEXT_PRIMITIVES))
FINE_TUNABLE = frozenset(('navigate_to', 'navigate_arrow', 'navigate_waypoints'))


def action_response(response):
    """One literal primitive, optionally followed by the standalone word review."""
    if not isinstance(response, str):
        raise ValueError('Return one primitive line, optionally followed by review')
    lines = response.strip().splitlines()
    requested = len(lines) == 2 and lines[1].strip() == 'review'
    if len(lines) != (2 if requested else 1):
        raise ValueError('Return one primitive line, optionally followed by a standalone review line')
    code = lines[0].strip()
    try:
        name = validate_motion(code, robot_type=RolloutRobot, motions=MOTIONS)
    except SyntaxError as error:
        raise ValueError('Primitive must be one valid literal robo call') from error
    if requested and name not in FINE_TUNABLE:
        raise ValueError('Optional review supports EEF motion and navigation primitives only')
    return dict(code=code, name=name, review_requested=requested)


def validate_action(code):
    return action_response(code)['name']


def action_arguments(response):
    """Run the public argument normalization against a capture-only robot."""
    parsed = action_response(response)
    call = ast.parse(parsed['code']).body[0].value
    def literal(node):
        if isinstance(node, ast.Attribute):
            return getattr(BehaviorRobot, node.attr)
        return ast.literal_eval(node)
    class Capture(RolloutRobot):
        def _motion(self, name, **args):
            return name, args
    robot = object.__new__(Capture)
    name, args = getattr(robot, parsed['name'])(*[literal(n) for n in call.args],
        **{n.arg: literal(n.value) for n in call.keywords})
    return dict(parsed, name=name, args=args)


def observation_token(session, step, request_id=None):
    return hashlib.sha256(json.dumps([session, step, request_id], separators=(',', ':')).encode()).hexdigest()


def episode_context(*, state, session, instructions=None, prompts=None, skill_root=None, skills=None):
    """Static task/API context is archived once and delivered once per agent thread."""
    prompts = load_prompts() if prompts is None else prompts
    if prompt_version(prompts) == 1:
        return None
    skills=episode_skills(instructions) if skills is None else skills
    skills=[dict(item,path=str(skill_root/item['name']/'SKILL.md') if skill_root is not None
        else item.get('source_path',str(ROOT/item['source']))) for item in skills]
    manual=next(skill for skill in skills if skill['name']==PRIMITIVE_SKILL)
    # Historical v2 templates may still request an inline manual. Current
    # templates only name the native skills; no manual bytes enter the prompt.
    legacy_manual=''
    if 'primitive_manual' in Template(prompts['templates']['episode']).get_identifiers():
        legacy_manual=Path(manual['path']).read_text().split('---',2)[2].lstrip()
    text = render_prompt('episode', prompts=prompts, task=state['task'], session=session,
        task_instructions='' if instructions is None else instructions['text'], primitive_manual=legacy_manual,
        rua_skills=', '.join('$'+item['name'] for item in skills))
    return dict(session_id=session, prompt=text, sha256=hashlib.sha256(text.encode()).hexdigest(),
        primitive_manual=dict(source=manual['source'],source_sha256=manual['sha256'],sha256=manual['sha256']),
        task_instructions=None if instructions is None else {k:v for k,v in instructions.items() if k!='text'},
        rua_skills=skills)


def rollout_prompt(*, state, session, images, previous, instructions=None, prompts=None, viewport=None,
                   state_file=None):
    prompts = load_prompts() if prompts is None else prompts
    if prompt_version(prompts) == 2:
        if state_file is None and 'state_file' in Template(prompts['templates']['decision']).get_identifiers():
            raise ValueError('Decision template requires a public state JSON file')
        current = {k:v for k,v in state.items() if k not in ('task', 'step', 'head_affordance')}
        if 'head_affordance' in state:
            current['head_affordance'] = {k:v for k,v in state['head_affordance'].items()
                if k in ('enabled', 'status', 'step', 'reason', 'pixels')}
        identifier = observation_token(session, state['step'], (previous or {}).get('request_id'))
        result = (previous or {}).get('result') or {}
        execution_status = None if previous is None else {
            key: result[key] for key in ('status', 'ok', 'reached') if key in result}
        return render_prompt('decision', prompts=prompts, observation_id=identifier, step=state['step'],
            state=json.dumps(current, ensure_ascii=False,separators=(',',':')),
            state_file=json.dumps(None if state_file is None else state_file['path'], ensure_ascii=False),
            state_sha256='' if state_file is None else state_file['sha256'],
            previous=json.dumps(execution_status, ensure_ascii=False,separators=(',',':')),
            viewport=json.dumps(viewport, ensure_ascii=False,separators=(',',':')))
    affordance = state.get('head_affordance', {})
    colors = render_prompt('affordance', prompts=prompts, status=affordance.get('status')) if affordance.get('enabled') else ''
    detailed = render_prompt('task_instructions', prompts=prompts, **{
        key: instructions[key] for key in ('source', 'sha256', 'text')}) if instructions is not None else ''
    return render_prompt('decision', prompts=prompts, task=state['task'], task_instructions=detailed,
        session=session, step=state['step'], images=json.dumps(images, ensure_ascii=False),
        state=json.dumps(state, ensure_ascii=False), previous=json.dumps(previous, ensure_ascii=False),
        affordance=colors, motions=', '.join(MOTIONS))
