"""Prepare task and common instructions for a per-episode prompt snapshot."""
from mobilerua.config.b1k.paths import ROOT
import hashlib
from pathlib import Path
import re


SKILL_DIRECTORY = ROOT/'mobilerua/policies/b1k/assets/skills'
PRIMITIVE_SKILL = 'native-primitives'


def operation_skills(directory):
    """Read the editable skill library once when an episode is prepared."""
    import yaml

    directory=Path(directory)
    paths=sorted(directory.glob('*/SKILL.md'),
        key=lambda path:(path.parent.name!='behavior-baseline',path.parent.name))
    skills=[]
    for path in paths:
        data=path.read_bytes();document=data.decode('utf-8')
        match=re.fullmatch(r'---\r?\n(.*?)\r?\n---\r?\n(.*)',document,re.DOTALL)
        if match is None:raise ValueError('Skill requires YAML frontmatter: '+str(path))
        metadata=yaml.safe_load(match[1])
        if (not isinstance(metadata,dict) or metadata.get('name')!=path.parent.name
                or not isinstance(metadata.get('description'),str) or not metadata['description'].strip()
                or not match[2].strip()):
            raise ValueError('Invalid skill name, description or body: '+str(path))
        skills.append(dict(name=metadata['name'],description=metadata['description'],
            source='mobilerua/policies/b1k/assets/skills/'+path.parent.name+'/SKILL.md',
            source_path=str(path.resolve()),
            sha256=hashlib.sha256(data).hexdigest(),text=without_source_section(match[2]).strip()))
    return skills


def episode_skills(instructions):
    """The primitive interface is available even without a task description."""
    skills=list((instructions or {}).get('skills', []))
    if not any(skill['name']==PRIMITIVE_SKILL for skill in skills):
        manual=next(skill for skill in operation_skills(SKILL_DIRECTORY) if skill['name']==PRIMITIVE_SKILL)
        skills.append({key:value for key,value in manual.items() if key!='text'})
    return skills


def without_source_section(text):
    """Omit the provenance heading and its subsections, retaining later peers."""
    kept=[];omitted_level=None
    for line in text.splitlines(keepends=True):
        heading=re.fullmatch(r' {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*',line.rstrip('\r\n'))
        if omitted_level is not None:
            if heading is None or len(heading[1])>omitted_level:continue
            omitted_level=None
        if heading is not None and heading[2].strip()=='来源与适用范围':
            omitted_level=len(heading[1]);continue
        kept.append(line)
    return ''.join(kept)


def task_instructions(task, directory=None):
    if not isinstance(task,str) or not re.fullmatch(r'[A-Za-z0-9_]+',task):
        raise ValueError('Expected a task catalog name')
    default_directory=directory is None
    directory=Path(directory) if directory is not None else ROOT/'mobilerua/envs/b1k/tasks/descriptions'
    matches=sorted(directory.glob('[0-9][0-9][0-9]_'+task+'.md'))
    if not matches:return None
    if len(matches)!=1:raise ValueError('Ambiguous task instruction file: '+task)
    path=matches[0];data=path.read_bytes()
    text=without_source_section(data.decode('utf-8'))
    skills=operation_skills(SKILL_DIRECTORY if default_directory else directory.parent/'skill')
    return dict(task_name=task,source='mobilerua/envs/b1k/tasks/descriptions/'+path.name,
        source_sha256=hashlib.sha256(data).hexdigest(),
        skills=[{key:value for key,value in skill.items() if key!='text'} for skill in skills],
        sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),text=text)


def freeze_skills(instructions, destination):
    """Publish native skill files alongside the NAS observation, not /tmp source."""
    destination=Path(destination)
    for skill in instructions.get('skills',[]):
        source=Path(skill.get('source_path',ROOT/skill['source']))
        raw=source.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=skill['sha256']:
            raise ValueError('Skill source changed before episode freeze: '+skill['name'])
        path=destination/skill['name']/'SKILL.md'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
