"""迁移目录后仍向回合提供完整的原生 skill 集合。"""
import hashlib
from pathlib import Path

from mobilerua.envs.b1k.tasks.instructions import task_instructions,freeze_skills


def test_task_instructions_load_and_freeze_all_relocated_skills(tmp_path):
    instructions=task_instructions('picking_up_trash')
    assert {s['name'] for s in instructions['skills']} == {
        'behavior-baseline','native-primitives','open-doors-and-drawers',
        'pick-up-object','place-object-in-container'}
    freeze_skills(instructions,tmp_path/'skills')
    for skill in instructions['skills']:
        source=Path(skill['source_path'])
        actual=tmp_path/'skills'/skill['name']/'SKILL.md'
        assert source.read_bytes()==actual.read_bytes()
        assert hashlib.sha256(actual.read_bytes()).hexdigest()==skill['sha256']
