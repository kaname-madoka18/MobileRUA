"""Public B100 task names and stable IDs, without episode or scene state."""
from __future__ import annotations

import json
from functools import lru_cache

from mobilerua.config.b1k.paths import repo_path


CATALOG_PATH = repo_path('configs/b1k/task_catalog.json')


@lru_cache(maxsize=1)
def task_descriptions():
    """Read complete public instructions verbatim from the dataset task metadata."""
    source=repo_path('mobilerua/envs/b1k/assets/tasks/tasks.jsonl')
    result={}
    for line in source.read_text().splitlines():
        if not line.strip():continue
        record=json.loads(line);name=record['task_name'];description=record['task']
        if name in result or not isinstance(description,str) or not description.strip():
            raise ValueError('Invalid or duplicate task description: '+str(name))
        result[name]=description
    return result


def task_description(name):
    try:return task_descriptions()[name]
    except KeyError as error:raise ValueError('Full task description is missing: '+str(name)) from error


def task_catalog():
    """Return the official 100 tasks; IDs 0..9 retain the legacy assignments."""
    tasks = json.loads(CATALOG_PATH.read_text())['tasks']
    if len(tasks) != 100 or {task['official_id'] for task in tasks} != set(range(100)):
        raise ValueError('Task catalog must contain all 100 official task IDs')
    if len({task['name'] for task in tasks}) != 100 or len({task['id'] for task in tasks}) != 100:
        raise ValueError('Task catalog names and IDs must be unique')
    if any(task['id'] != task['official_id'] for task in tasks):
        raise ValueError('Task catalog must preserve the official/legacy ID assignments')
    return sorted(tasks, key=lambda task: task['official_id'])


def task_by_name(name):
    """Select one exact official name, rejecting empty or approximate names."""
    if not isinstance(name, str) or not name:
        raise ValueError('An exact official task name is required')
    for task in task_catalog():
        if task['name'] == name:
            return task
    raise ValueError('Unknown official task name: ' + name)
