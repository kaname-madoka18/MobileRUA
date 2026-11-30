"""公开任务选择与图像坐标单位是跨仓库迁移的接口约束。"""
from pathlib import Path

import yaml

from mobilerua.commands.b1k.protocol import validate_action
from mobilerua.commands.b1k.r1_pro_tools import tool_spec
from mobilerua.config.b1k import selections


def test_task001_budget_seed_and_grasp_coordinate_contract():
    root=Path(__file__).resolve().parents[2]
    profile=yaml.safe_load((root/'configs/b1k/task001-default.yaml').read_text())
    job=selections(profile)[0]
    assert job['task']['name']=='picking_up_trash'
    assert job['seed']==202621050
    assert job['official_max_steps']==7901
    schema,_=tool_spec('plan_grasp_point_filter_rgbd_lite')
    assert schema['properties']['u']['maximum']==1000
    assert schema['properties']['v']['maximum']==1000
    assert validate_action('robo.wait(1)')=='wait'


def test_deployment_example_loads_across_cli_and_reproduce_helpers():
    import importlib.util
    from mobilerua.config.b1k import load

    root = Path(__file__).resolve().parents[2]
    site = root / 'configs/b1k/deployment.example.yaml'
    loaded = load(site)
    assert loaded['purpose'] == 'main_evaluation'
    assert loaded['deployment']['workspace'] == '/opt/mobilerua'

    spec = importlib.util.spec_from_file_location('b1k_reproduce_contract', root / 'scripts/evaluation/b1k/reproduce.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    merged = mod.configuration(site)
    assert 'extends' not in merged
    assert merged['selection']['tasks'] == [1]
    assert merged['deployment']['workspace'] == '/opt/mobilerua'
