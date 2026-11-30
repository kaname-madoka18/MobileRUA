"""冻结策略子进程仍能定位原生依赖，且不继承仿真私有入口。"""
from mobilerua.runtime.b1k.runtime_options import policy_environment


def test_native_dependency_binding_survives_policy_isolation():
    values={'B1K_DEPENDENCY_SOURCES':'{"vendor/curobo":"/native/curobo"}',
            'B1K_GPU':'3','B1K_SIMULATOR_ROOT':'/private/simulator',
            'OMNIGIBSON_DATA_PATH':'/private/datasets',
            'TRITON_LIBCUDA_PATH':'/owned/cache/cuda-driver','PATH':'/bin'}
    actual=policy_environment(values)
    assert actual=={key:values[key] for key in ('B1K_DEPENDENCY_SOURCES','TRITON_LIBCUDA_PATH','PATH')}
    assert values['B1K_GPU']=='3'


def test_primitive_agent_mailbox_flags_pass_legacy_mode_guard(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    import mobilerua.envs.b1k.control.controller as controller_mod
    import mobilerua.envs.b1k.control.policy as policy_mod
    from mobilerua.robots.r1_pro.kinematics import URDFKinematics
    from mobilerua.robots.r1_pro.paths import robot_urdf

    if not Path(robot_urdf()).is_file():
        pytest.skip('External R1 Pro asset bundle not bound; run mobilerua.robots.r1_pro.asset_cache bind')

    monkeypatch.setattr(controller_mod.Policy, 'reset', lambda self: None)
    monkeypatch.setattr(policy_mod, 'SemanticMap', lambda *args, **kwargs: None)
    kin = URDFKinematics(robot_urdf())

    stub = policy_mod.Policy.__new__(policy_mod.Policy)
    stub.config = {'primitive_agent': True, 'human_in_loop': True, 'subagent_rollout': True}
    stub.kin = kin
    stub.nav = SimpleNamespace(voxels=None)
    stub.close_images = lambda: None
    stub.reset()
    assert stub.human is None and stub.rollout_control is None

    legacy_stub = policy_mod.Policy.__new__(policy_mod.Policy)
    legacy_stub.config = {'primitive_agent': False, 'human_in_loop': True, 'subagent_rollout': False}
    legacy_stub.kin = kin
    legacy_stub.nav = SimpleNamespace(voxels=None)
    legacy_stub.close_images = lambda: None
    with pytest.raises(ValueError, match='Legacy human_in_loop'):
        legacy_stub.reset()
