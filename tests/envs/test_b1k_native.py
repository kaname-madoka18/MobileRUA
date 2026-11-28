"""测试新增原生动作边界的转发语义，不以替身代替物理验收。"""
from types import SimpleNamespace

import numpy as np
import pytest

from mobilerua.core.interfaces import BaseEnv
from mobilerua.core.registry import create_environment


def test_native_call_identity_and_accounting():
    result = object()
    calls = []
    native = SimpleNamespace(
        reset=lambda *a, **k: (calls.append(('reset', a, k)) or result),
        step=lambda *a, **k: (calls.append(('step', a, k)) or result),
        close=lambda: calls.append(('close',)),
    )
    env = create_environment('b1k', native_env=native)
    assert isinstance(env, BaseEnv)
    action = np.zeros(27, dtype=np.float32)
    assert env.step(action, n_render_iterations=1) is result
    assert calls[-1][1][0] is action
    assert calls[-1][2] == {'n_render_iterations': 1}
    assert env.applied_steps == 1
    assert env.reset(seed=7) is result
    assert calls[-1] == ('reset', (), {'seed': 7})
    assert env.applied_steps == 0
    env.close()
    assert calls[-1] == ('close',)


@pytest.mark.parametrize('action', [None, [0]*26, [0]*28, np.zeros((1,27)), np.zeros((27,1))])
def test_invalid_shape_never_reaches_native_environment(action):
    env = create_environment('b1k', native_env=object())
    with pytest.raises(ValueError, match='27-value'):
        env.step(action)
    assert env.applied_steps == 0


def test_failed_native_step_is_not_acknowledged():
    def fail(*args, **kwargs):
        raise RuntimeError('native failure')
    env = create_environment('b1k', native_env=SimpleNamespace(step=fail))
    with pytest.raises(RuntimeError, match='native failure'):
        env.step([0]*27)
    assert env.applied_steps == 0
