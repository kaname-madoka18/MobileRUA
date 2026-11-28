"""Describe repeated waits using only acknowledged actions from this episode."""
import ast
import json

from mobilerua.transport.rab.files import write_json


def waiting_feedback(session):
    if not (session.run / 'wait_feedback.enabled').exists():
        return None
    path = session.run / 'wait_feedback.json'
    count = session.state['primitive_count']
    step = session.observation['step']
    history = json.loads(path.read_text()) if path.exists() else dict(
        last_count=count, last_step=step, consecutive_waits=0,
        consecutive_short_waits=0, wait_steps=0)
    if history['last_count'] != count:
        previous = session.state.get('previous_primitive') or {}
        code, result = previous.get('code', ''), previous.get('result', {})
        try:
            call = ast.parse(code).body[0].value
            is_wait = (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                       and call.func.attr == 'wait' and result.get('status') == 'waited'
                       and result.get('ok') is True)
        except (SyntaxError, IndexError):
            is_wait = False
        steps = step - history['last_step']
        if is_wait and count == history['last_count'] + 1 and steps > 0:
            history['consecutive_waits'] += 1
            history['wait_steps'] += steps
            history['consecutive_short_waits'] = (
                history['consecutive_short_waits'] + 1 if steps <= 4 else 0)
        else:
            history.update(consecutive_waits=0, consecutive_short_waits=0, wait_steps=0)
        history.update(last_count=count, last_step=step)
    write_json(path, history)
    if history['consecutive_short_waits'] < 3 and history['consecutive_waits'] < 6:
        return None
    return dict(
        consecutive_waits=history['consecutive_waits'],
        consecutive_short_waits=history['consecutive_short_waits'],
        elapsed_simulation_s=history['wait_steps'] / 20.,
        wait_seconds_range=dict(minimum_exclusive=0., maximum_inclusive=30.),
        guidance=('连续等待只维持当前关节目标。每次 0.05 秒仅推进一个控制步，并重新请求模型。'
                  '结合当前图像确认等待目的：若需要物理稳定，可显式选择 1–5 秒等合适间隔后再观察；'
                  '若目标位置、夹持或动作误差没有改善，应重新预览并选择动作。'
                  '等待时长由你明确指定，宿主按原值执行；全部原有动作仍可调用。'))
