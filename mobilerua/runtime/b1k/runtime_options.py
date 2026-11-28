"""Recording and step limits for interactive sessions and evaluation runs."""


def policy_environment(environ):
    """屏蔽仿真私有入口，保留显式安装的原生数值依赖。"""
    return {key:value for key,value in environ.items()
        if not key.startswith(('OMNIGIBSON','B1K_')) or key=='B1K_DEPENDENCY_SOURCES'}


def recording_options(config):
    # Old frozen requests recorded both. New interactive defaults are explicit
    # in prepare_run, so old archives keep their original interpretation.
    return (bool(config.get('record_video',True)),
            bool(config.get('record_step_logs',True)))


def native_step_limit(config):
    if config.get('max_steps_unlimited',False):
        if not config.get('human_in_loop',False):
            raise ValueError('Unlimited steps are restricted to interactive sessions')
        # None invokes the evaluator's human-demo timeout fallback. Only the
        # in-memory native configuration gets infinity; JSON retains null.
        return float('inf')
    return config.get('max_steps',18000)
