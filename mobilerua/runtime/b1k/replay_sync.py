"""Probe-only synchronization of public localization at a physics pause."""
import time

from mobilerua.transport.b1k.files import write_json


def poll(runtime, read):
    p = runtime.policy
    if not p.config.get('primitive_replay_sync'):
        return
    if p.config.get('purpose') != 'infrastructure_probe':
        raise ValueError('Replay synchronization is restricted to infrastructure probes')
    request = read(runtime.root / 'replay_boundary_request.json')
    identifier = request.get('observation_id')
    if not identifier or getattr(runtime, '_replay_sync_done', None) == identifier:
        return
    from mobilerua.commands.b1k.protocol import observation_token
    expected = observation_token(runtime.session, p.t, (runtime.previous or {}).get('request_id'))
    if request.get('session_id') != runtime.session or identifier != expected:
        raise ValueError('Replay boundary belongs to another session or physical pause')
    now = time.monotonic()
    if getattr(runtime, '_replay_sync_identifier', None) != identifier:
        runtime._replay_sync_identifier = identifier
        runtime._replay_sync_started = now
        runtime._replay_sync_signature = None
        runtime._replay_sync_changed = now
    runtime.refresh_completed_localization()
    nav = p.nav
    stream = getattr(nav, '_orb_tracking_stream', None)
    latest = getattr(stream, 'latest', None) or {}
    fusion = getattr(nav, '_dense_fusion', None)
    stats = dict(getattr(fusion, 'stats', {}))
    fresh = stream is None or 0 <= p.t - latest.get('step', -10000) <= stream.tracking_period_steps
    busy = bool(stats.get('busy')) or (fusion is not None and getattr(fusion, '_pending', None) is not None)
    signature = (latest.get('step'), latest.get('finished'), nav.tracking_status,
        getattr(nav, 'map_epoch', 0), stats.get('applied'), stats.get('submitted'), busy)
    if signature != runtime._replay_sync_signature:
        runtime._replay_sync_signature = signature
        runtime._replay_sync_changed = now
    localization_ready = not request.get('require_localization') or nav.tracking_status == 'ok'
    quiescent = fresh and not busy and localization_ready and now - runtime._replay_sync_changed >= .3
    if not quiescent and now - runtime._replay_sync_started < 45.:
        return
    from mobilerua.envs.b1k.primitives.backend import public_state
    context = dict(session_id=runtime.session, step=p.t,
        head_image_id=p.roboharness.image_id,
        base_link_pose=public_state(p, runtime.obs)['base_link_pose'],
        command_odometry=p.roboharness.policy_local_base_pose().tolist(),
        map_epoch=getattr(nav, 'map_epoch', 0), tracking_status=nav.tracking_status,
        coordinate_frame=getattr(nav, 'localization', {}).get('coordinate_frame'))
    response = dict(observation_id=identifier, context=context, quiescent=quiescent,
        elapsed_seconds=now-runtime._replay_sync_started, physics_steps_added=0,
        tracking_step=latest.get('step'), fusion_stats=stats)
    write_json(runtime.root / 'replay_boundary_response.json', response)
    runtime._replay_sync_done = identifier
