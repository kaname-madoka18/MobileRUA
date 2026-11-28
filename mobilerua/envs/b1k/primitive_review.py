"""Optional, paused fine tuning requested by the primitive response's review line."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from mobilerua.transport.b1k.files import write_json
from mobilerua.commands.b1k.protocol import FINE_TUNABLE, action_arguments
from mobilerua.robots.r1_pro.base_frame import map_from_base
from mobilerua.envs.b1k.recording.image_encoding import write_png

REVIEWED = FINE_TUNABLE


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def terminal_proprio(command, measured):
    from mobilerua.planning.b1k.curobo_robot import ARM_JOINTS, TRUNK_JOINTS
    q = np.asarray(measured, float).copy()
    values = dict(zip(command['curobo_joint_names'], command['curobo_trajectory'][-1]))
    for names, indices in ((TRUNK_JOINTS, range(57,61)),
                           (ARM_JOINTS['left'], range(3,11)), (ARM_JOINTS['right'], range(30,38))):
        for name, index in zip(names, indices):
            if name in values: q[index] = values[name]
    return q


def reset_playback(command):
    for key in ('curobo_cursor', 'curobo_clock_step', 'curobo_trajectory_done',
                'curobo_interval_start', 'curobo_interval_advance',
                'curobo_body_sample', '_native_settling', '_position_settling'):
        command.pop(key, None)


def prepare(runtime, obs, job):
    from mobilerua.perception.b1k.fine_tune_views import back_project_current, navigation_cloud, gripper_ghosts, navigation_ghosts, joint_values, render_views
    from mobilerua.robots.r1_pro.cartesian_waypoints import control_frame, measured_waypoint, sample_native_waypoints
    from mobilerua.planning.navigation.review_waypoints import sample_route
    from mobilerua.planning.navigation.common.navigation_reference import shift_pose, navigation_pose
    began = time.perf_counter(); timings = {}
    p = runtime.policy; q = np.asarray(obs['proprio'], float)
    identity = dict(session_id=runtime.session, request_id=job['request_id'],
        observed_step=p.t, map_epoch=int(p.nav.map_epoch), name=job['name'], args=job['args'],
        review_round=job.get('review_round', 0), mode='optional_fine_tuning')
    folder = runtime.root / 'reviews' / digest(identity); folder.mkdir(parents=True, exist_ok=True)
    metadata = dict(identity, review_id=folder.name, status='pending', physics_steps_during_review=0,
        state=runtime.state, coordinates='map metres; navigation yaw radians; EEF waypoint wxyz quaternion; primitive RPY degrees; control frame frozen at request',
        images={}, image_sha256={}, component_images={}, component_image_sha256={})
    tf = map_from_base(p.nav, obs)
    started = time.perf_counter()
    if job['name'] in ('move_to', 'move_delta', 'move_waypoints'):
        arm = job['args']['arm']; fingertip = bool(job['args'].get('fingertip'))
        from mobilerua.planning.b1k.review import ensure_plan, planning_summary, requested_poses, poses_from_curve
        planned=ensure_plan(runtime,obs,job)
        command=p.current
        candidate=job.get('_review_candidate')
        if job['name']=='move_waypoints':
            waypoints=np.asarray(job['waypoints_map'])
            proposal_source='agent_action_chunk'
        elif planned['status']!='planned' or candidate is None:
            waypoints=requested_poses(p,obs,job)
            proposal_source='requested_path_after_planning_failure'
        else:
            poses=poses_from_curve(p,obs,candidate,arm,fingertip)
            waypoints=sample_native_waypoints(poses)
            reset_playback(command)
            proposal_source='native_trajectory'
        timings['execution_plan_seconds'] = time.perf_counter()-started
        name = job['args'].get('frame', 'map')
        frame_tf=control_frame(p.kin,q,tf,arm,fingertip,name)
        frame = dict(name=name, frozen_at_step=p.t, map_from_frame=frame_tf.tolist())
        points, colors, background = back_project_current(p.kin, obs, tf)
        ghosts,labels,model=gripper_ghosts(p.kin,q,tf,waypoints,arm,fingertip)
        comparison=None
        if candidate is not None and planned['status']!='planned':
            poses=poses_from_curve(p,obs,candidate,arm,fingertip)
            indices=[0];distance=0.
            for index in range(1,len(poses)):
                delta=float(np.linalg.norm(poses[index,:3]-poses[index-1,:3]))
                if distance+delta>.30 and index-1>indices[-1]:
                    indices.append(index-1);distance=0.
                distance+=delta
            if indices[-1]!=len(poses)-1:indices.append(len(poses)-1)
            rejected,rejected_labels,_=gripper_ghosts(p.kin,q,tf,poses[indices],arm,fingertip)
            def tint(meshes,color):return [(v,f,np.asarray(color,float))for v,f,_ in meshes]
            ghosts=[(tint(meshes,(25,150,85)),.35)for meshes,_ in ghosts]
            comparison=dict(curve=poses[:,:3],
                ghosts=[(tint(meshes,(230,88,30)),.40)for meshes,_ in rejected],
                labels=[(point,'C'+str(index))for (point,_),index in zip(rejected_labels,indices)])
            metadata['candidate_waypoints_map']=poses[indices].tolist()
        title=arm.upper()+' EEF trajectory'
        if planned['status']!='planned':title+=' | PLAN FAILED - REFINE OR REJECT'
        image, panels, layout, rendering = render_views(points, colors, ghosts,
            frame=frame, distance=.30, title=title, labels=labels,
            obs=obs,head_camera_map=tf@p.kin.camera_fk('head',q[57:61]),comparison=comparison)
        metadata['planning']=planning_summary(job)
        if candidate is not None:
            artifact=folder/'native_candidate.json'
            write_json(artifact,candidate)
            metadata.update(candidate_artifact=str(artifact),
                candidate_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
        metadata.update(preview_type='eef_trajectory_waypoint_review', proposal_source=proposal_source,
            whole_body=bool(command.get('whole_body',False)),
            waypoints_map=waypoints.tolist(),waypoint_spacing_m=.30,
            waypoint_format='[map_x,map_y,map_z,qw,qx,qy,qz]; quaternion is EEF orientation, wxyz',
            ignore_collisions=bool(job['args'].get('ignore_collisions',False)),
            waypoint_command='robo.move_waypoints(waypoints_map,arm=...,frame="map",fingertip=...,whole_body=...,ignore_collisions=...,max_steps=...)',
            start_control_point_map=measured_waypoint(p.kin,q,tf,arm,fingertip)[:3].tolist(),
            target_tool='distal_finger_pad' if fingertip else 'root_near_tcp',
            orientation_free=bool(command.get('orientation_free')), native_plan_reused=False,
            trajectory_sha256=digest(command.get('curobo_trajectory',waypoints.tolist())),
            roll_normalization=job.get('roll_normalization'), target_constraints=job.get('target_constraints'))
    else:
        from mobilerua.planning.navigation.common.curobo_route_planner import plan_route
        from mobilerua.planning.b1k.curobo_robot import body_vector
        if job.get('_navigation_planning_failure'):
            reply=job['_navigation_planning_failure']
            waypoints=(np.asarray(job['waypoints_map'])if job['name']=='navigate_waypoints'else
                sample_route([navigation_pose(p.nav),np.r_[job['requested_xy'],
                    p.nav.navigation_pose[2]if job['goal_yaw']is None else job['goal_yaw']]]))
        elif job['name'] == 'navigate_waypoints':
            waypoints = np.asarray(job['waypoints_map'])
            reply = dict(status='provided', source='agent_waypoints')
        else:
            p.nav.curobo_client.sync(p.nav)
            yaw = p.nav.navigation_pose[2] if job['goal_yaw'] is None else job['goal_yaw']
            target = shift_pose(np.r_[job['requested_xy'], yaw], -p.nav.reference_offset_xy)
            body = body_vector(q)
            reply = plan_route(p.nav.curobo_client, dict(proprio=q.tolist(), pose=p.nav.pose.tolist(),
                goal_pose=target.tolist(), torso_target=body[:4].tolist(), arms_target=body[4:].tolist(),
                collision_cost_only=True,include_review_candidate=True))
            if reply['status']=='planned':
                waypoints = sample_route(shift_pose(np.asarray(reply['poses']), p.nav.reference_offset_xy))
            else:
                # Display the request when no curve exists, without presenting
                # that straight intent as a successful native route.
                waypoints=sample_route([navigation_pose(p.nav),np.r_[job['requested_xy'],yaw]])
        timings['execution_plan_seconds'] = time.perf_counter()-started
        torso = tf @ p.kin.fk('torso_link4', joint_values(q))
        yaw = float(p.nav.navigation_pose[2]); c, s = np.cos(yaw), np.sin(yaw)
        frame_tf = np.eye(4); frame_tf[:3, :3] = [[c,-s,0],[s,c,0],[0,0,1]]
        frame_tf[:3, 3] = torso[:3, 3]
        frame = dict(name='robot_heading_at_torso', frozen_at_step=p.t, map_from_frame=frame_tf.tolist(),
            waypoint_coordinates='map footprint_center [x,y,yaw]; yaw radians')
        points, colors, background = navigation_cloud(p.nav)
        ghosts, labels, model = navigation_ghosts(p.kin, q, p.nav, obs, waypoints)
        candidate=reply.get('review_candidate');comparison=None
        accept_available=reply['status']in('planned','provided')
        accepted_route=waypoints
        if candidate is not None:
            values=np.asarray(candidate['trajectory'])
            names=candidate['joint_names']
            route=values[:,[names.index(n)for n in ('navigation_x','navigation_y','navigation_yaw')]]
            accepted_route=sample_route(shift_pose(route,p.nav.reference_offset_xy))
            candidate_ghosts,candidate_labels,_=navigation_ghosts(p.kin,q,p.nav,obs,accepted_route)
            def tint(meshes,color):return [(v,f,np.asarray(color,float))for v,f,_ in meshes]
            ghosts=[(tint(meshes,(25,150,85)),.35)for meshes,_ in ghosts]
            comparison=dict(curve=[point for point,_ in candidate_labels],
                ghosts=[(tint(meshes,(230,88,30)),.35)for meshes,_ in candidate_ghosts],
                labels=[(point,'C'+str(i))for i,(point,_)in enumerate(candidate_labels)])
            accept_available=bool(candidate['execution_eligible'])
            metadata['candidate_waypoints_map']=accepted_route.tolist()
        job['_review_nav_waypoints']=accepted_route.tolist()
        job['_review_nav_candidate_id']=digest(dict(route=accepted_route.tolist(),
            request_id=job['request_id'],step=p.t,map_epoch=int(p.nav.map_epoch)))
        metadata['planning']=dict(status=reply['status'],reason=reply.get('reason'),
            candidate_available=candidate is not None or accept_available,accept_available=accept_available,
            candidate_id=job['_review_nav_candidate_id'],
            acceptance_override='pose_and_path_only',
            native_validation=None if candidate is None else candidate.get('native_validation'))
        image, panels, layout, rendering = render_views(points, colors, ghosts,
            frame=frame, distance=1.5,
            title='Navigation trajectory'+(' | PLAN FAILED - REFINE OR REJECT'if reply['status']not in('planned','provided')else''),
            labels=labels,navigation=True,
            obs=obs,head_camera_map=tf@p.kin.camera_fk('head',q[57:61]),comparison=comparison)
        metadata.update(preview_type='navigation_mapping_urdf_triview', waypoints_map=waypoints.tolist(),
            waypoint_spacing_m=.6, waypoint_pose_reference='footprint_center',
            waypoint_command='robo.navigate_waypoints(waypoints_map, max_steps=...)',
            route_contract='Ordered action chunk; native closed-loop control; collision cost only, no collision veto',
            native_route={k:v for k,v in reply.items() if k not in ('poses','body_postures','review_candidate')})
    metadata.update(background=background, rendering=dict(rendering, **model), image_layout=layout,
        control_frame=frame, state=dict(runtime.state, image_layout=layout))
    metadata['head_projection']={key:rendering['cameras']['head_projection'][key] for key in
        ('visible_waypoint_indices','outside_image_waypoint_indices','behind_camera_waypoint_indices','all_waypoints_in_image')}
    cloud_path=folder/'background.npz'
    np.savez_compressed(cloud_path,points_map=np.asarray(points,np.float32),colors_rgb=colors,
        map_from_control_frame=np.asarray(frame['map_from_frame']),observed_step=p.t,map_epoch=p.nav.map_epoch)
    metadata.update(background_artifact=str(cloud_path),
        background_sha256=hashlib.sha256(cloud_path.read_bytes()).hexdigest())
    for role, panel in panels.items():
        path = folder / (role+'.png'); metadata['component_images'][role] = str(path)
        metadata['component_image_sha256'][role] = write_png(path, panel, timings=timings)
    path = folder/'observation_grid.png'
    metadata['images']['observation_grid'] = str(path)
    metadata['image_sha256']['observation_grid'] = write_png(path, image, timings=timings)
    metadata['preparation_timing'] = dict(timings, total_seconds=time.perf_counter()-began)
    write_json(folder/'preview.json', metadata); write_json(runtime.root/'review.json', metadata)
    return metadata


def validate_decision(decision, preview):
    for key in ('review_id', 'session_id', 'request_id', 'observed_step', 'map_epoch'):
        if decision.get(key) != preview[key]:
            raise ValueError('Fine-tuning response does not match '+key)
    if decision.get('reject') is True:
        return None
    if decision.get('accept_current') is True and decision.get('code')=='accept':
        return dict(accept_current=True)
    parsed = action_arguments(decision.get('code'))
    allowed = ('move_waypoints',) if preview['name'] in ('move_to', 'move_delta', 'move_waypoints') else ('navigate_waypoints',)
    if parsed['name'] not in allowed:
        raise ValueError('Return a refined EEF primitive or explicit navigation waypoints for this preview')
    if (preview['name'] in ('move_to','move_delta') or preview.get('whole_body') is False) and parsed['args'].get('whole_body'):
        raise ValueError('EEF refinement retains single-arm control; use whole_body=False')
    return parsed
