"""Prepare a legacy evaluation or an official B100 interactive task."""
from mobilerua.config.b1k.paths import ROOT
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid

from mobilerua.transport.b1k.files import write_json
from mobilerua.runtime.b1k.timing import validate_clocks

def goal_text(task, *, source_root=None):
    from mobilerua.config.b1k.paths import ROOT as resource_root
    source_root = resource_root if source_root is None else Path(source_root)
    from mobilerua.envs.b1k.tasks.bddl import sections
    definitions = source_root / 'mobilerua/envs/b1k/assets/tasks/activity_definitions'
    data = sections(definitions / task / 'problem0.bddl')
    if not data.get(':goal'):
        raise ValueError('Official BDDL task has no goal: ' + task)
    # Expose task goal predicates, never initial scene state or simulator object positions.
    return {'task': task, 'official_goal_predicates': data.get(':goal'),
            'instruction': 'Complete the original BEHAVIOR task: ' + task.replace('_', ' ')}


def select_tasks(task_ids=None, task_name=None, *, human_in_loop=False):
    from mobilerua.envs.b1k.tasks.task_catalog import task_by_name, task_catalog
    if task_name is not None:
        if not human_in_loop:
            raise ValueError('--task-name requires --human-in-loop')
        if task_ids is not None:
            raise ValueError('--task-name and --task-ids are mutually exclusive')
        return [task_by_name(task_name)]
    text = '0' if task_ids is None else task_ids
    try:
        values = text.split(',')
        if any(not value.strip() for value in values):
            raise ValueError('empty task ID')
        ids = {int(value) for value in values}
    except (ValueError, AttributeError) as error:
        raise ValueError('--task-ids requires a nonempty comma-separated list of task IDs') from error
    catalog = task_catalog()
    available = {task['id'] for task in catalog}
    if not ids or ids - available:
        raise ValueError('Unknown task IDs: ' + ','.join(map(str, sorted(ids - available))))
    selected = [dict(task) for task in catalog if task['id'] in ids]
    if not selected:
        raise ValueError('Task selection must not be empty')
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--primitive-agent',action='store_true',help='Sandboxed Python cells over physical R1Pro primitives; all GT operations disabled')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--navigation-unknown-policy', choices=('strict','known_occupied_only'), default='known_occupied_only')
    parser.add_argument('--navigation-scheduling', choices=('async', 'sync'), default='async')
    parser.add_argument('--navigation-geometry-source', choices=('vggt','gt_depth'), default='gt_depth')
    parser.add_argument('--voxel-resolution-m',type=float,nargs=3,metavar=('X','Y','Z'),default=(.05,.05,.05))
    parser.add_argument('--voxel-fusion-backend',choices=('numpy','torch','curobo'),
        help='Defaults to GPU-validated cuRobo Mapper with native motion, otherwise the existing fusion backend')
    parser.add_argument('--localization-backend',choices=('vggt','orbslam3_rgbd'),default='vggt')
    parser.add_argument('--orbslam3-manifest',type=Path,default=ROOT/'../runtimes/orbslam3/manifest.json')
    parser.add_argument('--base-velocity-source',choices=('reported_proprio','control_interval_position_difference'),default='control_interval_position_difference')
    parser.add_argument('--base-yaw-rate-source',choices=('base_qvel','body_angular_velocity','physics_interval_angular_velocity'),default='physics_interval_angular_velocity')
    parser.add_argument('--base-velocity-diagnostics',action='store_true')
    parser.add_argument('--velocity-geometry-probe',action='store_true')
    parser.add_argument('--three-dimensional-clearance-enabled', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--torso-height-rule', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--navigation-tracker', choices=('stable_holonomic', 'legacy'), default='stable_holonomic')
    parser.add_argument('--navigation-heading-mode', choices=('auto','forward','reverse','keep_heading'), default='auto')
    parser.add_argument('--self-mask-backend', choices=('egl', 'numba'), default='egl',
                        help='Public URDF self-depth renderer; EGL GPU by default')
    task_selection = parser.add_mutually_exclusive_group()
    task_selection.add_argument('--task-ids', help='Comma-separated legacy IDs 0..9; default 0')
    task_selection.add_argument('--task-name', help='Exact official B100 task name; interactive sessions only')
    parser.add_argument('--agent-transport', choices=('responses_api',), default='responses_api')
    parser.add_argument('--model-update-hz', type=float, default=2.0)
    parser.add_argument('--controller-hz', type=float, help='Decision rate in simulation time; human default 6 Hz')
    parser.add_argument('--render-hz',type=float,help='Camera rendering rate; primitive runs follow the controller')
    parser.add_argument('--orbslam3-tracking-hz',type=float,help='ORB capture rate; primitive runs follow the controller')
    parser.add_argument('--grounding', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--broker-result-port', type=int, default=19876)
    parser.add_argument('--human-in-loop', action='store_true')
    parser.add_argument('--subagent-rollout',action='store_true',
                        help='File-only subagent control, saved videos, pause simulation while waiting')
    parser.add_argument('--gt-grasp',action=argparse.BooleanOptionalAction,default=None,
                        help='Enable GT pixel manipulation tools (default enabled for human-in-loop)')
    parser.add_argument('--gt-grasp-port',type=int,default=19882)
    parser.add_argument('--record-video',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--record-step-logs',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--record-public-joint-trace',action='store_true',
        help='Record public proprioception at every native 30Hz control step for motion diagnostics')
    parser.add_argument('--record-map-snapshots',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--record-rgbd-archives',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--record-self-mask-archives',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--human-live-preview',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--human-server-port', type=int, default=19877)
    parser.add_argument('--agent-model', default='gpt-6.2-sol')
    parser.add_argument('--agent-effort', choices=('low','medium','high'), default=None)
    parser.add_argument('--agent-api-base-url', default=None)
    parser.add_argument('--navigation-projection', choices=('base_only','legacy_full_height','height_circles'))
    parser.add_argument('--navigation-postprocess-backend', choices=('torch','numpy'),
        help='Height-circle postprocessing; defaults to CUDA with the Torch fusion backend')
    parser.add_argument('--navigation-planner-backend',choices=('cuda','python','curobo_motion_planner'),
        help='Native base MotionPlanner when validated cuRobo is installed, otherwise GPU grid paths')
    parser.add_argument('--motion-backend',choices=('legacy','curobo'),
        help='Defaults to cuRobo for ORB interactive runs when its GPU-validated deployment is installed')
    parser.add_argument('--curobo-manifest',type=Path,default=ROOT/'configs/b1k/planner/manifest.json')
    parser.add_argument('--exclude-controller-wait-from-budget',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--task-budget-seconds', type=int, default=3600)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--max-steps', type=int,help='Evaluation default 18000; interactive default unlimited (0)')
    parser.add_argument('--instances', default='0,1,2', help='Public-test instance indices, cycled over episodes')
    parser.add_argument('--purpose', choices=('main_evaluation', 'operation_verification', 'infrastructure_probe', 'human_in_loop'), default='main_evaluation')
    parser.add_argument('--navigation-validation-only', action='store_true')
    parser.add_argument('--cache-root', type=Path, default=ROOT / 'cache/renderer')
    args = parser.parse_args()
    if args.primitive_agent:
        args.subagent_rollout=True
        if args.gt_grasp is True:raise ValueError('Primitive agent forbids GT operations')
        args.gt_grasp=False
    if args.subagent_rollout and args.human_in_loop:
        raise ValueError('Choose browser control or standalone subagent rollout')
    standalone=args.subagent_rollout
    args.human_in_loop=bool(args.human_in_loop or standalone)
    if standalone and (args.grounding or args.localization_backend!='orbslam3_rgbd'):
        raise ValueError('Server-free subagent rollout requires ORB RGB-D and GroundingPI disabled')
    if args.agent_effort is None:args.agent_effort='medium'
    tasks = select_tasks(args.task_ids, args.task_name, human_in_loop=args.human_in_loop)
    from mobilerua.envs.b1k.tasks.task_catalog import task_description
    descriptions={task['name']:task_description(task['name']) for task in tasks}
    from mobilerua.perception.mapping.common.voxel_map import voxel_dimensions
    voxel_resolution=voxel_dimensions(args.voxel_resolution_m).tolist()
    if args.human_in_loop and not standalone:
        args.purpose = 'human_in_loop'
    record_video=args.record_video if args.record_video is not None else (standalone or not args.human_in_loop)
    record_step_logs=args.record_step_logs if args.record_step_logs is not None else (standalone or not args.human_in_loop)
    if standalone and not record_video:raise ValueError('Subagent rollout requires saved video')
    archive_options={name:getattr(args,name) if getattr(args,name) is not None else not args.human_in_loop
                     for name in ('record_map_snapshots','record_rgbd_archives','record_self_mask_archives')}
    max_steps=args.max_steps if args.max_steps is not None else (0 if args.human_in_loop and not standalone else 18000)
    if max_steps<0 or (max_steps==0 and not args.human_in_loop):
        raise ValueError('Step limit must be positive; 0 is unlimited for interactive sessions only')
    controller_hz=args.controller_hz if args.controller_hz is not None else (6. if args.human_in_loop else 30.)
    from mobilerua.runtime.b1k.timing import period_steps, render_period_steps
    controller_period=period_steps(controller_hz)
    render_hz=args.render_hz if args.render_hz is not None else (controller_hz if args.primitive_agent else 30.)
    tracking_hz=(args.orbslam3_tracking_hz if args.orbslam3_tracking_hz is not None else
        controller_hz if args.primitive_agent else 10.)
    render_period_steps(dict(render_hz=render_hz,controller_update_hz=controller_hz,
        localization_backend=args.localization_backend,controller_async=controller_period>1,
        orbslam3_tracking_hz=tracking_hz))
    if args.gt_grasp is None:args.gt_grasp=args.human_in_loop and controller_period>1
    if args.gt_grasp and (not args.human_in_loop or controller_period<=1):
        raise ValueError('--gt-grasp requires human-in-loop asynchronous control')
    if controller_period>1 and not args.human_in_loop:
        raise ValueError('Decimated asynchronous controller currently requires human-in-loop mode')
    if controller_period>1 and args.three_dimensional_clearance_enabled:
        raise ValueError('Async action holding currently requires the existing no-3D mode')
    if args.purpose == 'human_in_loop' and not args.human_in_loop:
        raise ValueError('human_in_loop purpose requires --human-in-loop')
    if args.velocity_geometry_probe and (args.purpose!='infrastructure_probe' or [task['id'] for task in tasks]!=[0]):
        raise ValueError('Velocity geometry calibration requires infrastructure_probe and task 0 only')
    if args.navigation_geometry_source=='gt_depth' and args.navigation_scheduling!='async':
        raise ValueError('Sensor depth mapping requires async capture freezing')
    orb=args.localization_backend=='orbslam3_rgbd'
    if orb and args.navigation_geometry_source!='gt_depth':
        raise ValueError('ORB-SLAM3 RGB-D requires paired sensor RGB-D and camera intrinsics')
    orb_manifest=None
    if orb:
        from mobilerua.perception.localization.b1k.orbslam3_deployment import load_deployment
        orb_manifest=load_deployment(args.orbslam3_manifest)
    if args.navigation_validation_only and args.purpose!='infrastructure_probe':
        raise ValueError('Navigation-only validation is restricted to an infrastructure probe')
    args.navigation_projection = args.navigation_projection or ('legacy_full_height' if args.three_dimensional_clearance_enabled else 'height_circles')
    if args.navigation_projection=='height_circles':
        if args.three_dimensional_clearance_enabled:raise ValueError('Height-circle navigation replaces legacy 3D sweep checks')
        if any(abs(x-.05)>1e-8 for x in voxel_resolution):raise ValueError('Height-circle navigation requires 5cm XYZ voxels')
    periods=validate_clocks({'vggt_update_hz': args.model_update_hz,
                     'grounding_update_hz': args.model_update_hz,
                     'semantic_update_hz': args.model_update_hz, 'video_fps': 30})
    if periods['semantic']%controller_period:
        raise ValueError('Controller cadence must align with the requested mapping cadence')
    grounding_config={'base_urls':[]}
    vggt_config={'base_urls':[]} if orb else json.loads((ROOT/'deployment/vggt_endpoints.json').read_text())
    if args.agent_transport=='responses_api' and ((args.grounding and len(grounding_config['base_urls'])!=1) or (not orb and len(vggt_config['base_urls'])!=1)):
        raise ValueError('Activate the user-requested single-PPU GroundingPI and VGGT services first')
    if args.navigation_projection=='base_only' and args.three_dimensional_clearance_enabled:
        raise ValueError('Base-only projection requires the explicit no-3D mode')
    instances = [int(value) for value in args.instances.split(',')]
    if not instances or any(value not in (0, 1, 2) for value in instances):
        raise ValueError('Public-test instance indices must be 0, 1, or 2')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run = (args.run or ROOT / 'runs' / ('b1k_harness_v5_' + stamp)).resolve()
    run.mkdir(parents=True, exist_ok=False)
    categories = {
        'turning_on_radio': ['radio', 'table', 'chair', 'door'],
        'picking_up_trash': ['soda can', 'trash can', 'table', 'door'],
        'putting_away_Halloween_decorations': ['pumpkin', 'candle', 'cauldron', 'cabinet', 'table', 'door handle'],
        'cleaning_up_plates_and_food': ['plate', 'bowl', 'refrigerator', 'sink', 'door handle'],
        'can_meat': ['sausage', 'jar', 'cabinet', 'table', 'door handle'],
        'setting_mousetraps': ['mousetrap', 'sink', 'cabinet', 'door'],
        'hiding_Easter_eggs': ['egg', 'tree', 'table', 'door'],
        'picking_up_toys': ['board game box', 'jigsaw puzzle', 'tennis ball', 'toy box', 'table'],
        'rearranging_kitchen_furniture': ['toaster', 'food processor', 'french press', 'cabinet', 'door handle'],
        'putting_up_Christmas_decorations_inside': ['gift box', 'christmas tree', 'candle', 'candy cane', 'wreath', 'sofa', 'table'],
    }
    for task in tasks:
        categories.setdefault(task['name'], [])
    fusion_backend=('torch' if args.localization_backend=='orbslam3_rgbd'
        and args.navigation_scheduling=='async' and controller_period>1 and not args.grounding else 'numpy')
    if args.voxel_fusion_backend is not None:fusion_backend=args.voxel_fusion_backend
    postprocess_backend=args.navigation_postprocess_backend or (
        'torch' if args.navigation_projection=='height_circles' and fusion_backend in ('torch','curobo') else 'numpy')
    if postprocess_backend=='torch' and (fusion_backend not in ('torch','curobo') or args.navigation_projection!='height_circles'):
        raise ValueError('GPU navigation postprocessing requires height circles with CUDA voxel fusion')
    planner_backend=args.navigation_planner_backend or ('cuda' if postprocess_backend=='torch' else 'python')
    if planner_backend=='cuda' and postprocess_backend!='torch':
        raise ValueError('CUDA planning requires GPU height-circle postprocessing')
    config = {'created_at': datetime.now(timezone.utc).isoformat(), 'tasks': tasks,
              'record_public_joint_trace':args.record_public_joint_trace,
              'primitive_agent':args.primitive_agent,
              'motion_backend':'legacy','motion_backend_explicit':args.motion_backend is not None,
              'task_descriptions':descriptions,
              'grounding_enabled': args.grounding,
              'human_in_loop': args.human_in_loop,
              'subagent_rollout':standalone,'pause_while_waiting_controller':standalone,
              'exclude_controller_wait_from_budget':standalone and args.exclude_controller_wait_from_budget,
              'dual_bev_enabled':False,
              'navigation_minimum_component_voxels':8,'navigation_body_margin_m':0.,
              'navigation_body_max_radius_m':.40,'navigation_body_fixed_radius_m':.40,
              'navigation_reference':'base_footprint_center' if args.navigation_projection=='height_circles' else 'base_link',
              'navigation_postprocess_backend':postprocess_backend,
              'navigation_planner_backend':planner_backend,
              'subagent_model': args.agent_model if standalone else None,
              'subagent_reasoning_effort':args.agent_effort if standalone else None,
              'controller_request_timeout_seconds':3600 if standalone else 660,
              'subagent_decision_timeout_seconds':3600,
              'gt_grasp_enabled':args.gt_grasp,'gt_grasp_port':args.gt_grasp_port,
              'human_session_id': str(uuid.uuid4()) if args.human_in_loop else None,
              'human_control_url': 'http://127.0.0.1:' + str(args.human_server_port) if args.human_in_loop and not standalone else None,
              'human_server_port': args.human_server_port,
              'decision_source': 'subagent' if standalone else 'human' if args.human_in_loop else 'agent',
              'agent_decision_contract': 'pixel_arrow_skill_v1',
              'agent_skills': [],
              'purpose': args.purpose, 'navigation_validation_only': args.navigation_validation_only, 'instance_indices': instances,
              'persistent_scene_enabled':bool(args.human_in_loop and not standalone),
              'navigation_unknown_policy': args.navigation_unknown_policy,
              'three_dimensional_clearance_enabled': args.three_dimensional_clearance_enabled,
              'navigation_async': args.navigation_scheduling == 'async',
              'navigation_geometry_source': args.navigation_geometry_source,
              'voxel_resolution_m':voxel_resolution,
              'voxel_fusion_backend':fusion_backend,
              'voxel_fusion_backend_explicit':args.voxel_fusion_backend is not None,
              'localization_backend':args.localization_backend,
              'localization_update_hz':tracking_hz if args.localization_backend=='orbslam3_rgbd' and controller_period>1 else args.model_update_hz,
              'orbslam3_tracking_hz':tracking_hz,
              'local_head_geometry_source': 'gt_depth_current' if args.navigation_geometry_source=='gt_depth' else 'vggt',
              'base_yaw_rate_source':args.base_yaw_rate_source,
              'base_velocity_source':args.base_velocity_source,
              'base_velocity_diagnostics':args.base_velocity_diagnostics or args.velocity_geometry_probe,
              'velocity_geometry_probe':args.velocity_geometry_probe,
              'navigation_tracker': args.navigation_tracker,
              'navigation_heading_mode':args.navigation_heading_mode,
        'navigation_self_filter': 'visual_raycast',
        'navigation_self_mask_backend': args.self_mask_backend,
        'navigation_self_mask_dilation_pixels': 2,
        'navigation_self_mask_depth_expand_pixels': 0,
        'navigation_gripper_exclusion_radius_m': .30,
        'grounding_self_mask_white': True,
              'navigation_projection_mode': args.navigation_projection,
              'navigation_collision_height_m': [.04,.45] if args.navigation_projection=='base_only' else [.04,1.40],
              'navigation_projection_provenance': ('Fixed 0.40m circles at the public chassis/wheel visual AABB centre; height bands from public body FK'
                  if args.navigation_projection=='height_circles' else 'Public R1Pro base_link visual z=0.04165..0.40515m; radius=0.398865m; conservative 0.04..0.45m height band and 0.40m radius'),
              'navigation_terminal_retry_immediate': args.navigation_projection=='base_only',
              'navigation_unknown_frontier_fallback': args.navigation_projection=='base_only' and args.navigation_unknown_policy=='known_occupied_only',
              'torso_height_rule_enabled': args.torso_height_rule,
              'torso_startup_height_fraction': .5,
              'torso_height_reference': 'constrained_travel',
              'record_video':record_video,'record_step_logs':record_step_logs,
              **archive_options,
              'human_live_preview':False if standalone else args.human_live_preview if args.human_live_preview is not None else args.human_in_loop,
              'record_native_metrics':record_step_logs,
              'record_control_timing':record_step_logs,
              'perception_barrier_seconds': 0. if args.navigation_scheduling == 'async' else 15.,
              'operation_trial_policy': ('attempt_checked_microperturbation_else_unperturbed_candidate' if args.purpose=='main_evaluation' else 'required_checked_microperturbation'),
              'task_budget_seconds': args.task_budget_seconds*args.episodes+300 if standalone else args.task_budget_seconds,
              'episode_budget_seconds':args.task_budget_seconds if standalone else None,
              'max_episodes': args.episodes,
              'max_steps':max_steps or None,'max_steps_unlimited':max_steps==0,
              'max_agent_calls': 80, 'agent_timeout_seconds': 600,
              'agent_api_max_attempts': 5,
              'agent_transport': 'subagent_file' if standalone else args.agent_transport, 'agent_model': args.agent_model,
              'agent_reasoning_effort': args.agent_effort,
              'agent_api_base_url': args.agent_api_base_url,
              'agent_concurrency': 0 if args.human_in_loop else (3 if args.agent_transport=='responses_api' else 0),
              'agent_image_policy': ('current_head_and_navigation_map' if standalone and args.navigation_projection=='height_circles'
                  else 'current_head_and_semantic_map' if args.agent_transport=='responses_api' else 'legacy_subagent_evidence'),
              'target_confirmation_transport': 'separate_responses_api' if args.agent_transport=='responses_api' else 'legacy_subagent',
              'control_hz': 30, 'simulation_hz':30, 'controller_update_hz':controller_hz,'render_hz':render_hz,
              'controller_period_steps':controller_period,'controller_async':controller_period>1,
              'controller_max_action_age_steps':30,
              'vggt_update_hz': args.model_update_hz,
              'broker_result_url': None if standalone else 'http://127.0.0.1:' + str(args.broker_result_port),
              'broker_result_bind_host': '0.0.0.0', 'broker_result_port': args.broker_result_port,
              'grounding_update_hz': args.model_update_hz, 'semantic_update_hz': args.model_update_hz,
              'semantic_update_sim_seconds': 1 / args.model_update_hz, 'video_fps': 30,
              'navigation_depth_source': ('GT_depth_original; official same-frame head depth_linear with paired sensor K; no global pose'
                  if args.navigation_geometry_source=='gt_depth' else 'VGGT only; standard head depth removed at policy boundary'),
              'manipulation_depth_source': 'same-frame GT head depth and paired K; standard wrist RGB-D',
              'vggt_translation_threshold_m': .04, 'vggt_rotation_threshold_rad': .03,
              'grounding_endpoints': grounding_config['base_urls'] if args.grounding else [],
              'grounding_replicas': len(grounding_config['base_urls']) if args.grounding else 0,
              'vggt_velocity_weight': .25, 'vggt_timeout_seconds': 180,
              'vggt_endpoints': vggt_config['base_urls'], 'vggt_replicas': len(vggt_config['base_urls']),
              'vggt_checkpoint': None if orb else json.loads((ROOT / 'deployment/vggt_checkpoint.json').read_text()),
              'vggt_source_revision': None if orb else 'a288dd0f14786c93483e45524328726ab7b1b4ce',
              'vggt_service_workspace': str(ROOT),
              'vggt_allocation': None if orb else vggt_config,
              'categories': categories, 'goals': {task['name']: goal_text(task['name']) for task in tasks},
              'registry_path': str(ROOT / 'interfaces'),
              'render_cache_path': str(args.cache_root.resolve()),
              'criterion': 'official full-task success; operation interfaces separately require five consecutive physical microperturbation successes',
              'framework_source': 'README.md',
              'framework_sha256': hashlib.sha256((ROOT / 'README.md').read_bytes()).hexdigest()}
    if orb:
        from mobilerua.perception.localization.b1k.orbslam3_deployment import remote_path
        config.update(orbslam3_manifest=orb_manifest,
            orbslam3_executable=remote_path(orb_manifest['executable']),
            orbslam3_vocabulary=remote_path(orb_manifest['vocabulary']),
            localization_pose_source='ORB-SLAM3 RGB-D + same-capture public FK; visual primary',
            orbslam3_map_correction='retain registered atlas-frame fused history; reproject corrected captures; preserve history while unregistered')
    use_curobo=args.motion_backend or ('curobo' if orb and postprocess_backend=='torch' and args.curobo_manifest.is_file() else 'legacy')
    if use_curobo=='curobo':
        from mobilerua.planning.b1k.curobo_deployment import load_deployment, apply_deployment
        manifest=load_deployment(args.curobo_manifest)
        apply_deployment(config,manifest)
        config['curobo_deployment_manifest']=manifest
        config['curobo_deployment_manifest_path']=str(args.curobo_manifest.resolve())
    elif config['voxel_fusion_backend']=='curobo':
        raise ValueError('Native Mapper requires --motion-backend curobo')
    if args.primitive_agent:
        config.update(decision_source='root_direct',controller_identity='direct Python cell controller',
            primitive_action_only=True,
            subagents_spawned=False,subagent_model=None,subagent_reasoning_effort=None,
            legacy_subagent_rollout_flag_is_file_transport_only=True,
            root_no_progress_timeout_seconds=200.,
            navigation_physical_contact_stop=True,
            controller_interpolate_joint_targets=(config['motion_backend']=='curobo' and controller_period>1))
    write_json(run / 'request.json', config)
    (ROOT / 'latest_run.txt').write_text(str(run) + '\n')
    print(run)


if __name__ == '__main__':
    main()
