"""Validated cuRobo environment selection; installing is separate from launch."""
import hashlib
import json

from mobilerua.config.b1k.paths import ROOT
from mobilerua.evaluation.b1k.validation_sources import validated_sources


def local_path(path):
    from mobilerua.config.b1k.paths import repo_path, local_path as resolve_local
    return resolve_local(repo_path(path))


def load_deployment(path):
    from mobilerua.config.b1k.paths import repo_path, curobo_config
    manifest=json.loads(repo_path(path).read_text())
    for key,value in curobo_config().items():
        field={'curobo_python':'python','curobo_cache_dir':'cache_dir','curobo_cuda_home':'cuda_home'}[key]
        env={'python':'CUROBO_PYTHON','cache_dir':'HARNESS_CACHE_ROOT','cuda_home':'CUDA_HOME'}[field]
        import os
        if env in os.environ:manifest[field]=value
    for key in ('python','cache_dir'):
        if manifest.get(key):manifest[key]=str(repo_path(manifest[key]))
    if manifest.get('robot_profile')!='r1pro_8dof_hf250':
        raise ValueError('Unsupported robot_profile; expected r1pro_8dof_hf250')
    return _roboharness_deployment(manifest)


def apply_deployment(config,manifest):
    # Bind the actual checkout before policy source is frozen into an episode.
    config.setdefault('curobo_compiled_cache_dir',str(ROOT/'cache/curobo_compiled'))
    from mobilerua.planning.b1k.curobo_protection import protection_radius
    from mobilerua.planning.b1k.common.curobo_tolerance import surface_tolerance
    radius=protection_radius(manifest.get('navigation_protection_radius_m',.40))
    tolerance=surface_tolerance(manifest.get('world_surface_tolerance_m',0.))
    if config.get('primitive_agent'):
        config.setdefault('curobo_trust_native',True)
    if config.get('navigation_projection_mode')!='height_circles':
        raise ValueError('cuRobo requires 5cm height-layer navigation maps')
    if config.get('voxel_fusion_backend') not in ('torch','curobo'):
        raise ValueError('cuRobo controller requires the CUDA historical voxel map')
    from mobilerua.perception.mapping.common.voxel_map import voxel_dimensions
    if any(abs(float(v)-.05)>1e-9 for v in voxel_dimensions(config.get('voxel_resolution_m',.05))):
        raise ValueError('cuRobo observed-world adapter requires 5cm voxels on every axis')
    if manifest.get('mapper_validation',{}).get('passed') and not config.get('voxel_fusion_backend_explicit'):
        config['voxel_fusion_backend']='curobo'
    if config.get('voxel_fusion_backend')=='curobo' and not manifest.get('mapper_validation',{}).get('passed'):
        raise ValueError('Native Mapper requires a successful real GPU mapping report')
    config.update(motion_backend='curobo',curobo_python=manifest['python'],
        curobo_cache_dir=manifest['cache_dir'],curobo_source_revision=manifest['source_revision'],
        curobo_cuda_home=manifest.get('cuda_home','/usr/local/cuda-12.8'),
        curobo_world_shape=manifest.get('world_shape',[128,128,64]),
        curobo_world_surface_tolerance_m=tolerance,
        navigation_body_fixed_radius_m=radius,navigation_body_max_radius_m=radius,navigation_body_margin_m=0.,
        navigation_protection_radius_m=radius,
        navigation_projection_provenance=f'5cm observed occupancy; native {radius:g}m chassis-centred disk plus cuRobo full-body collision',
        three_dimensional_clearance_enabled=False,navigation_position_tolerance_m=.05,
        curobo_startup_timeout_seconds=240.,curobo_request_timeout_seconds=120.)
    if manifest.get('base_planner')=='curobo_motion_planner':
        config['navigation_planner_backend']='curobo_motion_planner'
    config['curobo_mpc_update_hz']=float(manifest.get('mpc_update_hz',.5))
    if manifest.get('mapper_gpu_physical_index') is not None:
        config['curobo_mapper_gpu_physical_index']=int(manifest['mapper_gpu_physical_index'])
    history = manifest.get('mapper_history', {})
    for key, default in (
            ('history_seconds', 120.), ('history_frames', 240),
            ('history_bytes', 512 * 1024**2), ('depth_cache_bytes', 512 * 1024**2),
            ('submap_max_voxels', 1_000_000), ('submap_bytes', 512 * 1024**2),
            ('submap_max_anchors', 32)):
        config.setdefault('curobo_mapper_' + key, history.get(key, default))
    config.setdefault('curobo_mpc_warm_iters',80)
    config.setdefault('curobo_mpc_cold_iters',80)
    config['navigation_body_avoidance']=bool(manifest.get('navigation_body_avoidance',False))
    if manifest.get('navigation_body_posture'):
        config['navigation_body_posture']=manifest['navigation_body_posture']
    config['navigation_collision_recovery']=True
    return config


def _roboharness_deployment(manifest):
    """Current navigation proofs plus the actual upstream IK/controller profile."""
    from mobilerua.evaluation.b1k.validation_cases import required_cases
    if manifest.get('backend')!='curobo_v2':
        raise ValueError('RoboHarness migration retains native cuRobo V2 navigation')
    contents={}
    for case in required_cases(manifest):
        proof=manifest.get(case.field,{})
        if proof.get('passed') is not True:
            raise ValueError('Missing real GPU validation: '+case.name)
        report=local_path(proof['report'])
        raw=report.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=proof['sha256']:
            raise ValueError('GPU validation report changed: '+case.name)
        evidence=json.loads(raw)
        if evidence.get('passed') is not True:
            raise ValueError('GPU validation did not pass: '+case.name)
        validated_sources(evidence,case,root=ROOT,contents=contents)
    return manifest
