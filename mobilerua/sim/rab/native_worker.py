"""Pinned original RAB owner in an explicit, external CPython/Isaac environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from mobilerua.sim.rab.devices import bind_gpu_identity


def validate_device_ordinals(family, physical, render):
    if render!=0:
        raise RuntimeError('Vulkan ordinal does not match the native owner device profile')


def bind_render_ordinal(worker, render):
    """Keep physical GPU admission/lease; map only the isolated renderer ordinal."""
    from dataclasses import replace
    original=worker.execute_native
    def execute(*args, options, **kwargs):
        return original(*args,options=replace(options,gpu=render),**kwargs)
    worker.execute_native=execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('cache', 'restore', 'robot', 'worker'))
    parser.add_argument('--deployment', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.deployment.read_text())
    root = Path(cfg['source_root'])
    sim_root = Path(cfg['simulator_source'])
    package = sim_root / 'src'
    sdk, extra = Path(cfg['sdk_site']), Path(cfg['extra_site'])
    sys.path[:0] = [str(package), str(extra)]
    from robotagentbench.example import sdk_paths, verify_native_profile, runtime, bind_collision_library
    site, usd, physx = sdk_paths(sdk)
    paths = [str(package), str(root), str(usd), str(physx), str(site), str(extra)]
    if os.environ.get('MOBILERUA_RAB_NATIVE_LOADER') != str(sdk):
        env = dict(os.environ)
        for key in ('PYTHONHOME', 'LD_PRELOAD', 'LD_AUDIT'):
            env.pop(key, None)
        env.update(MOBILERUA_RAB_NATIVE_LOADER=str(sdk), PYTHONPATH=os.pathsep.join(paths),
                   PYTHONDONTWRITEBYTECODE='1',
                   LD_LIBRARY_PATH=os.pathsep.join([str(usd/'bin'), str(physx/'bin'),
                       cfg['python_lib'], cfg['system_lib']]),
                   PXR_AR_DEFAULT_SEARCH_PATH=str(site/'isaacsim/kit/mdl/core/Base'),
                   PXR_PLUGINPATH_NAME=os.pathsep.join(str(p.parent) for p in
                       physx.glob('plugins/*/resources/plugInfo.json')))
        # Keep sibling operator.py from shadowing Python's standard library.
        os.execve(sys.executable, [sys.executable, '-P', '-B', str(Path(__file__).resolve()),
                                  *sys.argv[1:]], env)
    sys.path[:0] = paths
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError('The original native SDK requires CPython 3.11')
    verify_native_profile(site)
    if args.mode == 'cache':
        from robotagentbench.model_examples.native_cache import prepare
        result = prepare(site, Path(cfg['native_cache']))
    elif args.mode == 'restore':
        from robotagentbench.simulation.saved_instance_release.restore import restore
        result = restore(Path(cfg['release']), Path(cfg['runtime']), cfg['task'],
                         cfg['saved_episode'], Path(cfg['restored']),
                         python_executable=sys.executable, owner_config=cfg.get('owner_config'))
    elif args.mode == 'robot':
        result = export_robot(cfg)
    else:
        from robotagentbench.simulation.source_tree import NativeSourceTree
        from robotagentbench.simulation.original_backend import run_original_worker
        from robotagentbench.simulation.worker import NativeRunOptions
        from robotagentbench.simulation.workspace import NativeWorkspace
        # Kit's asynchronous RTX startup can leave the first Replicator
        # dispatcher waiting forever in the restricted device namespace.
        # Await the same renderer's initialization; retain original captures,
        # scene-owned clock, camera settings, physics and native owner code.
        validate_device_ordinals(cfg.get('family'),int(os.environ['SIM_PHYSICAL_GPU']),
                                 int(os.environ['SIM_RENDER_INDEX']))
        verify_cuda_device(cfg)
        sys.argv = [sys.argv[0], '--/renderer/asyncInit=false']
        if cfg.get('family') in ('failure_recovery','atomic_coffee','cloth'):
            from mobilerua.sim.rab.recovery import execute
            if cfg['family']=='cloth':
                from mobilerua.sim.rab.cloth import execute
            selection = json.loads((Path(cfg['restored'])/'selection.json').read_text())
            return execute(cfg, selection)
        from robotagentbench.simulation import worker
        bind_gpu_identity(worker,os.environ['CUDA_VISIBLE_DEVICES'])
        bind_render_ordinal(worker,int(os.environ['SIM_RENDER_INDEX']))
        _, source, value = runtime(Path(cfg['runtime']))
        selection = json.loads((Path(cfg['restored'])/'selection.json').read_text())
        pins = dict(value['source_files'])
        native = bind_collision_library(source, extra, pins)
        sources = NativeSourceTree(source, pins, groups={'native': native},
            fcl_namespace='short_tasks/agent_probe_v1/collision_guard/vendor/fcl')
        extra_input = {} if selection['public_input_binding'] is None else dict(
            public_input_binding=selection['public_input_binding'])
        return run_original_worker(Path(selection['launch']), Path(cfg['native_output']),
            options=NativeRunOptions(int(os.environ['SIM_PHYSICAL_GPU']),
                allow_shared_gpu=cfg['allow_shared_gpu']), sources=sources,
            workspace=NativeWorkspace((source,), source, Path(cfg['lock_root'])), **extra_input)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


def verify_cuda_device(cfg):
    import ctypes
    import uuid
    driver = ctypes.CDLL('libcuda.so.1')
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1:
        raise RuntimeError('Exactly one healthy UUID-bound CUDA device is required')
    raw = (ctypes.c_ubyte * 16)()
    if driver.cuDeviceGetUuid(ctypes.byref(raw), 0):
        raise RuntimeError('Cannot verify the native CUDA device UUID')
    actual = 'GPU-' + str(uuid.UUID(bytes=bytes(raw)))
    if actual != os.environ['CUDA_VISIBLE_DEVICES']:
        raise RuntimeError('CUDA UUID differs from assigned GPU')
    (Path(cfg['run'])/'logs/graphics_binding.json').write_text(json.dumps(dict(
        cuda_uuid=actual, cuda_device_count=count.value,
        physical_gpu=int(os.environ['SIM_PHYSICAL_GPU']),
        vulkan_index=int(os.environ['SIM_RENDER_INDEX']), renderer_async_init=False), indent=2)+'\n')


def export_robot(cfg):
    """Read only the public, standalone robot asset; never load a task scene."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from robotagentbench.runtime.navigation._original.extract_robot_model import extract, mat
    source = Path(cfg['runtime']) / ('libraries/frozen_assets/assets/house_scene_l1/'
        'source/geniesim/assets/robot/G1_omnipicker/robot.usda')
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim('/World', 'Xform')
    robot = stage.DefinePrim('/World/Robot', 'Xform')
    robot.GetReferences().AddReference(str(source))
    model = extract(stage, str(source))
    cameras = {}
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(robot):
        if not prim.IsA(UsdGeom.Camera):
            continue
        parent = prim.GetParent()
        while parent and not parent.HasAPI(UsdPhysics.RigidBodyAPI):
            parent = parent.GetParent()
        if not parent:
            raise RuntimeError('Camera has no robot rigid-body ancestor')
        path = str(prim.GetPath())
        role = ('head' if prim.GetName() == 'Head_Camera' else
                'left' if 'gripper_l' in path else 'right' if 'gripper_r' in path else None)
        if role is None:
            continue
        if role in cameras:
            raise RuntimeError('Ambiguous public robot camera: ' + path)
        local = np.linalg.inv(mat(cache.GetLocalToWorldTransform(parent))) @ mat(
            cache.GetLocalToWorldTransform(prim))
        camera=UsdGeom.Camera(prim)
        cameras[role] = dict(link=parent.GetName(), path=path,
            link_from_optical=(local @ np.diag([1., -1., -1., 1.])).tolist(),
            projection=str(camera.GetProjectionAttr().Get()),
            focal_length=float(camera.GetFocalLengthAttr().Get()),
            horizontal_aperture=float(camera.GetHorizontalApertureAttr().Get()),
            vertical_aperture=float(camera.GetVerticalApertureAttr().Get()),
            horizontal_aperture_offset=float(camera.GetHorizontalApertureOffsetAttr().Get()),
            vertical_aperture_offset=float(camera.GetVerticalApertureOffsetAttr().Get()),
            lens_model=prim.GetAttribute('omni:lensdistortion:model').Get()or'pinhole',
            intrinsic_source='public standalone simulator camera; Isaac Camera.get_intrinsics_matrix formula')
    if set(cameras) != {'head', 'left', 'right'}:
        raise RuntimeError('All three public robot cameras are required')
    velocity = {j['name']: j['max_velocity'] for j in model['joints']
                if j.get('max_velocity') is not None and np.isfinite(j['max_velocity'])}
    tool_axes={}
    contract=json.loads((Path(cfg['source_root'])/'mobilerua/robots/agibot_g1/assets/robot_contract.json').read_text())
    for side in ('l','r'):
        base=np.asarray(model['links']['gripper_'+side+'_base_link'])
        tcp=base@np.asarray(contract['tcp'][side]['parent_T_tcp'])
        points=[np.asarray(model['links']['gripper_'+side+'_'+part+'_link4'])[:3,3]
                for part in ('inner','outer')]
        axis=tcp[:3,:3].T@(points[1]-points[0]);axis/=np.linalg.norm(axis)
        tool_axes[side]=dict(finger_origin_axis_tcp=axis.tolist(),
            dominant_closing_axis=int(np.argmax(abs(axis))),approach_axis=2,
            source='opposing distal finger origins in public standalone USD')
    hand_bounds={}
    for prim in Usd.PrimRange(robot):
        if not prim.IsA(UsdGeom.Mesh):continue
        owner=prim.GetParent()
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
        if not owner or not owner.GetName().startswith(('gripper_l_','gripper_r_')):continue
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),float)
        if not len(points):continue
        transform=np.linalg.inv(mat(cache.GetLocalToWorldTransform(owner)))@mat(cache.GetLocalToWorldTransform(prim))
        points=points@transform[:3,:3].T+transform[:3,3]
        low,high=points.min(axis=0),points.max(axis=0)
        name=owner.GetName()
        if name in hand_bounds:
            low=np.minimum(low,hand_bounds[name][0]);high=np.maximum(high,hand_bounds[name][1])
        hand_bounds[name]=[low.tolist(),high.tolist()]
    hand_geometry=dict(bounds=hand_bounds,joints=[j for j in model['joints']
        if j.get('parent','')and j['parent'].startswith(('gripper_l_','gripper_r_'))],
        source='public standalone robot visual/collision meshes; no task geometry',self_mask_margin_m=.025)
    result = dict(schema='mobilerua.rab.robot_calibration.v1', cameras=cameras,tool_axes=tool_axes,hand_geometry=hand_geometry,
                  joint_velocity_limits=velocity, source_asset=str(source),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  input_scope='standalone public robot only; no task scene or object geometry')
    out = Path(cfg['robot_calibration'])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    raise SystemExit(main())

