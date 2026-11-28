"""Real CUDA / native Mapper checks; never substitutes a fake TSDF."""
from __future__ import annotations
from mobilerua.config.b1k.paths import ROOT

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from mobilerua.evaluation.b1k.validation_sources import validation_source_sha256

sys.path.insert(0, str(ROOT))


def pose(x=0., y=0., z=1.):
    value=np.eye(4);value[:3,3]=[x,y,z]
    return value


def run(directory, height=64, width=96):
    from curobo import runtime
    import curobo._src.runtime as internal_runtime
    import os
    cache=os.environ['CUROBO_CACHE_DIR']
    runtime.cache_dir=internal_runtime.cache_dir=cache
    from mobilerua.perception.mapping.curobo_mapper import CuRoboMapper
    from mobilerua.perception.mapping.common.curobo_voxel_map import CuRoboVoxelMap
    from mobilerua.perception.mapping.common.torch_voxel_map import FrozenVoxelMap
    mapper=CuRoboMapper({'curobo_mapper_unscoped_diagnostics':True})
    index=0
    k=np.array([[width*.9,0,width/2],[0,width*.9,height/2],[0,0,1.]])
    def frame(depth, camera=None, mask=None):
        nonlocal index
        index+=1
        return dict(capture_id=f'capture_{index:06d}', step=index*15,
            depth=np.full((height,width),float(depth),np.float32) if np.isscalar(depth) else depth,
            intrinsic=k, map_from_camera=pose() if camera is None else camera, pixel_mask=mask)
    checks={};timings=[]
    def apply(f=None, corrections=None):
        result=mapper.apply(dict(frame=f,corrections=corrections or {}))
        snapshot=mapper.snapshot();points=(snapshot['keys'][snapshot['states']==2]+.5)*.05
        timings.append(result['timings']['apply_seconds'])
        return result,snapshot,points
    result,snapshot,points=apply(frame(2.))
    assert len(points)>50 and np.max(np.abs(points[:,2]-3.))<.06
    checks['metric_depth_and_camera_translation']=True
    first=snapshot['keys'].copy()
    _,snapshot,points=apply(frame(2.,pose(x=6.)))
    assert np.any(points[:,0]<1.) and np.any(points[:,0]>5.)
    checks['out_of_view_history_retained']=True
    # Return to the original view, now looking through the removed object.
    _,snapshot,points=apply(frame(4.))
    old=np.abs(points[:,2]-3.)<.06
    central=(np.abs(points[:,0])<.5)&(np.abs(points[:,1])<.3)
    assert not np.any(old&central),'Removed surface retained in observed free space'
    assert np.any(points[:,0]>5.),'Clearing deleted out-of-view geometry'
    checks['dynamic_clear_without_neighbour_or_history_loss']=True
    # A masked depth ray must not replace or clear retained geometry.
    before=snapshot['keys'].copy()
    _,snapshot,_=apply(frame(6.,mask=np.ones((height,width),bool)))
    assert set(map(tuple,before))==set(map(tuple,snapshot['keys']))
    checks['masked_depth_does_not_clear_or_integrate']=True
    # Correct every retained camera pose as ORB would after a global correction.
    transforms={name:np.asarray(f['map_from_camera']).copy() for name,f in mapper.frames.items()}
    for camera in transforms.values():camera[0,3]+=1.
    result,snapshot,points=apply(corrections=transforms)
    assert result['changed_captures']==4 and result['replayed_captures']==4
    expected=set(map(tuple,(before+np.array([20,0,0])).tolist()))
    actual=set(map(tuple,snapshot['keys'].tolist()))
    assert len(expected&actual)/max(1,len(expected))>.95,'Corrected native history did not move coherently'
    central=(np.abs(points[:,0]-1)<.5)&(np.abs(points[:,1])<.3)
    assert not np.any((np.abs(points[:,2]-3.)<.06)&central),'Replay resurrected a removed object'
    checks['orb_replay_corrects_history_and_preserves_later_clearing']=True
    assert np.all(snapshot['sources'][:,0]>=0),dict(unknown=int((snapshot['sources'][:,0]<0).sum()),
        total=len(snapshot['keys']),examples=snapshot['keys'][snapshot['sources'][:,0]<0][:10].tolist())
    checks['real_capture_provenance_retained']=True
    # Exercise the same RPC-side snapshot adapter and immutable reader as BEV.
    class DirectClient:
        def call(self, operation, **request):
            assert operation=='mapper_apply'
            return dict(mapper.apply(request),snapshot=mapper.snapshot())
    adapter=CuRoboVoxelMap(.05,client=DirectClient(),device='cuda:0')
    reader=FrozenVoxelMap(.05);reader.adopt(adapter.export(device_geometry=True,lazy_cpu=True))
    keys,states,low,high=reader.geometry_tensors(device='cuda:0')
    assert keys.is_cuda and len(keys)==len(snapshot['keys']) and (states==2).any() and (states==1).any()
    assert np.all(np.isfinite(reader.data['high'][reader.data['state']==2]))
    checks['cuda_bev_snapshot_and_measured_heights']=True
    from mobilerua.perception.mapping.common.torch_layered_bev import TorchLayeredBEV
    from types import SimpleNamespace
    import torch
    grid=SimpleNamespace(grid=np.zeros((64,64),np.uint8),origin=np.array([-1.6,-1.6]),
        config=SimpleNamespace(resolution=.05,cells=64,robot_radius=.4))
    sample=np.array([[2,0,10],[6,1,4],[-3,-2,5],[7,2,30],[9,2,0]])
    geometry=(torch.as_tensor(sample,device='cuda'),torch.tensor([2,2,1,2,2],device='cuda'),
        torch.full((5,),float('nan'),device='cuda'),torch.tensor([.55,.25,float('nan'),1.55,.01],device='cuda'))
    bev=TorchLayeredBEV(device='cuda:0')
    raw=bev.project_raw_map(geometry,[.05]*3,grid,[0.,0.,0.])
    for indices,value in (([2],1),([0,1],2)):
        cells=np.floor(((sample[indices,:2]+.5)*.05-grid.origin)/.05).astype(int)
        grid.grid[cells[:,1],cells[:,0]]=value
    axis=(np.arange(64)+.5)*.05-1.6
    yy,xx=np.meshgrid(axis,axis,indexing='ij')
    grid.grid[(xx**2+yy**2<=.4**2)&(grid.grid==0)]=1
    np.testing.assert_array_equal(raw,grid.grid)
    assert bev.report['backend']=='torch' and bev.report['extra_padding_m']==0.
    checks['single_semantic_bev_gpu_projection_matches_observed_occupancy']=True
    # Native clearing, frames and metadata must all reset for another episode.
    mapper.reset();assert not len(mapper.snapshot()['keys']) and not mapper.frames
    checks['episode_reset_clears_geometry_and_history']=True
    # A 1cm-high horizontal floor must keep measured z, not voxel-box top.
    camera=pose();camera[:3,:3]=np.diag([1.,-1.,-1.])
    _,snapshot,points=apply(frame(.99,camera))
    measured=snapshot['high'][snapshot['states']==2]
    assert len(points)>20 and np.nanmax(np.abs(measured-.01))<1e-5,dict(
        count=len(points),heights=measured[:20].tolist())
    checks['floor_height_does_not_become_a_5cm_obstacle']=True
    mapper.reset()
    captured=frame(1.)
    center=np.array([[0.,0.,2.]])
    captured.update(body_capsules=(center,center,np.array([.30])),map_from_base=np.eye(4))
    _,snapshot,points=apply(captured)
    assert len(points)>20 and np.min(np.linalg.norm(points-[0.,0.,2.],axis=1))>.25
    checks['captured_body_and_30cm_gripper_endpoint_filter']=True
    revision=mapper.revision;before=snapshot['keys'].copy()
    duplicate,again,_=apply({**captured,'depth':np.full((height,width),6.,np.float32)})
    assert duplicate['duplicate'] and mapper.revision==revision
    assert set(map(tuple,before))==set(map(tuple,again['keys']))
    checks['duplicate_capture_does_not_fuse_twice']=True
    invalid=np.eye(4);invalid[0,0]=-1
    try:mapper.apply(dict(corrections={captured['capture_id']:invalid}))
    except ValueError:pass
    else:raise AssertionError('Reflection pose accepted')
    assert mapper.revision==revision
    checks['invalid_camera_pose_rejected_without_mutating_history']=True
    # Device caching must be bit-exact at the public map boundary, including
    # historical clearing/provenance, and must stay within its byte budget.
    variants=[CuRoboMapper({'curobo_mapper_depth_cache_bytes':budget,
        'curobo_mapper_unscoped_diagnostics':True}) for budget in (0,height*width*4)]
    snapshots=[]
    samples=[frame(1.237),frame(2.137),frame(1.437,pose(x=.2))]
    for variant in variants:
        for captured in samples:variant.apply(dict(frame=captured))
        correction={name:np.asarray(f['map_from_camera'])@pose(x=.05,z=0.) for name,f in variant.frames.items()}
        variant.apply(dict(corrections=correction));snapshot_variant=variant.snapshot()
        keys=snapshot_variant['keys'];order=np.lexsort(keys.T[::-1])
        snapshots.append({name:snapshot_variant[name][order] for name in ('keys','states','sources','low','high')})
        assert variant.depth_cache_bytes<=variant.depth_cache_budget
    for name in snapshots[0]:np.testing.assert_allclose(snapshots[0][name],snapshots[1][name],atol=0.,rtol=0.,equal_nan=True)
    assert len(variants[1].depth_cache)==1
    for variant in variants:
        variant.reset();assert variant.depth_cache_bytes==0 and not variant.depth_cache
    checks['bounded_gpu_depth_cache_matches_uncached_replay_exactly']=True
    # A close occluder or a missing sensor return has no usable mapping rays.
    # Passing the original frame must preserve observed obstacles/free space.
    before_empty=mapper.snapshot()
    for value in (.05,0.):
        _,after_empty,_=apply(frame(value))
        for name in ('keys','states','sources','low','high'):
            np.testing.assert_allclose(after_empty[name],before_empty[name],atol=0.,rtol=0.,equal_nan=True)
    checks['empty_metric_depth_preserves_existing_geometry_and_provenance']=True
    report=dict(passed=True,checks=checks,backend='curobo_v2_mapper',resolution_m=.05,
        camera_shape=[height,width],timings_seconds=timings,
        report=snapshot['report'],source_sha256=validation_source_sha256(__file__))
    return report


def bounded_history_checks(height, width):
    """Actual native integration across windows, not a stand-in voxel map."""
    import gc
    import zlib
    import torch
    from mobilerua.perception.mapping.curobo_mapper import CuRoboMapper
    from mobilerua.perception.mapping.common.curobo_submaps import SubmapCapacityError
    gc.collect();torch.cuda.empty_cache()
    m = CuRoboMapper({'curobo_mapper_history_frames': 2,
                     'curobo_mapper_unscoped_diagnostics':True,
                     'curobo_mapper_submap_max_anchors': 2})
    k = np.array([[width*.9,0,width/2],[0,width*.9,height/2],[0,0,1.]])
    def frame(i, depth=2., camera=None, masked=False):
        return dict(capture_id=f'bounded-{i}', step=i*15, intrinsic=k,
                    map_from_camera=pose() if camera is None else camera,
                    depth=np.full((height,width),depth,np.float32) if np.isscalar(depth) else depth,
                    pixel_mask=np.ones((height,width),bool) if masked else None)
    def apply(f=None, corrections=None):
        result = m.apply(dict(frame=f, corrections=corrections or {}))
        s = m.snapshot();p = (s['keys'][s['states']==2]+.5)*.05
        assert s['report']['replay_depth_bytes'] <= m.history_budget
        assert s['report']['depth_cache_bytes'] <= m.depth_cache_budget
        assert s['report']['retained_depth_frames'] <= m.history_frame_limit
        assert s['report']['sealed_voxel_bytes'] <= m.submaps.max_bytes
        return result, s, p
    def old_surface(p, x=0.):
        return (np.abs(p[:,0]-x)<.3)&(np.abs(p[:,1])<.2)&(np.abs(p[:,2]-3.)<.06)
    checks = {}
    apply(frame(0));apply(frame(1,camera=pose(x=6.)))
    _, s, p = apply(frame(2,4.))
    assert s['report']['sealed_windows']==1 and not np.any(old_surface(p))
    assert np.any(p[:,0]>5.), 'Sealing discarded out-of-view history'
    # Move the recent clear ray away: its effects must be undone before replay.
    result,s,p = apply(corrections={'bounded-2':pose(x=3.)})
    assert result['replayed_captures']==1 and np.any(old_surface(p)), 'Recent clear could not be undone'
    _,s,p = apply(corrections={'bounded-2':pose()})
    assert not np.any(old_surface(p))
    checks['recent_clear_reversible_under_pose_correction']=True
    apply(frame(3,6.,masked=True))
    _,s,p = apply(frame(4,4.))
    assert not np.any(old_surface(p)) and np.any(p[:,0]>5.)
    transforms={name:np.asarray(meta['map_from_camera']).copy() for name,meta in s['captures'].items()
                if meta['pose_correction_enabled']}
    for camera in transforms.values():camera[0,3]+=1.
    result,s,p = apply(corrections=transforms)
    assert result['timings']['corrected_submap_anchors']>0
    assert not np.any(old_surface(p,x=1.)) and np.any(p[:,0]>6.)
    assert result['replayed_captures'] <= 2
    checks['sealed_map_loop_correction_preserves_cleared_objects_and_distant_geometry']=True
    # Many repeated windows must not add a permanent submap or metadata entry
    # per lifetime capture. Include anchor compaction and source-index remapping.
    samples=[]
    for i in range(5,37):
        _,s,p = apply(frame(i,4.,camera=pose(x=1.)))
        samples.append({key:s['report'][key] for key in ('sealed_voxels','sealed_submap_anchors',
            'retained_capture_metadata','replay_depth_bytes','depth_cache_bytes')})
        assert s['report']['sealed_submap_anchors'] <= 2
        assert not np.any(old_surface(p,x=1.)) and np.any(p[:,0]>6.)
    assert max(v['retained_capture_metadata'] for v in samples[-12:])<24
    checks['repeated_views_have_bounded_voxels_anchors_and_source_metadata']=True
    m.reset()
    assert not m.capture_metadata and not m.capture_indices and not m.depth_cache
    assert not len(m.submaps.data['keys']) and not len(m.submaps.clears['keys'])
    assert m.history_bytes==0 and m.active_anchor is None
    checks['reset_releases_depth_submaps_clear_evidence_and_metadata']=True
    # A newer native free TSDF sample near a masked boundary cannot authorize
    # clearing an old submap: all nine depth samples must independently pass.
    m.history_frame_limit=1
    _,before,_=apply(frame(0))
    occluded=frame(1,2.04)
    yy,xx=np.indices((height,width));occluded['pixel_mask']=(xx+yy)%2==0
    _,after,_=apply(occluded)
    old_keys=set(map(tuple,before['keys'][before['states']==2].tolist()))
    kept=set(map(tuple,after['keys'][after['states']==2].tolist()))
    assert old_keys<=kept, 'Masked native ray-free samples erased sealed occupancy'
    checks['native_ray_free_cannot_bypass_sealed_map_visibility_clear_test']=True
    m.reset()
    # Exercise the actual default 120s / 240-frame boundary.
    m.history_frame_limit=240;m.history_seconds=120.
    peak_frames=0
    for i in range(260):
        _,s,_=apply(frame(i))
        peak_frames=max(peak_frames,len(m.frames))
        assert s['report']['depth_history_span_seconds']<120.
    assert peak_frames==240 and len(m.frames)==20 and m.submaps.sealed_windows==1
    retained=len(m.frames)
    transforms={name:np.asarray(meta['map_from_camera']).copy() for name,meta in s['captures'].items()
                if meta['pose_correction_enabled']}
    for camera in transforms.values():camera[0,3]+=.05
    result,s,_=apply(corrections=transforms)
    assert result['replayed_captures']==retained
    default_window=s['report']
    checks['default_120s_240_frame_window_seals_and_replays_only_recent_depth']=True
    # Byte and simulation-time limits independently roll the window over.
    m.reset();m.history_frame_limit=240;m.history_seconds=120.
    depth=np.random.default_rng(7).uniform(.2,4.,(height,width)).astype(np.float32)
    compressed=len(zlib.compress(depth.tobytes(),level=1))
    m.history_budget=compressed+compressed//2
    m.depth_cache_budget=height*width*4
    for i in range(6):apply(frame(i,depth))
    assert len(m.frames)==1 and m.submaps.sealed_windows==5 and len(m.depth_cache)==1
    checks['cpu_byte_limit_rolls_history_and_gpu_cache_remains_bounded']=True
    m.reset();m.history_budget=512*1024**2;m.history_seconds=1.
    for i in range(5):apply(frame(i))
    assert len(m.frames)==1 and m.submaps.sealed_windows==2
    checks['simulation_time_window_rolls_independently_of_frame_limit']=True
    # A saturated historical map reports an explicit failure and keeps old
    # geometry; retrying cannot append more depth indefinitely.
    m.reset();m.history_frame_limit=1;m.submaps.max_voxels=1
    apply(frame(0));before=m.snapshot()['keys'].copy()
    try:apply(frame(1))
    except SubmapCapacityError:pass
    else:raise AssertionError('Sealed map silently exceeded its voxel budget')
    assert m.capacity_error and len(m.frames)==1
    np.testing.assert_array_equal(before,m.snapshot()['keys'])
    try:apply(frame(2))
    except SubmapCapacityError:pass
    else:raise AssertionError('Capacity failure accepted further unbounded history')
    m.reset();assert m.capacity_error is None
    checks['map_capacity_exhaustion_is_explicit_preserves_obstacles_and_stops_growth']=True
    return dict(checks=checks,default_window=default_window,repeated_view_samples=samples,
                peak_retained_depth_frames=peak_frames)



def local_epoch_checks(height, width):
    """Real persistent CUDA Mapper behind the production fusion/adapter protocol.

    The protocol client calls the real MappingEngine handler in this validation
    process; the native TSDF, sealed windows and device cache are never mocked.
    Motion/planner state is not constructed or reset by this mapper-only test.
    """
    import torch
    from functools import partial
    from mobilerua.perception.mapping.curobo_mapper import CuRoboMappingEngine
    from mobilerua.perception.mapping.common.curobo_voxel_map import CuRoboVoxelMap
    from mobilerua.perception.mapping.voxel_fusion import DenseVoxelFusion
    engine=CuRoboMappingEngine({'curobo_mapper_history_frames':1})
    class ProtocolClient:
        mapper_owner_id='native-epoch-validation'
        def __init__(self):self.operations=[];self.begins=[]
        def call(self,operation,**fields):
            self.operations.append((operation,fields.get('map_epoch')))
            response=engine.handle(dict(operation=operation,**fields))
            if operation=='mapper_begin_epoch':self.begins.append(response)
            return response
    client=ProtocolClient()
    k=np.array([[width*.9,0,width/2],[0,width*.9,height/2],[0,0,1.]])
    def packet(i,epoch,x):
        base=pose(x=x,z=0.);fk=pose()
        return dict(capture=dict(capture_step=i,obs={'proprio':np.zeros(65)},
                base_from_camera=fk,submitted=time.monotonic()),
            result=dict(depth=np.full((height,width),2.,np.float32),intrinsic=k,
                confidence=np.ones((height,width)),map_from_base=base,
                self_visibility=dict(mask=np.zeros((height,width),bool)),
                metadata=dict(map_epoch=epoch,map_registered=True,localization_ok=True,
                              fusion_allowed=True,map_id=epoch,anchor_reference_capture_step=i)),
            started=time.monotonic(),finished=time.monotonic())
    try:client.call('mapper_apply',frame=None,corrections={})
    except ValueError:pass
    else:raise AssertionError('Unbound production Mapper accepted an unscoped request')
    owner=DenseVoxelFusion(None,.05,device='cuda:0',require_self_mask=True,
        map_factory=partial(CuRoboVoxelMap,client=client))
    for i,x in [(15,0.),(30,6.),(45,12.)]:owner(packet(i,0,x))
    old_adapter=owner.map;before=engine.mapper.snapshot()
    assert before['report']['sealed_voxels']>0 and before['report']['depth_cache_bytes']>0
    assert len(before['captures'])>=3 and before['report']['sealed_windows']>=2
    old_reset_count=engine.mapper.reset_count
    latest=owner(packet(60,1,-6.));after=engine.mapper.snapshot();empty=client.begins[-1]
    assert empty['epoch_reset'] and empty['map_epoch']==1
    assert not len(empty['snapshot']['keys']) and not empty['snapshot']['captures']
    for field in ['depth_cache_bytes','replay_depth_bytes','sealed_voxels','pending_free_voxels','retained_capture_metadata']:
        assert empty['snapshot']['report'][field]==0,(field,empty['snapshot']['report'][field])
    assert engine.mapper.reset_count==old_reset_count+1
    assert set(after['captures'])=={'capture_000060'}
    assert set(latest['snapshot']['captures'])=={'capture_000060'}
    occupied=(after['keys'][after['states']==2]+.5)*.05
    assert len(occupied)>50 and (occupied[:,0]<-4.).all(),'Old occupied geometry crossed the local-frame reset'
    own=client.mapper_owner_id
    count=engine.mapper.reset_count
    same=client.call('mapper_begin_epoch',mapper_owner_id=own,map_epoch=1)
    assert not same['epoch_reset'] and engine.mapper.reset_count==count
    keys=after['keys'].copy();revision=engine.mapper.revision
    attempts=[dict(operation='mapper_begin_epoch',mapper_owner_id=own,map_epoch=0),
              dict(operation='mapper_begin_epoch',mapper_owner_id='foreign',map_epoch=2),
              dict(operation='mapper_apply',mapper_owner_id=own,map_epoch=0,frame=None),
              dict(operation='mapper_apply',mapper_owner_id=own,map_epoch=2,frame=None),
              dict(operation='mapper_apply',mapper_owner_id='foreign',map_epoch=1,frame=None),
              dict(operation='mapper_apply',frame=None)]
    for request in attempts:
        try:engine.handle(request)
        except ValueError:pass
        else:raise AssertionError('Obsolete/foreign/unscoped Mapper operation was accepted: '+str(request))
        assert engine.mapper.revision==revision and engine.mapper.reset_count==count
        np.testing.assert_array_equal(engine.mapper.snapshot()['keys'],keys)
    try:old_adapter.export()
    except ValueError:pass
    else:raise AssertionError('Old CuRoboVoxelMap adapter retrieved a new-epoch snapshot')
    try:owner.map._check_epoch_reply(dict(map_epoch=0,mapper_owner_id=own,snapshot=before))
    except ValueError:pass
    else:raise AssertionError('Actual prior CUDA epoch snapshot was accepted by current adapter')
    np.testing.assert_array_equal(engine.mapper.snapshot()['keys'],keys)
    checks=dict(native_epoch_reset_clears_tsdf_sealed_submaps_depth_cache_and_metadata=True,
        production_dense_adapter_resets_same_persistent_cuda_owner_before_first_frame=True,
        repeated_epoch_begin_is_idempotent=True,
        stale_foreign_future_and_unscoped_requests_rejected_without_mutation=True,
        obsolete_python_adapter_cannot_export_current_epoch=True)
    checks['actual_previous_cuda_snapshot_rejected_by_new_epoch_reader']=True
    engine.handle(dict(operation='reset_session'))
    assert engine.mapper.epoch.owner_id is None
    engine.handle(dict(operation='mapper_begin_epoch',mapper_owner_id='new-episode',map_epoch=0))
    assert not len(engine.mapper.snapshot()['keys'])
    checks['new_episode_session_reset_releases_mapper_owner_binding']=True
    engine.mapper.reset()
    return dict(checks=checks,old_epoch_report=before['report'],new_epoch_report=after['report'],
        actual_native_mapper=True,production_handler='CuRoboMappingEngine.handle',
        same_mapper_object=True,operations=client.operations)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--height',type=int,default=64);parser.add_argument('--width',type=int,default=96)
    args=parser.parse_args()
    try:
        report=run(args.directory,args.height,args.width)
        bounded=bounded_history_checks(args.height,args.width)
        report['checks'].update(bounded.pop('checks'))
        report['bounded_history']=bounded
        epochs=local_epoch_checks(args.height,args.width)
        report['checks'].update(epochs.pop('checks'))
        report['local_epochs']=epochs
        args.directory.mkdir(parents=True,exist_ok=True)
        (args.directory/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
    except Exception as error:
        args.directory.mkdir(parents=True,exist_ok=True)
        (args.directory/'validation.json').write_text(json.dumps(dict(passed=False,error=repr(error)),indent=2)+'\n')
        raise


if __name__=='__main__':main()
