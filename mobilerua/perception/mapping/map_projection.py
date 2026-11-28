"""Background GPU BEV/map preparation; inputs are public FK and observed depth."""
from dataclasses import replace
import time

import numpy as np

from mobilerua.perception.mapping.common.spatial import OccupancyMap
from mobilerua.perception.mapping.torch_layered_bev import TorchBodyHeightCircles
from mobilerua.perception.mapping.common.torch_layered_bev import TorchLayeredBEV
from mobilerua.planning.navigation.common.navigation_reference import shift_pose


class DenseMapProjection:
    def __init__(self,kin,geometry,config,*,device,resolution,margin=.01,
                 minimum_component_voxels=8,ignore_unknown=True,planner_backend='cuda',max_body_radius=.40,
                 fixed_body_radius=.40,reference_offset_xy=(0.,0.),semantic_only=False):
        self.reference_offset_xy=np.asarray(reference_offset_xy,float)
        self.semantic_only=bool(semantic_only)
        self.body=None if self.semantic_only else TorchBodyHeightCircles(kin,geometry,resolution=.05,margin=margin,
            max_radius=max_body_radius,device=device,fixed_radius=fixed_body_radius,
            center_offset_xy=self.reference_offset_xy)
        self.bev=TorchLayeredBEV(device=device,minimum_component_voxels=minimum_component_voxels)
        self.grid=OccupancyMap(replace(config),ignore_unknown=ignore_unknown,configuration_space=True)
        self.resolution=np.asarray(resolution,float)
        self.planner=None
        if planner_backend=='cuda':
            from mobilerua.planning.navigation.common.cuda_grid_planner import CudaGridPlanner
            self.planner=CudaGridPlanner(device=device)

    def __call__(self,snapshot,capture,base,revision):
        began=time.perf_counter()
        pose=shift_pose(np.r_[base[:2,3],np.arctan2(base[1,0],base[0,0])],self.reference_offset_xy)
        if self.semantic_only:
            raw=self.bev.project_raw_map(snapshot['device_geometry'],self.resolution,self.grid,pose)
            return dict(raw=raw,semantic_only=True,bev_report=dict(self.bev.report),
                compute_seconds=time.perf_counter()-began)
        radii=self.body.update(capture['obs']['proprio'])
        raw,navigation=self.bev.project_maps(snapshot['device_geometry'],self.resolution,
            self.grid,radii,revision,pose)
        self.grid.grid[:]=navigation;self.grid.updates+=1
        planner=None
        if self.planner is not None:
            self.planner.prepare(self.grid);planner=self.planner.prepared()
        return dict(raw=raw,navigation=navigation,body_key=self.body._key,
            radii=dict(radii),body_report=dict(self.body.report),
            body_transforms=self.body._transforms,bev_report=dict(self.bev.report),
            planner=planner,compute_seconds=time.perf_counter()-began)
