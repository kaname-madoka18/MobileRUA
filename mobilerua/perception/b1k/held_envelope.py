"""Observed carried surfaces in EEF coordinates; no scene identities or GT poses."""
import numpy as np


def observed_envelopes(depth,intrinsic,base_from_camera,raw_body_mask,kin,proprio,holding,*,device,radius=.30,
                       static_world_keys=None,map_from_base=None):
    import torch
    import torch.nn.functional as functional
    flags=np.asarray(holding,bool)
    if flags.shape!=(2,):raise ValueError('Expected two holding flags')
    if not flags.any():return []
    q=np.asarray(proprio,float);d=torch.as_tensor(depth,device=device,dtype=torch.float32)
    valid=torch.isfinite(d)&(d>.1)&(d<8.)&~torch.as_tensor(raw_body_mask,device=device,dtype=torch.bool)
    y,x=torch.where(valid)
    rays=torch.stack((x,y,torch.ones_like(x)),-1).float()@torch.linalg.inv(torch.as_tensor(intrinsic,device=device,dtype=torch.float32)).T
    points=rays*(d[y,x]/rays[:,2])[:,None]
    camera=torch.as_tensor(base_from_camera,device=device,dtype=torch.float32)
    points=points@camera[:3,:3].T+camera[:3,3]
    envelopes=[]
    for arm,on in zip(('left','right'),flags):
        if not on:continue
        eef=kin.eef_fk(arm,q[57:61],q[3:11] if arm=='left' else q[30:38])
        tf=torch.as_tensor(eef,device=device,dtype=torch.float32)
        local=(points-tf[:3,3])@tf[:3,:3]
        inside=local.square().sum(-1)<=radius**2
        local=local[inside]
        if len(local)<12:continue
        rejected=0
        if static_world_keys is not None and map_from_base is not None and len(static_world_keys):
            world=torch.as_tensor(map_from_base,device=device,dtype=torch.float32)
            measured=points[inside]@world[:3,:3].T+world[:3,3]
            point_keys=torch.floor(measured/.05).long()
            static=torch.as_tensor(static_world_keys,device=device,dtype=torch.long)
            keys,inverse=torch.unique(torch.cat((static,point_keys)),dim=0,return_inverse=True)
            occupied=torch.zeros(len(keys),device=device,dtype=torch.bool)
            occupied[inverse[:len(static)]]=True
            foreground=~occupied[inverse[len(static):]]
            rejected=int((~foreground).sum())
            local=local[foreground]
            if len(local)<12:continue
        # Keep the connected surface nearest the grasp, excluding other nearby
        # furniture. All backprojection, component growth and fitting stay on
        # the selected GPU; only the final small envelope leaves the device.
        keys=torch.floor(local/.025).long()+16
        grid=torch.zeros((32,32,32),device=device,dtype=torch.bool)
        grid[keys[:,0],keys[:,1],keys[:,2]]=True
        seed=keys[local.square().sum(-1).argmin()]
        reached=torch.zeros_like(grid);reached[seed[0],seed[1],seed[2]]=True
        for _ in range(32):
            reached=(functional.max_pool3d(reached.float()[None,None],3,stride=1,padding=1)[0,0]>0)&grid
        selected=local[reached[keys[:,0],keys[:,1],keys[:,2]]]
        if len(selected)<12:continue
        # One enclosing ball fills the empty space between a thin payload and
        # its wrist. Cover the observed component with at most 32 local balls
        # instead; every observed point remains covered, without a solid blob.
        cell=.025
        while True:
            groups,inverse=torch.unique(torch.floor(selected/cell).long(),dim=0,return_inverse=True)
            if len(groups)<=32:break
            cell*=2
        count=len(groups);index=inverse[:,None].expand(-1,3)
        low=torch.full((count,3),float('inf'),device=device)
        high=torch.full((count,3),-float('inf'),device=device)
        low.scatter_reduce_(0,index,selected,reduce='amin',include_self=True)
        high.scatter_reduce_(0,index,selected,reduce='amax',include_self=True)
        centers=(low+high)/2
        distances=torch.linalg.vector_norm(selected-centers[inverse],dim=-1)
        radii=torch.full((count,),.0125,device=device)
        radii.scatter_reduce_(0,inverse,distances,reduce='amax',include_self=True)
        values=torch.cat((centers,radii[:,None]),-1).cpu().tolist()
        for center_x,center_y,center_z,extent in values:
            envelopes.append(dict(arm=arm,center=[center_x,center_y,center_z],radius=extent,
                source='observed_depth_grasp_component',observed_surface_only=True,
                samples=len(selected),search_radius_m=float(radius),
                representation='local_sphere_cover',sphere_count=count,
                static_background_samples_rejected=rejected))
    return envelopes
