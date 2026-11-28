"""Voxel boxes intersected by observed triangles, without geometric padding."""
import torch


@torch.no_grad()
def triangle_surface_keys(vertices, faces, resolution=.05, *, chunk_size=8192):
    """Use the triangle/box separating-axis test on bounded candidate chunks.

    Boxes include their boundary, so a surface exactly on a shared face belongs
    to both touching boxes. Unknown space and triangle bounding-box corners are
    not filled. All tensor work stays on the source geometry's device.
    """
    vertices=vertices.reshape(-1,3)
    if not vertices.numel() or not faces.numel():
        return torch.empty((0,3),dtype=torch.long,device=vertices.device)
    triangles=vertices.double()[faces.long().reshape(-1,3)]
    lower=torch.ceil(triangles.amin(1)/resolution).long()-1
    upper=torch.floor(triangles.amax(1)/resolution).long()
    spans=upper-lower+1
    counts=spans.prod(-1);ends=counts.cumsum(0);begins=ends-counts
    edges=triangles[:,[1,2,0]]-triangles[:,[0,1,2]]
    basis=torch.eye(3,device=vertices.device,dtype=triangles.dtype)
    normals=torch.linalg.cross(edges[:,0],edges[:,1])[:,None]
    cross_axes=torch.linalg.cross(edges[:,:,None,:],basis[None,None,:,:]).reshape(-1,9,3)
    axes=torch.cat((basis.expand(len(triangles),-1,-1),normals,cross_axes),1)
    occupied=[];total=int(ends[-1])
    for start in range(0,total,chunk_size):
        linear=torch.arange(start,min(start+chunk_size,total),device=vertices.device)
        owner=torch.searchsorted(ends,linear,right=True)
        offset=linear-begins[owner];size=spans[owner]
        local=torch.stack((offset//(size[:,1]*size[:,2]),
            (offset//size[:,2])%size[:,1],offset%size[:,2]),-1)
        keys=lower[owner]+local
        relative=triangles[owner]-(keys.double()+.5)[:,None,:]*resolution
        directions=axes[owner]
        projections=torch.einsum('nvc,nac->nva',relative,directions)
        radius=directions.abs().sum(-1)*(resolution/2.)
        overlap=((projections.amin(1)<=radius)&(projections.amax(1)>=-radius)).all(-1)
        occupied.append(keys[overlap])
    return torch.unique(torch.cat(occupied),dim=0)


def rows_in_keys(rows, keys):
    """Exact integer-key membership with no coordinate-range assumptions."""
    _,inverse=torch.unique(torch.cat((rows,keys)),dim=0,return_inverse=True)
    marked=torch.zeros(len(rows)+len(keys),dtype=torch.bool,device=rows.device)
    marked[inverse[len(rows):]]=True
    return marked[inverse[:len(rows)]]
