"""Ray entry distances for public robot silhouettes, independent of depth scale."""
import numpy as np


def ray_entry(origin,directions,kind,size):
    origin=np.asarray(origin,float);directions=np.asarray(directions,float);size=np.asarray(size,float)
    missing=np.full(len(directions),np.inf)
    if kind=='box':
        if (abs(origin)<=size).all():return missing
        with np.errstate(divide='ignore',invalid='ignore'):
            a=(-size-origin)/directions;b=(size-origin)/directions
        parallel=abs(directions)<1e-12
        outside=parallel&(abs(origin)>size)
        low=np.where(parallel,-np.inf,np.minimum(a,b)).max(axis=1)
        high=np.where(parallel,np.inf,np.maximum(a,b)).min(axis=1)
        return np.where((low>0)&(high>=low)&~outside.any(axis=1),low,np.inf)
    if kind=='sphere':
        radius=size[0]
        if origin@origin<=radius**2:return missing
        along=directions@origin;discriminant=along**2-(origin@origin-radius**2)
        distance=-along-np.sqrt(np.maximum(discriminant,0))
        return np.where((discriminant>=0)&(distance>0),distance,np.inf)
    if kind!='cylinder':raise ValueError('Unknown public robot shape')
    radius,half=size
    if origin[:2]@origin[:2]<=radius**2 and abs(origin[2])<=half:return missing
    a=np.sum(directions[:,:2]**2,axis=1);b=2*(directions[:,:2]@origin[:2]);c=origin[:2]@origin[:2]-radius**2
    discriminant=b*b-4*a*c
    denominator=2*np.where(a>1e-12,a,1.)
    roots=[(-b-np.sqrt(np.maximum(discriminant,0)))/denominator,(-b+np.sqrt(np.maximum(discriminant,0)))/denominator]
    result=missing
    for distance in roots:
        z=origin[2]+distance*directions[:,2]
        valid=(discriminant>=0)&(a>1e-12)&(distance>0)&(abs(z)<=half)
        result=np.minimum(result,np.where(valid,distance,np.inf))
    for z in (-half,half):
        distance=(z-origin[2])/np.where(abs(directions[:,2])>1e-12,directions[:,2],1.)
        xy=origin[:2]+distance[:,None]*directions[:,:2]
        valid=(distance>0)&(abs(directions[:,2])>1e-12)&(np.sum(xy**2,axis=1)<=radius**2)
        result=np.minimum(result,np.where(valid,distance,np.inf))
    return result
