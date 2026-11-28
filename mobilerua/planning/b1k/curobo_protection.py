"""Planar chassis protection represented in native cuRobo collision space.

The original 3-D world and physical collision spheres stay unchanged. A
separate plane below the observed floor carries the XY obstacle projection;
one virtual sphere on that plane supplies the chassis-centred disk constraint
to the same native optimizers/checkers. It is never simulator geometry.
"""
from pathlib import Path
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np

from mobilerua.robots.r1_pro.kinematics import URDFKinematics
from mobilerua.robots.r1_pro.common.kinematics import _rpy
from mobilerua.planning.navigation.navigation_reference import footprint_center


PROTECTION_LINK='navigation_protection_link'
PROTECTION_PLANE_KEY=-16
PROTECTION_PLANE_Z=(PROTECTION_PLANE_KEY+.5)*.05
RESERVED_Z_CELLS=32
PROTECTION_HEIGHT_RANGE=(.04,1.4)


def protection_radius(value):
    if isinstance(value,(bool,np.bool_)) or not np.isfinite(value) or not 0.<=value<=1.:
        raise ValueError('Navigation protection radius must be finite and in [0, 1] metres')
    return float(value)


@lru_cache(maxsize=8)
def _chassis_geometry(urdf_path):
    """Use the same public chassis/wheel visual AABB as navigation_reference."""
    source=Path(urdf_path);geometry=[]
    for link in ET.parse(source).getroot().findall('link'):
        name=link.get('name','')
        if name!='base_link' and not name.startswith(('steer_motor_link','wheel_motor_link')):continue
        for visual in link.findall('visual'):
            mesh=visual.find('geometry/mesh')
            if mesh is None:continue
            path=Path(mesh.get('filename',''))
            if not path.is_absolute():path=source.parent/path
            if path.suffix.lower()!='.obj':raise ValueError('Public chassis visuals must be OBJ meshes')
            vertices=[]
            with path.open() as stream:
                for line in stream:
                    fields=line.split()
                    if fields and fields[0]=='v':vertices.append([float(v) for v in fields[1:4]])
            vertices=np.asarray(vertices)*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            origin=visual.find('origin')
            if origin is not None:
                vertices=vertices@_rpy(np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).T
                vertices+=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            geometry.append((name,vertices))
    return geometry


def chassis_center(urdf_path):
    return footprint_center(URDFKinematics(urdf_path),_chassis_geometry(str(urdf_path)))


def chassis_height_range(urdf_path):
    """The 40cm disk protects the chassis height; upper geometry stays 3-D."""
    kin=URDFKinematics(urdf_path)
    clouds=[]
    for link,vertices in _chassis_geometry(str(urdf_path)):
        tf=kin.fk(link,{})
        clouds.append(vertices@tf[:3,:3].T+tf[:3,3])
    return (.04,float(max(p[:,2].max() for p in clouds)))
