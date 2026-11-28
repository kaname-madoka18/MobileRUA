"""Sampled arm self-intersection checks using public G1 collision primitives.

No scene geometry, object identities, safety inflation or task-specific limits.
Only public arm-to-arm primitive pairs and native robot filters are used.
Torso/head/environment admission is unchanged by this focused repair.
"""
from functools import lru_cache
import json
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from mobilerua.robots.agibot_g1.model import ASSETS

SCOPE = 'public_g1_arm_pair_primitives'
NUMERICAL_EPS_M = 1e-5


@lru_cache(maxsize=1)
def geometry(include_body=False):
    spec=json.loads((ASSETS/'robot_self_primitives.json').read_text())
    filters=json.loads((ASSETS/'robot_self_collision_filters.json').read_text())
    excluded={frozenset(pair) for pair in filters['filtered_link_pairs']}
    shapes=[]
    angles=np.arange(64)*2*np.pi/64
    for item in spec['geometry']:
        if not item['body'].startswith(('arm_','body_','head_') if include_body else ('arm_',)):continue
        size=item['size']
        if item['type']=='box':
            points=np.array([[x,y,z] for x in (-size[0],size[0])
                for y in (-size[1],size[1]) for z in (-size[2],size[2])])
        elif item['type']=='cylinder':
            points=np.column_stack((np.tile(size[0]*np.cos(angles),2),
                np.tile(size[0]*np.sin(angles),2),np.repeat([-size[1],size[1]],64)))
        elif item['type']=='sphere':
            radius=size[0];points=[[0,0,-radius],[0,0,radius]]
            for polar in np.arange(1,32)*np.pi/32:
                points.extend(np.column_stack((radius*np.sin(polar)*np.cos(angles),
                    radius*np.sin(polar)*np.sin(angles),np.full(64,radius*np.cos(polar)))))
            points=np.asarray(points)
        else:raise ValueError('Unsupported public collision primitive: '+item['type'])
        points=points@Rotation.from_quat(item['quat'],scalar_first=True).as_matrix().T+item['pos']
        planes=np.unique(np.round(ConvexHull(points).equations,10),axis=0)
        shapes.append(dict(name=item['name'],link=item['body'],points=points,planes=planes))
    indices={s['name']:i for i,s in enumerate(shapes)}
    pairs=[(indices[a],indices[b]) for a,b in spec['pairs'] if a in indices and b in indices
        and frozenset((shapes[indices[a]]['link'],shapes[indices[b]]['link'])) not in excluded]
    return shapes,pairs


class SelfCollision:
    def __init__(self,model,include_body=False):
        self.model=model
        self.shapes,pairs=geometry(include_body)
        self.scope='public_g1_arm_torso_head_primitives' if include_body else SCOPE
        adjacent={frozenset((j.parent,j.child))for j in model.tree.joints.values()}
        self.pairs=[(i,j)for i,j in pairs if self.shapes[i]['link']!=self.shapes[j]['link']
            and frozenset((self.shapes[i]['link'],self.shapes[j]['link']))not in adjacent]

    def overlaps(self,joints):
        world=[]
        poses={s['link']:self.model.tree.fk(s['link'],joints)for s in self.shapes}
        for shape in self.shapes:
            pose=poses[shape['link']];vertices=shape['points']@pose[:3,:3].T+pose[:3,3]
            normals=shape['planes'][:,:3]@pose[:3,:3].T
            offsets=shape['planes'][:,3]-normals@pose[:3,3]
            world.append((vertices.min(0),vertices.max(0),normals,offsets))
        collisions={}
        for i,j in self.pairs:
            if np.any(np.minimum(world[i][1],world[j][1])-np.maximum(world[i][0],world[j][0])<=0):continue
            normals=np.vstack((world[i][2],world[j][2]));offsets=np.r_[world[i][3],world[j][3]]
            solution=linprog([0,0,0,-1],A_ub=np.column_stack((normals,np.ones(len(normals)))),
                b_ub=-offsets,bounds=[(None,None)]*4,method='highs')
            if not solution.success:raise RuntimeError('Public robot intersection solve failed: '+solution.message)
            radius=float(solution.x[3])
            if radius>NUMERICAL_EPS_M:
                key=(self.shapes[i]['name'],self.shapes[j]['name'])
                collisions[key]=dict(links=[self.shapes[i]['link'],self.shapes[j]['link']],
                    overlap_radius_m=radius)
        return collisions

    def path(self,joints,names,positions):
        """Allow an existing overlap to decrease; reject new/deeper intersections."""
        previous=self.overlaps(joints)
        for index,position in enumerate(positions):
            candidate=dict(joints,**dict(zip(names,position)))
            current=self.overlaps(candidate)
            for pair,contact in current.items():
                prior=previous.get(pair,{}).get('overlap_radius_m',0.)
                if contact['overlap_radius_m']>prior+NUMERICAL_EPS_M:
                    return dict(collision_scope=self.scope,sample_index=index,**contact,
                        shapes=list(pair),previous_overlap_radius_m=prior,
                        source='public robot geometry and joint positions',
                        guidance='Choose another IK seed or approach. If the task permits, explicitly request '
                            "orientation='free' or a different quaternion; explicit pose/path constraints are preserved.")
            previous=current
        return None


def rejection(collision):
    return 'Robot self-collision: '+', '.join(collision['links'])+'. '+collision['guidance']


def check_plan(model,joints,plan):
    if plan['status']!='planned':return plan
    collision=model.self_collision.path(joints,plan['joint_names'],plan['trajectory'])
    if collision:
        return dict(plan,status='unreachable',reason=rejection(collision),failure_stage='self_collision',
            failure_diagnostics=collision,collision_checking=True,collision_scope=SCOPE)
    return dict(plan,collision_checking=True,collision_scope=SCOPE)


class SelfCollisionError(ValueError):
    pass
