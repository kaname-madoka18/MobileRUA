"""Constrained public-FK height candidates, never an execution/safety certificate."""
from __future__ import annotations
import math
import numpy as np


class TorsoHeightPlanner:
    MAX_STEP = .025
    FOLDED = {'left': [0., .45, 0., -1.8, 0., 0., 0.],
              'right': [0., -.45, 0., -1.8, 0., 0., 0.]}
    MINIMUM_FOLDED = {'left': [0., .45, 0., -2., 0., 0., 0.],
                      'right': [0., -.45, 0., -2., 0., 0., 0.]}

    def __init__(self, kin, urdf_path=None):
        self.kin = kin
        self.urdf_path = urdf_path

    @staticmethod
    def _read(proprio):
        q = np.asarray(proprio, dtype=float)
        if q.shape != (65,) or not np.isfinite(q).all():
            raise ValueError('Expected finite 61-dimensional proprioception')
        return {'trunk': q[57:61].copy(), 'left': q[3:11].copy(), 'right': q[30:38].copy()}

    def _map(self, p):
        out = dict(zip(self.kin.TRUNK_JOINTS, p['trunk']))
        for arm in ('left', 'right'):
            out.update(zip(self.kin.ARM_JOINTS[arm], p[arm]))
        return out

    def height(self, proprio):
        return float(self.kin.fk('torso_link4', self._map(self._read(proprio)))[2, 3])

    def _nodes(self, trunk):
        qm = dict(zip(self.kin.TRUNK_JOINTS, trunk))
        return np.array([self.kin.fk('torso_link'+str(i), qm)[:3, 3] for i in range(1, 5)])

    def _geometry_error(self, p):
        qm = self._map(p)
        for name, value in qm.items():
            j = self.kin.joints[name]
            if not j.lower-1e-8 <= value <= j.upper+1e-8:
                return 'Public URDF joint limit: '+name
        nodes = self._nodes(p['trunk'])
        # Small conservative link proxies supplement, not replace, full-body
        # environment checking. Attachment links are intentionally not tested
        # against their own torso attachment.
        samples = {}
        for arm in ('left', 'right'):
            pts = [self.kin.fk(self.kin.joints[j].child, qm)[:3, 3]
                   for j in self.kin.ARM_JOINTS[arm]]
            pts.append(self.kin.eef_fk(arm, p['trunk'], p[arm])[:3, 3])
            xyz = np.concatenate([a[None, :]+np.linspace(0, 1, 9)[:, None]*(b-a)
                                  for a, b in zip(pts[2:-1], pts[3:])])
            samples[arm] = xyz
            if xyz[:, 2].min() < .07:
                return arm+' arm proxy below ground clearance'
            chassis = ((np.abs(xyz[:, 0]) < .36) & (np.abs(xyz[:, 1]) < .38)
                       & (xyz[:, 2] < .41))
            if chassis.any():
                return arm+' arm proxy intersects conservative chassis box'
            # Distal links versus central upright body axis (shoulder links excluded).
            distal = np.concatenate([a[None, :]+np.linspace(0, 1, 9)[:, None]*(b-a)
                                    for a, b in zip(pts[4:-1], pts[5:])])
            axis = self.kin.fk('torso_link4', qm)[:3, 2]
            a, b = nodes[3], nodes[3]+axis*.35
            t = np.clip((distal-a)@(b-a)/np.dot(b-a, b-a), 0, 1)
            if np.linalg.norm(distal-a-t[:, None]*(b-a), axis=1).min() < .14:
                return arm+' distal arm proxy intersects torso'
        if np.linalg.norm(samples['left'][:, None]-samples['right'][None, :], axis=2).min() < .09:
            return 'Opposite arm proxies intersect'
        return None

    def _urdf(self):
        from pathlib import Path
        if self.urdf_path is not None: return Path(self.urdf_path)
        from mobilerua.robots.r1_pro.paths import robot_urdf
        return robot_urdf()

    def plan(self, proprio, mode='half', reference_height_m=None):
        result = dict(status='unsupported',mode=mode,initial_height_m=None,
                      requested_height_m=None,target_height_m=None,minimum_height_m=None,
                      postures=[],reason='',physically_verified=False,
                      execution_profile='continuous_time_v1' if mode=='half' else 'measured_waypoints_v1',
                      phase_end_indices=[],
                      bounds_scope='sampled public-visual/COM screened symmetric fold family; not hardware/global limits',
                      normalized_fraction=.5 if mode=='half' else 0.,
                      constraints={'max_joint_step_rad':.025,'family':'[s,-2*s,-s-pitch,yaw], s in [0,1.30]',
                                   'support_proxy_margin_m':.01,'scope':'no global optimum or dynamic stability proof; retain environment/held checks'})
        try:
            p=self._read(proprio)
            if mode not in ('half','minimum'): raise ValueError('Unknown height mode')
            initial=self.height(proprio)
            reference=initial if reference_height_m is None else float(reference_height_m)
            if not math.isfinite(reference) or reference<=0: raise ValueError('Invalid reference height')
            result.update(initial_height_m=initial,reference_height_m=reference)
            pitch=float(p['trunk'][0]+p['trunk'][1]-p['trunk'][2])
            if abs(pitch)>.50: raise ValueError('Upper pitch outside supported preparation range; recover upright with fresh local evidence')
            family_pitch=pitch if abs(pitch)<=.30 else 0.
            yaw=float(p['trunk'][3])
            urdf=self._urdf()
            base=diagnose_visual_geometry(self.kin,urdf,p)
            baseline={tuple(o['links']):o['intersection_inscribed_radius_m'] for o in base['visual_hull_overlaps']}
            allowed_attachments={('torso_link4',a+'_arm_link1') for a in ('left','right')} | {(a+'_arm_link5',a+'_arm_link7') for a in ('left','right')}
            if any(pair not in allowed_attachments for pair in baseline):
                raise ValueError('Initial visual hull has non-attachment overlap; cannot establish candidate family')
            result['geometry_evidence']={'collision_meshes_missing':base['collision_meshes_missing'],
                'baseline_attachment_overlaps':base['visual_hull_overlaps'],'limitations':base['limitations']}
            min_margin=math.inf; count=0
            def screen(node):
                nonlocal min_margin,count
                error=self._geometry_error(node)
                if error: raise ValueError(error)
                report=diagnose_visual_geometry(self.kin,urdf,node);count+=1
                for overlap in report['visual_hull_overlaps']:
                    pair=tuple(overlap['links'])
                    if overlap['intersection_inscribed_radius_m']>baseline.get(pair,0.)+1e-5:
                        raise ValueError('New/increased visual convex hull overlap: '+str(pair))
                margin=report['wheel_axis_support_margin_m'];min_margin=min(min_margin,margin)
                if margin<.01: raise ValueError('Public mass COM outside conservative wheel-axis support margin')
                if any(bounds[0][2]<0 for name,bounds in report['visual_bounds_base_m'].items() if name!='base_link'):
                    raise ValueError('Public visual link geometry below base ground plane')
            screen(p)
            def family(s): return np.array([s,-2*s,-s-family_pitch,yaw])
            preparation = self.MINIMUM_FOLDED if mode=='minimum' else self.FOLDED
            result['preparation_id'] = 'minimum_compact_elbow_2_0' if mode=='minimum' else 'startup_normal_elbow_1_8'
            result['preparation_posture'] = {a:list(v) for a,v in preparation.items()}
            folded={a:np.array(v) for a,v in preparation.items()}
            high=family(0.);low=family(1.30)
            # q2 is the fastest joint, so ds<=.0125 ensures <=.025rad sampling.
            for parameter in np.linspace(0,1.30,105): screen(dict(folded,trunk=family(parameter)))
            minimum=float(self._nodes(low)[3,2]); maximum=float(self._nodes(high)[3,2])
            requested=(minimum+maximum)/2 if mode=='half' else minimum
            result.update(minimum_height_m=minimum,maximum_height_m=maximum,
                          range_min_height_m=minimum,range_max_height_m=maximum,
                          requested_height_m=requested)
            if initial<=requested+1e-7:
                goal=p['trunk'].copy();path=[]
            else:
                lo,hi=0.,1.30
                for _ in range(50):
                    mid=(lo+hi)/2
                    if self._nodes(family(mid))[3,2]>requested: lo=mid
                    else: hi=mid
                goal=family(hi);path=[];current={k:v.copy() for k,v in p.items()}
                def append_to(target):
                    nonlocal current
                    n=int(np.ceil(max(np.max(np.abs(target[k]-current[k])) for k in current)/.025))
                    origin=current
                    for i in range(1,n+1):
                        node={k:origin[k]+(target[k]-origin[k])*(i/n) for k in current}
                        screen(node);path.append({k:v.tolist() for k,v in node.items()})
                    current={k:v.copy() for k,v in target.items()}
                    if n:
                        result['phase_end_indices'].append(len(path))
                append_to(dict(folded,trunk=p['trunk'].copy()))
                if family_pitch!=pitch:
                    upright=p['trunk'].copy();upright[2]+=pitch
                    append_to(dict(folded,trunk=upright))
                append_to(dict(folded,trunk=goal))
            result.update(status='planned',target_height_m=float(self._nodes(goal)[3,2]),
                          target_trunk=goal.tolist(),postures=path,
                          already_satisfied=initial<=requested+1e-7,
                          head_camera_before=self.kin.camera_fk('head',p['trunk']).tolist(),
                          head_camera_after=self.kin.camera_fk('head',goal).tolist(),
                          reason='Numerical candidate only; actual stable FK and fresh observations required')
            result['geometry_evidence'].update(screened_samples=count,minimum_support_proxy_margin_m=min_margin)
        except (ValueError,TypeError,KeyError,IndexError,FloatingPointError,OSError) as exc:
            result.update(status='unsupported',postures=[],reason=str(exc),
                          recovery_guidance='Do not bypass environment or held checks; obtain fresh local observations and restore a supported upright posture before retrying.')
        return result


from functools import lru_cache

@lru_cache(maxsize=4)
def _visual_model(urdf_path):
    from pathlib import Path
    import xml.etree.ElementTree as ET
    from scipy.spatial import ConvexHull
    from mobilerua.robots.r1_pro.common.kinematics import _rpy
    path = Path(urdf_path); root = ET.parse(path).getroot()
    selected = {'base_link', *(f'torso_link{i}' for i in range(1, 5)),
                *(f'{a}_arm_link{i}' for a in ('left', 'right') for i in range(1, 8)),
                'left_gripper_link', 'right_gripper_link'}
    meshes={}; inertials=[]; missing=[]
    for node in root.findall('link'):
        name=node.get('name'); inertial=node.find('inertial')
        if inertial is not None:
            origin=inertial.find('origin')
            xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            inertials.append((name,float(inertial.find('mass').get('value')),xyz))
        if name not in selected: continue
        for c in node.findall('collision/geometry/mesh'):
            if not (path.parent/c.get('filename')).exists(): missing.append(c.get('filename'))
        points=[]
        for visual in node.findall('visual'):
            mesh=visual.find('geometry/mesh')
            if mesh is None: continue
            f=path.parent/mesh.get('filename')
            v=np.array([[float(x) for x in line.split()[1:4]] for line in f.read_text().splitlines() if line.startswith('v ')])
            v*=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            origin=visual.find('origin')
            if origin is not None:
                v=v@_rpy(np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).T
                v+=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            points.append(v)
        if points:
            v=np.concatenate(points); h=ConvexHull(v)
            meshes[name]=(v[h.vertices],h.equations)
    if set(meshes)!=selected: raise ValueError('Required public visual geometry missing')
    return meshes,inertials,missing


@lru_cache(maxsize=4096)
def _pair_overlap(urdf_path, a, b, relative_key):
    from scipy.optimize import linprog
    source,_,_=_visual_model(urdf_path)
    ae=source[a][1]; be=source[b][1]; tf=np.asarray(relative_key).reshape(4,4)
    normals=be[:,:3]@tf[:3,:3].T
    transformed=np.c_[normals,be[:,3]-normals@tf[:3,3]]
    eq=np.concatenate([ae,transformed]); normals=eq[:,:3]
    r=linprog([0.,0.,0.,-1.],A_ub=np.c_[normals,np.linalg.norm(normals,axis=1)],b_ub=-eq[:,3],bounds=[(None,None)]*4,method='highs')
    if not r.success: raise ValueError('Visual hull intersection solver failed')
    return float(r.x[3])


def diagnose_visual_geometry(kin, urdf_path, posture):
    """Visual hull screening only; overlap is not exact mesh collision proof."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    qm=TorsoHeightPlanner(kin)._map(posture)
    source,inertials,missing=_visual_model(str(urdf_path))
    meshes={}; transforms={}; mass=0.; moment=np.zeros(3)
    for name,m,xyz in inertials:
        tf=kin.fk(name,qm); mass+=m; moment+=m*(tf[:3,:3]@xyz+tf[:3,3])
    for name,(v,eq) in source.items():
        tf=kin.fk(name,qm); transforms[name]=tf; xyz=v@tf[:3,:3].T+tf[:3,3]
        normals=eq[:,:3]@tf[:3,:3].T
        equations=np.c_[normals,eq[:,3]-normals@tf[:3,3]]
        meshes[name]=(xyz.min(0),xyz.max(0),equations)
    overlaps=[]; names=list(meshes)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            if any((j.parent==a and j.child==b) or (j.parent==b and j.child==a) for j in kin.joints.values()): continue
            amin,amax,ae=meshes[a];bmin,bmax,be=meshes[b]
            if np.any(amax<bmin) or np.any(bmax<amin): continue
            ta,tb=transforms[a],transforms[b]
            relative=np.eye(4);relative[:3,:3]=ta[:3,:3].T@tb[:3,:3]
            relative[:3,3]=ta[:3,:3].T@(tb[:3,3]-ta[:3,3])
            radius=_pair_overlap(str(urdf_path),a,b,tuple(relative.round(10).ravel()))
            if radius>1e-6: overlaps.append({'links':[a,b],'intersection_inscribed_radius_m':radius})
    com=moment/mass
    wheels=np.array([kin.fk('wheel_motor_link'+str(i),qm)[:2,3] for i in (1,2,3)])
    eq=ConvexHull(wheels).equations
    support_margin=float(np.min(-(eq[:,:2]@com[:2]+eq[:,2])))
    return {'physically_verified':False,'collision_meshes_missing':list(missing),
            'visual_hull_overlaps':overlaps,'mass_kg':mass,'public_model_com_base_m':com.tolist(),
            'wheel_axis_support_margin_m':support_margin,'wheel_axis_triangle_xy':wheels.tolist(),
            'visual_bounds_base_m':{n:[v[0].tolist(),v[1].tolist()] for n,v in meshes.items()},
            'limitations':'Visual hull screening, adjacent attachments excluded. Baseline overlap not proof of safety. Wheel-axis projected COM is not dynamic/contact support proof. No environment/held-object test.'}
