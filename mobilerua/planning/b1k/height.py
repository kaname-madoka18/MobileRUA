"""Primitive torso preparation with native cuRobo collision authority."""
import math
import numpy as np
from mobilerua.manipulation.b1k.torso_height import TorsoHeightPlanner


class NativeHeightPlanner(TorsoHeightPlanner):
    # Half/startup uses the same clearance arms as home and travel. The
    # explicit minimum lowering retains temporary compact clearance, not home.
    from mobilerua.robots.r1_pro.rest_posture import HOME_ARMS
    FOLDED={arm:list(values) for arm,values in HOME_ARMS.items()}

    def __init__(self,kin,nav):
        super().__init__(kin);self.nav=nav

    def plan(self,proprio,mode='half',reference_height_m=None,*,lean_forward_degrees=None):
        result=dict(status='unsupported',mode=mode,postures=[],phase_end_indices=[],
            requested_height_m=None,target_height_m=None,physically_verified=False,
            execution_profile='continuous_time_v1',
            bounds_scope='public URDF symmetric fold family; actual path native-cuRobo checked',
            collision_authority='curobo_v2',normalized_fraction=.5 if mode=='half' else 0.)
        try:
            p=self._read(proprio);q=np.asarray(proprio,float).copy()
            if mode not in ('half','minimum'):raise ValueError('Unknown height mode')
            initial=self.height(q);initial_pitch=float(sum(p['trunk'][:2])-p['trunk'][2])
            pitch=initial_pitch
            if abs(pitch)>.5:raise ValueError('Upper pitch outside supported preparation range')
            pitch=pitch if abs(pitch)<=.3 else 0.
            if lean_forward_degrees is not None:
                if (mode!='minimum' or isinstance(lean_forward_degrees,bool)
                        or not math.isfinite(float(lean_forward_degrees))
                        or not 0<=float(lean_forward_degrees)<=28):
                    raise ValueError('Forward lean requires minimum and 0..28 degrees')
                pitch=math.radians(float(lean_forward_degrees))
            result['requested_lean_forward_degrees']=lean_forward_degrees
            yaw=float(p['trunk'][3])
            def family(s):return np.array([s,-2*s,-s-pitch,yaw])
            # Explicit floor preparation can use the remaining public joint
            # range. Keep every joint 0.01 rad inside its URDF limit; the
            # unchanged native body sweep still decides actual feasibility.
            fold_limit=1.3
            if lean_forward_degrees is not None:
                joints=self.kin.joints
                fold_limit=min(1.39,joints['torso_joint1'].upper-.01,
                    (-joints['torso_joint2'].lower-.01)/2,
                    -joints['torso_joint3'].lower-pitch-.01)
                if not math.isfinite(fold_limit) or fold_limit<1.3:
                    raise ValueError('Public joint limits do not support explicit floor fold')
            result['symmetric_fold_limit_rad']=fold_limit
            minimum=float(self._nodes(family(fold_limit))[3,2]);maximum=float(self._nodes(family(0.))[3,2])
            requested=(minimum+maximum)/2 if mode=='half' else minimum
            if not all(math.isfinite(v) for v in (initial,minimum,maximum,requested)):
                raise ValueError('Nonfinite public height family')
            result.update(initial_height_m=initial,minimum_height_m=minimum,maximum_height_m=maximum,
                range_min_height_m=minimum,range_max_height_m=maximum,requested_height_m=requested,
                reference_height_m=initial if reference_height_m is None else float(reference_height_m))
            client=self.nav.curobo_client;client.sync(self.nav);pose=np.asarray(self.nav.pose).tolist()
            checked=client.call('check',proprio=q.tolist(),poses=[pose])
            if checked['status']!='clear':raise ValueError('Initial native height configuration blocked: '+str(checked))
            target=p['trunk'].copy();path=[];phases=[]
            def append_to(target_q):
                nonlocal q
                count=max(1,int(np.ceil(np.max(abs(target_q-q))/self.MAX_STEP)))
                old=q.copy()
                for f in np.linspace(0.,1.,count+1)[1:]:
                    v=old+f*(target_q-old)
                    path.append(dict(trunk=v[57:61].tolist(),left=v[3:11].tolist(),right=v[30:38].tolist()))
                q=target_q.copy()
            needs_change=(initial>requested+1e-7 or (lean_forward_degrees is not None
                and abs(pitch-initial_pitch)>.003))
            if needs_change:
                lo,hi=0.,fold_limit
                for _ in range(50):
                    mid=(lo+hi)/2
                    if self._nodes(family(mid))[3,2]>requested:lo=mid
                    else:hi=mid
                target=family(hi)
                folded=self.MINIMUM_FOLDED if mode=='minimum' else self.FOLDED
                for arm,sl in [('left',slice(3,11)),('right',slice(30,38))]:
                    if np.max(abs(q[sl]-folded[arm]))<.003:continue
                    planned=client.call('arm_plan',arm=arm,goal_joints=folded[arm],proprio=q.tolist(),pose=pose)
                    if planned['status']!='planned':raise ValueError('Native '+arm+' height preparation blocked: '+str(planned))
                    for angles in planned['trajectory']:
                        next_q=q.copy();next_q[sl]=angles;append_to(next_q)
                    phases.append(len(path))
                next_q=q.copy();next_q[57:61]=target;append_to(next_q);phases.append(len(path))
            if path:
                qs=np.repeat(np.asarray(proprio,float)[None],len(path),axis=0)
                for i,v in enumerate(path):qs[i,57:61]=v['trunk'];qs[i,3:11]=v['left'];qs[i,30:38]=v['right']
                checked=client.call('check',proprio=qs.tolist(),poses=[pose]*len(path))
                if checked['status']!='clear':raise ValueError('Native torso preparation sweep blocked: '+str(checked))
            result.update(status='planned',postures=path,phase_end_indices=phases,
                target_trunk=target.tolist(),target_height_m=float(self._nodes(target)[3,2]),
                target_upper_pitch_degrees=math.degrees(float(target[0]+target[1]-target[2])),
                already_satisfied=not needs_change,native_check=checked,
                reason='Native arm trajectories and complete torso sweep checked; measured stability still required')
        except (ValueError,RuntimeError,KeyError,TypeError) as error:
            result.update(status='unsupported',postures=[],reason=str(error))
        return result
