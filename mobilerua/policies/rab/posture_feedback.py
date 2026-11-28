"""Describe arm folding using current public joints and robot kinematics."""
from copy import deepcopy
import numpy as np

from mobilerua.robots.agibot_g1.model import ARMS,TCP


def articulation_feedback(session):
    if not session.fixed_base:return None
    observation=session.observation;model=session.model;arms={}
    for side,names in ARMS.items():
        links=[model.tree.joints[name].child for name in names]+[TCP[side]]
        points=[model.fk(observation,link,frame='base')[:3,3] for link in links]
        reach=float(np.linalg.norm(points[-1]-points[0]))
        length=sum(float(np.linalg.norm(b-a)) for a,b in zip(points,points[1:]))
        gradient={}
        for name in names[:4]:
            distances=[]
            for delta in (-.001,.001):
                sample=deepcopy(observation);sample['joints'][name]+=delta
                tcp=model.fk(sample,TCP[side],frame='base')[:3,3]
                shoulder=model.fk(sample,links[0],frame='base')[:3,3]
                distances.append(float(np.linalg.norm(tcp-shoulder)))
            gradient[name]=(distances[1]-distances[0])/.002
        arms[side]=dict(shoulder_base_m=points[0].tolist(),tcp_base_m=points[-1].tolist(),
            shoulder_to_tcp_m=reach,chain_length_m=length,reach_fraction=reach/length,
            proximal_reach_gradient_m_per_rad=gradient)
    return dict(source='current public joint positions and published robot kinematics',arms=arms,
        guidance='When an arm is tightly folded and its fingers are close to the upper arm or torso, '
            'use the current RGB and these kinematics to choose a small proximal-arm clearance movement '
            'before rotating the wrist or changing the gripper aperture. The gradient indicates which '
            'joint direction increases hand-to-shoulder distance. Preview the movement, keep wrist and '
            'gripper intent while creating clearance, then reobserve. Choose all targets from the '
            'current state and confirm clearance in the next observation.')
