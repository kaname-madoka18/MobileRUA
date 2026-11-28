"""Explicit three-point tool geometry; no motion or physical grasp assertion.

The ordered-reference representation follows MobileRUA's frame conventions;
axes are supplied explicitly instead of mixing an X-approach reference frame
with a robot's Z-approach TCP.
"""
import numpy as np


def pose_from_points(finger_points, approach_point, *, approach_axis=2, closing_axis=0,
                     maximum_width=.12):
    points=np.asarray(finger_points,float);origin=np.asarray(approach_point,float)
    if points.shape!=(2,3)or origin.shape!=(3,)or not np.isfinite(points).all()or not np.isfinite(origin).all():
        raise ValueError('Expected two finite finger points and one approach point in metres')
    if approach_axis not in (0,1,2)or closing_axis not in (0,1,2)or approach_axis==closing_axis:
        raise ValueError('Tool approach and closing axes must be different')
    center=points.mean(axis=0);approach=center-origin;closing=points[1]-points[0]
    width=float(np.linalg.norm(closing))
    if not .005<=width<=maximum_width or np.linalg.norm(approach)<.01:
        raise ValueError('Degenerate reference points or infeasible reference width')
    approach/=np.linalg.norm(approach);closing-=approach*(closing@approach)
    if np.linalg.norm(closing)<.001:raise ValueError('Closing direction is parallel to approach')
    closing/=np.linalg.norm(closing)
    rotation=np.zeros((3,3));rotation[:,approach_axis]=approach;rotation[:,closing_axis]=closing
    remaining=({0,1,2}-{approach_axis,closing_axis}).pop()
    rotation[:,remaining]=np.cross(rotation[:,(remaining+1)%3],rotation[:,(remaining+2)%3])
    result=np.eye(4);result[:3,:3]=rotation;result[:3,3]=center
    return result,width


def lift_evidence(before_point,after_point,before_tcp,after_tcp,*,minimum_lift=.03,tolerance=.06):
    points=np.asarray([before_point,after_point,before_tcp,after_tcp],float)
    if points.shape!=(4,3)or not np.isfinite(points).all():raise ValueError('Nonfinite lift evidence')
    obj=points[1]-points[0];tcp=points[3]-points[2]
    error=float(np.linalg.norm(obj-tcp))
    return dict(grasp_verified=bool(obj[2]>=minimum_lift and tcp[2]>=minimum_lift and error<=tolerance),
        observed_object_delta_m=obj.tolist(),measured_tcp_delta_m=tcp.tolist(),
        tracking_error_m=error,minimum_lift_m=minimum_lift,tracking_tolerance_m=tolerance)


def release_evidence(before_point,after_point,before_tcp,after_tcp,*,minimum_retreat=.06,
                     stationary_tolerance=.03,separation_tolerance=.06):
    """A stationary object feature must depart from its former hand motion.

    Two agent-corresponded observations are required. A long object can be
    far from the TCP while still hooked on a finger, so distance alone is
    never release evidence. Rotation is included in the attached prediction.
    """
    points=np.asarray([before_point,after_point],float)
    before=np.asarray(before_tcp,float);after=np.asarray(after_tcp,float)
    if points.shape!=(2,3)or before.shape!=(4,4)or after.shape!=(4,4)or not all(
            np.isfinite(v).all()for v in (points,before,after)):
        raise ValueError('Expected finite release feature points and TCP transforms')
    attached=(after@np.linalg.inv(before)@np.r_[points[0],1.])[:3]
    retreat=float(np.linalg.norm(attached-points[0]))
    object_motion=float(np.linalg.norm(points[1]-points[0]))
    attachment_error=float(np.linalg.norm(points[1]-attached))
    separation=float(np.linalg.norm(points[1]-after[:3,3]))
    return dict(released=bool(retreat>=minimum_retreat and object_motion<=stationary_tolerance
            and attachment_error>=separation_tolerance and separation>=separation_tolerance),
        measured_hand_feature_motion_m=retreat,observed_object_motion_m=object_motion,
        attached_prediction_error_m=attachment_error,separation_m=separation,
        minimum_retreat_m=minimum_retreat,stationary_tolerance_m=stationary_tolerance,
        separation_tolerance_m=separation_tolerance)
