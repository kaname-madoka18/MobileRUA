"""R1Pro joint, optical frame and TCP bindings over the shared URDF tree."""
import numpy as np
from mobilerua.robots.r1_pro.common.kinematics import URDFTree, _homogeneous, _quat_xyzw

class URDFKinematics(URDFTree):
    """Small dependency-free URDF tree evaluator.

    The generated R1Pro ``left_eef_link`` / ``right_eef_link`` links are not in
    the source URDF.  ``eef_fk`` therefore applies the fixed config offset
    (0,0,-0.06), quaternion xyzw=(0,1,0,0) to the corresponding gripper link.
    """

    ARM_JOINTS = {
        "left": tuple(f"left_arm_joint{i}" for i in range(1, 9)),
        "right": tuple(f"right_arm_joint{i}" for i in range(1, 9)),
    }
    TRUNK_JOINTS = tuple(f"torso_joint{i}" for i in range(1, 5))
    GRIPPER_LINK = {"left": "left_gripper_link", "right": "right_gripper_link"}

    @staticmethod
    def _qmap(trunk_q: np.ndarray, arm_q: np.ndarray, arm: str) -> dict[str, float]:
        tq, aq = np.asarray(trunk_q, float).reshape(4), np.asarray(arm_q, float).reshape(8)
        return {**dict(zip(URDFKinematics.TRUNK_JOINTS, tq)),
                **dict(zip(URDFKinematics.ARM_JOINTS[arm], aq))}


    def eef_fk(self, arm: str, trunk_q: np.ndarray, arm_q: np.ndarray, *, base_pose=None) -> np.ndarray:
        """FK to generated eef link; output is base_link -> eef_link."""
        if arm not in self.ARM_JOINTS:
            raise ValueError(arm)
        out = self.fk(self.GRIPPER_LINK[arm], self._qmap(trunk_q, arm_q, arm), base_pose=base_pose)
        # eef_vis_links config: position [0,0,-.06], orientation xyzw [0,1,0,0].
        return out @ _homogeneous(_quat_xyzw(np.array([0., 1., 0., 0.])), np.array([0., 0., -.06]))


    def camera_fk(self, camera: str, trunk_q: np.ndarray, arm_q: np.ndarray | None = None, *, base_pose=None) -> np.ndarray:
        """Return base_link -> camera optical frame using static model config.

        Camera optical coordinates follow the observation convention (+x right,
        +y down, +z forward).  The camera link offsets are copied from
        ``source/r1pro/r1pro_source_cfg.yaml`` and contain no scene state.
        """
        # OmniGibson's depth_linear image uses the optical convention
        # ``[x right, y down, z forward]``.  The sensor prim itself exposes
        # the USD camera frame, whose y/z axes are flipped.  The official
        # depth_to_pcd path applies Rx(pi) after the sensor pose; reproduce
        # that fixed adjustment here so callers can directly back-project
        # pixels with depth_pixel_to_camera().
        depth_frame_adjust = _homogeneous(
            _quat_xyzw(np.array([1., 0., 0., 0.])), np.zeros(3)
        )
        if camera == "head":
            link = "zed_link"
            qmap = {**dict(zip(self.TRUNK_JOINTS, np.asarray(trunk_q, float).reshape(4)))}
            link_to_camera = _homogeneous(_quat_xyzw(np.array([-1., 0., 0., 0.])), np.array([.06, 0., .01]))
        elif camera in ("left_wrist", "right_wrist"):
            if arm_q is None:
                raise ValueError("wrist camera requires arm_q")
            arm = camera.split("_")[0]
            link = f"{arm}_realsense_link"
            qmap = self._qmap(trunk_q, arm_q, arm)
            link_to_camera = _homogeneous(_quat_xyzw(np.array([.7071, -.7071, 0., 0.])), np.zeros(3))
        else:
            raise ValueError(camera)
        return self.fk(link, qmap, base_pose=base_pose) @ link_to_camera @ depth_frame_adjust


    def fingertip_fk(self, arm: str, trunk_q: np.ndarray, arm_q: np.ndarray,
                     finger_q: np.ndarray, *, finger: int = 1) -> np.ndarray:
        """Base-to-finger contact-point transform from static robot geometry.

        The contact point is the distal pad centre of the public R1Pro finger
        mesh.  This routine never reads object state or simulator contacts.
        Local -z points from the finger root toward its distal pad.
        """
        qmap = self._qmap(trunk_q, arm_q, arm)
        fq = np.asarray(finger_q, float).reshape(2)
        qmap.update({f"{arm}_gripper_finger_joint1": float(fq[0]),
                     f"{arm}_gripper_finger_joint2": float(fq[1])})
        tf = self.fk(f"{arm}_gripper_finger_link{int(finger)}", qmap)
        # Finger 2's public mesh mirrors finger 1 in local x/y. Its joint
        # frame has the same orientation, so the pad offset must be mirrored
        # explicitly; reusing finger 1's offset biases the midpoint by 1.175cm.
        sign = -1. if int(finger) == 2 else 1.
        point = np.array([sign*.00017, sign*-.01175, -.03963, 1.])
        out = tf.copy()
        out[:3, 3] = (tf @ point)[:3]
        return out
