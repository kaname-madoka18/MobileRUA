"""Public-proprioception contact estimate shared by control and RGB-D capture."""
from collections import deque
import numpy as np

MIN_HELD_WIDTH_M = .003
MAX_UNCONFIRMED_HELD_WIDTH_M = .098
MIN_CLOSE_EFFORT_N = .5  # RoboHarness' nominal close-seek effort.


def binary_contact_intents(native_grippers):
    """Only an explicit binary CLOSE can acquire primitive contact.

    An intermediate smooth-POSITION command holds a cancelled gripper at its
    measured aperture. Its negative numeric value is not a CLOSE request.
    The physical command itself remains unchanged.
    """
    commands=np.asarray(native_grippers,float).reshape(2)
    if not np.isfinite(commands).all():raise ValueError('Gripper commands must be finite')
    return np.where(np.isclose(commands,-1.,atol=1e-6,rtol=0.),-1.,1.)


def contact_flags(proprio, native_grippers, *, previous=None, stable_window=None):
    """Estimate settled closing contact; no simulator grasp/attachment query.

    Matching capture and controller estimates is essential: ORB's separate RGB-D
    path must not silently publish all-false flags when GT services are disabled.
    Acquire only settled contact. Once acquired, retain it through moving
    finger feedback until an opening command or an empty/full-open aperture.
    Retention is conservative collision geometry, not verified object state.
    """
    q = np.asarray(proprio)
    commands = np.asarray(native_grippers).reshape(2)
    retained = np.zeros(2, bool) if previous is None else np.asarray(previous, bool).reshape(2)
    settled = ([None, None] if stable_window is None else np.asarray(stable_window, bool).reshape(2))
    return np.asarray([
        MIN_HELD_WIDTH_M < float(np.abs(q[pos]).sum()) < MAX_UNCONFIRMED_HELD_WIDTH_M
        and ((before and command < 1.-1e-6) or
             (command < 0 and (float(np.abs(q[vel]).sum()) < .02 if stable is None else stable)))
        for command, before, stable, pos, vel in zip(commands, retained, settled,
            (slice(26,28), slice(53,55)), (slice(28,30), slice(55,57)))
    ], dtype=bool)


class FingerContactEstimator:
    """Contact from a bounded public position window, not one velocity sample.

    Native position servos can report a large instantaneous finger velocity
    while positions stay within tens of micrometres over many native frames.
    Require 15 observed native steps (0.5 s), <=0.5 mm per-finger range and
    <=2 mm/s net drift. Duplicate samples cannot age the window; an unobserved
    gap resets acquisition. Raw proprio velocities are never modified.
    """
    window_steps = 15
    position_range_m = .0005
    net_speed_m_s = .002

    def __init__(self):
        self.flags = np.zeros(2, bool)
        self.wide_grasp_steps = (None, None)
        self.wide_holding = np.zeros(2, bool)
        self.history = [deque(), deque()]
        self.last_step = None
        self.stable_windows = np.zeros(2, bool)
        self.evidence = [dict(stable=False,native_window_steps=0,samples=0,
            position_range_m=[0.,0.],net_speed_m_s=0.,raw_finger_speed_m_s=None,
            criterion='public_position_window_v1') for _ in range(2)]

    def update_effort(self, proprio, native_action, step, wide_grasp_steps):
        """Update the shared RGB-D/control state once per physical observation."""
        if step == self.last_step:
            return self.flags.copy()
        # Mixed or tiny position-hold corrections do not request closure.
        effort = np.asarray(native_action)[[15, 16, 25, 26]].reshape(2, 2)
        closing = (effort <= -MIN_CLOSE_EFFORT_N).all(axis=1)
        self.update(proprio, np.where(closing, -1., 1.), step)
        for index, (positions, receipt, previous) in enumerate(zip(
                (slice(26, 28), slice(53, 55)), wide_grasp_steps, self.wide_grasp_steps)):
            if receipt != previous:
                self.wide_holding[index] = receipt is not None
            width = float(np.abs(proprio[positions]).sum())
            self.wide_holding[index] &= closing[index] and width > MIN_HELD_WIDTH_M
            self.evidence[index]['wide_grasp_confirmed'] = bool(self.wide_holding[index])
        self.wide_grasp_steps = tuple(wide_grasp_steps)
        self.flags |= self.wide_holding
        return self.flags.copy()

    def update(self, proprio, native_grippers, step, *, maximum_gap_steps=1):
        q=np.asarray(proprio,float);commands=np.asarray(native_grippers,float).reshape(2)
        if q.shape!=(65,) or not np.isfinite(q).all() or not np.isfinite(commands).all():
            raise ValueError('Contact estimation requires finite public proprio[65] and two commands')
        if isinstance(step,bool) or int(step)!=step or step<0:raise ValueError('Invalid native contact step')
        step=int(step)
        if self.last_step is not None and step<self.last_step:
            raise ValueError('Reset the contact estimator before a new episode')
        if step==self.last_step:return self.flags.copy()
        if self.last_step is not None and step-self.last_step>maximum_gap_steps:
            for history in self.history:history.clear()
        self.last_step=step
        for index,(positions,velocities) in enumerate(((slice(26,28),slice(28,30)),(slice(53,55),slice(55,57)))):
            history=self.history[index];width=float(abs(q[positions]).sum())
            eligible=(MIN_HELD_WIDTH_M < width < MAX_UNCONFIRMED_HELD_WIDTH_M
                and (commands[index]<0 or self.flags[index]))
            if not eligible or commands[index]>=1.-1e-6:history.clear()
            else:history.append((step,q[positions].copy()))
            while history and history[0][0]<step-self.window_steps:history.popleft()
            span=0 if not history else step-history[0][0]
            spread=(np.zeros(2) if not history else np.ptp(np.array([v for _,v in history]),axis=0))
            drift=(0. if span==0 else float(abs(history[-1][1]-history[0][1]).sum()/(span/30.)))
            stable=len(history)>=3 and span>=self.window_steps and bool((spread<=self.position_range_m).all()) and drift<=self.net_speed_m_s
            self.stable_windows[index]=stable
            self.evidence[index]=dict(stable=bool(stable),native_window_steps=span,samples=len(history),
                position_range_m=spread.tolist(),net_speed_m_s=drift,
                raw_finger_speed_m_s=float(abs(q[velocities]).sum()),
                criterion='public_position_window_v1')
        self.flags=contact_flags(q,commands,previous=self.flags,stable_window=self.stable_windows)
        return self.flags.copy()
