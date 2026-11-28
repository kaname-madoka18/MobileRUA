"""30 Hz twist tracking from public velocity, without changing native qdot."""
import numpy as np

from mobilerua.robots.r1_pro.base_limits import BASE_COMMAND_MARGIN, navigation_limits


class BaseVelocityServo:
    def __init__(self,config=None,*,gain=.4):
        if not np.isfinite(gain) or not 0<gain<=1:
            raise ValueError('Velocity feedback gain must be in (0,1]')
        linear,angular=navigation_limits(config)
        self.linear_limit=linear*(1-BASE_COMMAND_MARGIN)
        self.angular_limit=angular*(1-BASE_COMMAND_MARGIN)
        self.gain=float(gain)
        self.output=None
        self.step=None

    def update(self,target,measured,step):
        target=np.asarray(target,float);measured=np.asarray(measured,float)
        if target.shape!=(3,) or measured.shape!=(3,) or not np.isfinite([target,measured]).all():
            raise ValueError('Expected finite body twists')
        if self.step is not None and step<=self.step:
            raise ValueError('Velocity feedback needs a new native step')
        if not target.any():
            # Native collision/localization stops override accumulated effort.
            self.output=None;self.step=step
            return np.zeros(3)
        output=self.gain*target
        if self.output is not None and step==self.step+1:
            output=self.output+self.gain*(target-measured)
        speed=np.linalg.norm(output[:2])
        if speed>self.linear_limit:output[:2]*=self.linear_limit/speed
        output[2]=np.clip(output[2],-self.angular_limit,self.angular_limit)
        # Retain the saturated output, so an obstruction cannot wind up effort.
        self.output=output.copy();self.step=step
        return output
