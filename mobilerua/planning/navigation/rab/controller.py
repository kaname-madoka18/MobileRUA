"""Navigation from only the published explored PNG and measured base pose."""
import heapq
import math
import numpy as np
from scipy.ndimage import binary_erosion
from mobilerua.perception.mapping.rab.public_map import PublicMapCoordinates
from mobilerua.perception.mapping.rab.explored_floor import observed_floor, navigation_packet


def wrap(angle):return (angle+math.pi)%(2*math.pi)-math.pi


def public_free_grid(packet,start):
    if packet is None:
        raise ValueError('No public navigation map is available for this action; inspect control_spec and choose an available motion.')
    h,w=packet['shape']
    free=observed_floor(packet,packet.get('_floor_history'))
    free=binary_erosion(free,iterations=1,border_value=0)
    coordinates=PublicMapCoordinates(tuple(packet['origin_m']),packet['resolution_m'],tuple(packet['shape']))
    def cell(xy):
        rc=coordinates.map_to_pixel(xy)/3
        return tuple(np.floor(rc).astype(int))
    a=cell(start)
    if not(0<=a[0]<h and 0<=a[1]<w):raise ValueError('Measured base outside public map')
    # The measured base occupies its own overlay, which is not a new obstacle.
    for r in range(max(0,a[0]-2),min(h,a[0]+3)):
        for c in range(max(0,a[1]-2),min(w,a[1]+3)):
            if abs(r-a[0])+abs(c-a[1])<=2:free[r,c]=True
    return free,coordinates,cell


def confirmed_segment(packet,start,goal):
    free,coordinates,cell=public_free_grid(packet,start)
    a,b=np.asarray(start,float),np.asarray(goal,float)
    count=max(2,int(np.ceil(np.linalg.norm(b-a)/(packet['resolution_m']*.5)))+1)
    for xy in np.linspace(a,b,count):
        r,c=cell(xy)
        if not(0<=r<free.shape[0]and 0<=c<free.shape[1])or not free[r,c]:
            raise ValueError('Retreat crosses unknown or obstructed public-map cells')


def free_segment(free,start_rc,end_rc):
    """Walk every crossed grid cell, including both sides of corner crossings."""
    start=np.asarray(start_rc,float);end=np.asarray(end_rc,float)
    current=np.floor(start).astype(int);last=np.floor(end).astype(int)
    delta=end-start;direction=np.sign(delta).astype(int)
    boundary=[i for i in range(2) if direction[i]==0 and abs(start[i]-round(start[i]))<1e-10]
    def allowed(cell):
        cells=[np.asarray(cell)]
        for axis in boundary:
            shift=np.zeros(2,dtype=int);shift[axis]=-1
            cells += [p+shift for p in list(cells)]
        return all(0<=p[0]<free.shape[0] and 0<=p[1]<free.shape[1] and free[tuple(p)] for p in cells)
    if not allowed(current):return False
    stride=np.full(2,np.inf);crossing=np.full(2,np.inf)
    for axis in range(2):
        if direction[axis]:
            stride[axis]=abs(1/delta[axis])
            edge=current[axis]+(1 if direction[axis]>0 else 0)
            crossing[axis]=(edge-start[axis])/delta[axis]
    while not np.array_equal(current,last):
        if abs(crossing[0]-crossing[1])<1e-12:
            if not allowed(current+[direction[0],0]) or not allowed(current+[0,direction[1]]):return False
            current+=direction;crossing+=stride
        else:
            axis=int(np.argmin(crossing));current[axis]+=direction[axis];crossing[axis]+=stride[axis]
        if not allowed(current):return False
    return True


def route(packet,start,goal):
    free,coordinates,cell=public_free_grid(packet,start)
    h,w=free.shape;a,b=cell(start),cell(goal)
    if not(0<=b[0]<h and 0<=b[1]<w):raise ValueError('Navigation target outside public map')
    if a==b:return []
    if not free[b]:raise ValueError('Target is unknown, obstructed or covered in public map')
    queue=[(0,a)];cost={a:0};parent={}
    while queue:
        _,p=heapq.heappop(queue)
        if p==b:break
        for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
            q=p[0]+dr,p[1]+dc
            if not(0<=q[0]<h and 0<=q[1]<w)or not free[q]:continue
            new=cost[p]+1
            if new<cost.get(q,math.inf):
                cost[q]=new;parent[q]=p
                heapq.heappush(queue,(new+abs(q[0]-b[0])+abs(q[1]-b[1]),q))
    if b not in cost:raise ValueError('No confirmed public-map route')
    cells=[b]
    while cells[-1]!=a:cells.append(parent[cells[-1]])
    cells.reverse()
    # Keep the same confirmed free space and erosion. Remove grid-induced
    # corners only when the full shortcut stays inside that space.
    points=[coordinates.map_to_pixel(start)/3,*[np.asarray(p,float)+.5 for p in cells[1:]]]
    reduced=[];anchor=0
    while anchor<len(points)-1:
        for target in range(len(points)-1,anchor,-1):
            if free_segment(free,points[anchor],points[target]):break
        else:raise ValueError('No confirmed public-map shortcut')
        reduced.append(coordinates.pixel_to_map(*(points[target]*3)))
        anchor=target
    return reduced


class Navigator:
    def __init__(self,executor):self.executor=executor

    def navigate(self,xy,yaw=None,max_steps=600):
        if type(max_steps) is not int or max_steps<1:raise ValueError('max_steps must be a positive integer')
        session=self.executor.session
        start=np.asarray(session.observation['base_state']['position_world_m'][:2])
        start_yaw=float(session.observation['base_state']['yaw_world_unwrapped_rad'])
        goal=np.asarray(xy,float)
        if goal.shape!=(2,)or not np.isfinite(goal).all():raise ValueError('Expected map XY metres')
        packet=navigation_packet(session)
        if packet is None:raise ValueError('No public map in this owner')
        waypoints=route(packet,start,goal)
        began=session.observation['step']
        checkpoint=None
        stalled=False
        motion_phase='position'
        waypoint=None
        from mobilerua.planning.navigation.rab.budget import affordable_steps
        def remaining():
            return max(0,max_steps-(session.observation['step']-began))
        def move(forward,yaw_rate):
            previous=session.state['previous_base']
            current=[previous['base_forward_m_s'],previous['base_yaw_rate_rad_s']]
            count=affordable_steps(current,[forward,yaw_rate],remaining())
            if not count:return False
            self.executor.velocity(forward,yaw_rate,steps=count)
            return True
        def brake():
            if remaining() and not session.state['finished']:
                self.executor.stop(max_steps=remaining())
        def travel_remaining(point):
            base=session.observation['base_state']
            delta=point-np.asarray(base['position_world_m'][:2]);distance=float(np.linalg.norm(delta))
            if distance<.065:return 0.
            error=abs(wrap(math.atan2(delta[1],delta[0])-base['yaw_world_unwrapped_rad']))
            error=min(error,math.pi-error)
            return distance/.18+max(0.,error-.06)/.25
        def motion_stalled(cost):
            nonlocal checkpoint
            step=session.observation['step']
            if step-checkpoint[0]<60:return False
            stopped=cost>=checkpoint[1]-.05
            checkpoint=(step,cost)
            return stopped
        for point in waypoints:
            waypoint=point.tolist()
            turning=True
            checkpoint=(session.observation['step'],travel_remaining(point))
            while not session.state['finished'] and session.observation['step']-began<max_steps:
                base=session.observation['base_state'];pos=np.asarray(base['position_world_m'][:2])
                delta=point-pos;distance=float(np.linalg.norm(delta))
                if distance<.065:break
                heading=math.atan2(delta[1],delta[0]);error=wrap(heading-base['yaw_world_unwrapped_rad'])
                reverse=abs(error)>math.pi/2
                if reverse:error=wrap(error-math.copysign(math.pi,error))
                turning=abs(error)>(.025 if turning else .06)
                motion_phase='turn_to_waypoint' if turning else 'translate'
                if turning:
                    advanced=move(0.,float(np.clip(error,-.25,.25)))
                else:
                    speed=min(.18,math.sqrt(2*.12*max(0,distance-.04)))
                    advanced=move(-speed if reverse else speed,0.)
                if not advanced:break
                if motion_stalled(travel_remaining(point)):stalled=True;break
            brake()
            if session.state['finished'] or stalled or not remaining():break
        if yaw is not None and not session.state['finished'] and not stalled:
            motion_phase='final_heading'
            def turn_remaining():return abs(wrap(float(yaw)-session.observation['base_state']['yaw_world_unwrapped_rad']))/.25
            checkpoint=(session.observation['step'],turn_remaining())
            while session.observation['step']-began<max_steps:
                error=wrap(float(yaw)-session.observation['base_state']['yaw_world_unwrapped_rad'])
                if abs(error)<.06:break
                if not move(0.,float(np.clip(error,-.25,.25))):break
                if session.state['finished']:break
                if motion_stalled(turn_remaining()):stalled=True;break
            brake()
        error=float(np.linalg.norm(np.asarray(session.observation['base_state']['position_world_m'][:2])-goal))
        yaw_error=0. if yaw is None else abs(wrap(float(yaw)-session.observation['base_state']['yaw_world_unwrapped_rad']))
        reached=error<.1 and yaw_error<.06
        return dict(ok=reached,reached=reached,status='reached'if reached else('stalled'if stalled else'interval'),
                    reason='No reduction in waypoint travel time for 3 s; choose another waypoint or retreat'if stalled else None,
                    distance_to_target_m=error,yaw_error_rad=yaw_error,
                    motion_phase=motion_phase,waypoint_xy=waypoint,
                    base_motion_feedback=dict(start_xy=start.tolist(),
                        actual_xy=list(session.observation['base_state']['position_world_m'][:2]),
                        translation_m=float(np.linalg.norm(np.asarray(session.observation['base_state']['position_world_m'][:2])-start)),
                        yaw_change_rad=float(session.observation['base_state']['yaw_world_unwrapped_rad'])-start_yaw),
                    actual_steps=session.observation['step']-began)
