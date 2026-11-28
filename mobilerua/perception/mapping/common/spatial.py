"""Head-depth occupancy integration and footprint-aware planning in a local frame."""
from dataclasses import dataclass
import heapq
import math

import cv2
import numpy as np
from scipy import ndimage


@dataclass
class MapConfig:
    resolution: float = 0.10
    cells: int = 640
    min_depth: float = 0.30
    max_depth: float = 4.50
    obstacle_low: float = 0.15
    obstacle_high: float = 1.40
    robot_radius: float = 0.36
    self_mask_radius: float = 0.45


class OccupancyMap:
    """0 unknown, 1 observed free, 2 observed obstacle; obstacles persist."""
    def __init__(self, config=None, floor_height=0.0, *, ignore_unknown=False, strict_start_connections=False,
                 allow_unknown_frontiers=False, configuration_space=False):
        self.ignore_unknown = bool(ignore_unknown)
        self.strict_start_connections = bool(strict_start_connections)
        self.allow_unknown_frontiers = bool(allow_unknown_frontiers)
        self.configuration_space = bool(configuration_space)
        self.config = config or MapConfig()
        c = self.config
        self.grid = np.zeros((c.cells, c.cells), dtype=np.uint8)
        self.origin = np.full(2, -c.cells * c.resolution / 2, dtype=float)
        self.floor_height = float(floor_height)
        self.updates = 0
        self.rejected_lost_frames = 0
        self.last_free_cells = np.empty((0, 2), int)
        self.last_obstacle_cells = np.empty((0, 2), int)

    def cells(self, points):
        return np.floor((np.asarray(points)[..., :2] - self.origin) / self.config.resolution).astype(int)

    def xy(self, cell):
        return self.origin + (np.asarray(cell) + 0.5) * self.config.resolution

    def inside(self, cells):
        p = np.asarray(cells)
        return ((p >= 0) & (p < self.config.cells)).all(axis=-1)

    def mark_robot_footprint(self, position):
        # The robot's own occupied standing volume establishes this small free patch.
        c = self.cells(position)
        radius = int(math.ceil(self.config.robot_radius / self.config.resolution))
        x, y = np.meshgrid(np.arange(c[0]-radius, c[0]+radius+1), np.arange(c[1]-radius, c[1]+radius+1))
        p = np.stack((x.ravel(), y.ravel()), axis=1)
        valid = self.inside(p) & (np.linalg.norm(self.xy(p)-np.asarray(position)[:2], axis=1) <= self.config.robot_radius)
        p = p[valid]
        old = self.grid[p[:, 1], p[:, 0]]
        p = p[old == 0]
        self.grid[p[:, 1], p[:, 0]] = 1

    def update(self, depth, intrinsic, world_from_camera, base_xy, tracking="ok", stride=4):
        self.last_free_cells = np.empty((0, 2), int)
        self.last_obstacle_cells = np.empty((0, 2), int)
        if tracking != "ok":
            self.rejected_lost_frames += 1
            return 0
        c = self.config
        v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        d = depth[v, u]
        valid = np.isfinite(d) & (d >= c.min_depth) & (d <= c.max_depth)
        d, u, v = d[valid], u[valid], v[valid]
        if not len(d):
            return 0
        rays = np.stack(((u-intrinsic[0, 2])/intrinsic[0, 0], (v-intrinsic[1, 2])/intrinsic[1, 1], np.ones_like(d)), axis=1)
        points = (rays*d[:, None]) @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
        height = points[:, 2] - self.floor_height
        valid = (height >= -0.5) & (height < c.obstacle_high)
        valid &= np.linalg.norm(points[:, :2]-np.asarray(base_xy)[:2], axis=1) > c.self_mask_radius
        points, height = points[valid], height[valid]
        if not len(points):
            return 0
        start = world_from_camera[:2, 3]
        # Dense samples implement 2-D ray traversal. Obstacle endpoints are assigned last.
        samples = np.linspace(0.0, 1.0, int(2*c.max_depth/c.resolution)+1, endpoint=False)
        rays_xy = start[None, None, :] + (points[:, None, :2]-start[None, None, :])*samples[None, :, None]
        cells = self.cells(rays_xy.reshape(-1, 2))
        cells = cells[self.inside(cells)]
        old = self.grid[cells[:, 1], cells[:, 0]]
        free = cells[old != 2]
        self.grid[free[:, 1], free[:, 0]] = 1
        endpoints = self.cells(points)
        valid = self.inside(endpoints)
        obstacles = endpoints[valid & (height > c.obstacle_low)]
        self.last_obstacle_cells = np.unique(obstacles, axis=0)
        self.grid[obstacles[:, 1], obstacles[:, 0]] = 2
        floor = endpoints[valid & (height <= c.obstacle_low)]
        self.last_free_cells = np.unique(np.vstack((cells, floor)), axis=0)
        floor = floor[self.grid[floor[:, 1], floor[:, 0]] != 2]
        self.grid[floor[:, 1], floor[:, 0]] = 1
        self.mark_robot_footprint(base_xy)
        self.updates += 1
        return len(points)

    def navigable(self):
        occupied = self.grid == 2
        if self.configuration_space:
            planner = getattr(self, 'gpu_planner', None)
            if planner is not None:
                return planner.prepare(self)
            cached=getattr(self,'_configuration_cache',None)
            if cached is not None and cached[0]==self.updates:return cached[1],cached[2]
            # Per-height robot inflation is already baked into these cells.
            clearance = ndimage.distance_transform_edt(np.pad(~occupied, 1, constant_values=False))[1:-1, 1:-1]*self.config.resolution
            safe=(~occupied) if self.ignore_unknown else (self.grid==1)
            self._configuration_cache=(self.updates,safe,clearance)
            return safe,clearance
        if self.ignore_unknown:
            # The outside of the finite map is not an admissible robot footprint.
            clearance = ndimage.distance_transform_edt(np.pad(~occupied, 1, constant_values=False))[1:-1, 1:-1]*self.config.resolution
            axis = (np.minimum(np.arange(self.config.cells), np.arange(self.config.cells)[::-1])+.5)*self.config.resolution
            clearance = np.minimum(clearance, np.minimum(axis[:,None], axis[None,:]))
            return (~occupied) & (clearance >= self.config.robot_radius), clearance
        clearance = ndimage.distance_transform_edt(~occupied)*self.config.resolution
        return (self.grid == 1) & (clearance >= self.config.robot_radius), clearance

    def resolve_navigation_goal(self, start_xy, target_xy, *, max_distance=1., safe=None):
        """Keep an admissible goal, or find its closest reachable cell centre.

        Only a blocked endpoint is replaced. The replacement must be within
        the Euclidean search radius of the requested XY and connected to the
        actual robot position without cutting obstacle corners. The map and
        requested goal are never changed.
        """
        from mobilerua.planning.navigation.common.path_tracking import segment_is_safe
        start, target = np.asarray(start_xy, float)[:2], np.asarray(target_xy, float)[:2]
        if (start.shape != (2,) or target.shape != (2,)
                or not np.isfinite([start, target]).all()
                or not np.isfinite(max_distance) or max_distance <= 0):
            raise ValueError('Expected finite XY positions and a positive goal search radius')
        safe = self.navigable()[0] if safe is None else safe
        if segment_is_safe(self, safe, target, target):
            return target.copy()
        if not segment_is_safe(self, safe, start, start):
            return None
        planner = getattr(self, 'gpu_planner', None)
        if planner is not None:
            return planner.closest_reachable(self, self.cells(start), target, max_distance)
        lower = np.maximum(self.cells(target-max_distance), 0)
        upper = np.minimum(self.cells(target+max_distance), self.config.cells-1)
        if (lower > upper).any():
            return None
        reachable = self.reachable_mask(start, safe)
        yx = np.argwhere(reachable[lower[1]:upper[1]+1, lower[0]:upper[0]+1])
        if not len(yx):
            return None
        points = self.xy(yx[:, ::-1]+lower)
        distances_squared = np.sum((points-target)**2, axis=1)
        index = int(np.argmin(distances_squared))
        if distances_squared[index] > max_distance**2+1e-12:
            return None
        return points[index].copy()

    def path(self, start_xy, target_xy, max_snap=0.60):
        if self.ignore_unknown and (not self.inside(self.cells(start_xy)) or not self.inside(self.cells(target_xy))):
            return None
        safe, clearance = self.navigable()
        if self.strict_start_connections:
            from mobilerua.planning.navigation.common.path_tracking import segment_is_safe
            if not segment_is_safe(self, safe, start_xy, start_xy):
                return None
        free_yx = None
        def snap(xy):
            nonlocal free_yx
            cells = self.cells(xy)
            if self.inside(cells) and safe[cells[1], cells[0]]:
                return tuple(cells)
            if free_yx is None:
                free_yx = np.argwhere(safe)
            if not len(free_yx):
                return None
            delta = self.xy(free_yx[:, ::-1])-np.asarray(xy)[:2]
            index = int(np.argmin(np.linalg.norm(delta, axis=1)))
            if np.linalg.norm(delta[index]) > max_snap:
                return None
            return tuple(free_yx[index, ::-1])
        start, end = snap(start_xy), snap(target_xy)
        if start is None or end is None:
            return None
        planner = getattr(self, 'gpu_planner', None)
        if planner is not None:
            cells = planner.path_cells(self, start, end)
            if cells is None:
                return None
            points = self.xy(cells).tolist()
            if self.strict_start_connections:
                from mobilerua.planning.navigation.common.path_tracking import segment_is_safe
                if not segment_is_safe(self, safe, start_xy, points[0]):
                    return None
                if np.linalg.norm(np.asarray(start_xy)[:2]-points[0]) > 1e-9:
                    points.insert(0, np.asarray(start_xy)[:2].tolist())
            return points
        # A cheap connectivity rejection prevents Python A* exhaustively
        # searching a large component for a goal in a different component.
        cached = getattr(self, '_connectivity_cache', None)
        if cached is None or cached[0] != self.updates:
            labels, _ = ndimage.label(safe)
            self._connectivity_cache = self.updates, labels
        labels = self._connectivity_cache[1]
        if labels[start[1],start[0]] != labels[end[1],end[0]]:
            return None
        queue, cost, parent = [(0., start)], {start: 0.}, {}
        while queue:
            _, current = heapq.heappop(queue)
            if current == end:
                cells = [end]
                while cells[-1] != start:
                    cells.append(parent[cells[-1]])
                points = self.xy(np.asarray(cells[::-1])).tolist()
                if self.strict_start_connections:
                    from mobilerua.planning.navigation.common.path_tracking import segment_is_safe
                    if not segment_is_safe(self, safe, start_xy, points[0]):
                        return None
                    if np.linalg.norm(np.asarray(start_xy)[:2]-points[0]) > 1e-9:
                        points.insert(0, np.asarray(start_xy)[:2].tolist())
                return points
            x, y = current
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nx, ny = x+dx, y+dy
                if not (0 <= nx < safe.shape[1] and 0 <= ny < safe.shape[0] and safe[ny, nx]):
                    continue
                if dx and dy and not (safe[y, nx] and safe[ny, x]):
                    continue
                candidate = (nx, ny)
                value = cost[current] + math.hypot(dx,dy)*(1+0.05/max(clearance[ny,nx],.1))
                if value >= cost.get(candidate, float("inf")):
                    continue
                cost[candidate], parent[candidate] = value, current
                heapq.heappush(queue, (value+math.hypot(end[0]-nx,end[1]-ny), candidate))
        return None

    def reachable_mask(self, position, safe=None):
        safe = self.navigable()[0] if safe is None else safe
        cell = self.cells(position)
        result = np.zeros_like(safe, dtype=bool)
        if not self.inside(cell) or not safe[cell[1], cell[0]]:
            return result
        from mobilerua.planning.navigation.common.path_tracking import segment_is_safe
        if not segment_is_safe(self, safe, position, position):
            return result
        planner = getattr(self, 'gpu_planner', None)
        if planner is not None:
            return planner.reachable(self, cell)
        labels, _ = ndimage.label(safe)  # 4-connectivity also covers non-corner-cutting diagonals.
        return labels == labels[cell[1], cell[0]]

    def frontiers(self, position, visited=None, limit=8):
        safe, _ = self.navigable()
        unknown_near = ndimage.binary_dilation(self.grid == 0)
        edge = safe & (self.grid == 1) & unknown_near
        if self.strict_start_connections:
            edge &= self.reachable_mask(position, safe)
        labels, count = ndimage.label(edge, np.ones((3,3)))
        candidates = []
        visited = visited or []
        for label in range(1, count+1):
            yx = np.argwhere(labels == label)
            if len(yx) < 3:
                continue
            points = self.xy(yx[:, ::-1])
            centroid = points.mean(axis=0)
            order = np.argsort(np.linalg.norm(points-centroid, axis=1))
            chosen = None
            for index in order[::max(1, len(order)//12)][:12]:
                xy = points[index]
                if np.linalg.norm(xy-np.asarray(position)[:2]) < .45:
                    continue
                if any(np.linalg.norm(xy-np.asarray(v)[:2]) < .50 for v in visited):
                    continue
                path = self.path(position, xy)
                if path is not None:
                    chosen = (xy, path)
                    break
            if chosen is None:
                continue
            xy, path = chosen
            length = float(np.linalg.norm(np.diff(np.asarray(path),axis=0),axis=1).sum())
            cell = self.cells(xy)
            region = self.grid[max(0,cell[1]-8):cell[1]+9,max(0,cell[0]-8):cell[0]+9]
            gain = int((region==0).sum())
            unknown_yx = np.argwhere(region==0)
            heading = math.atan2(xy[1]-position[1],xy[0]-position[0])
            if len(unknown_yx):
                offset = unknown_yx.mean(axis=0)-np.array([min(8,cell[1]),min(8,cell[0])])
                heading = math.atan2(offset[0],offset[1])
            candidates.append({"xy":xy.tolist(),"heading_rad":heading,"cluster_cells":len(yx),
                               "unknown_gain":gain,"path_length_m":length,"utility":gain/(1+length)})
        candidates.sort(key=lambda v:v["utility"],reverse=True)
        if not candidates and self.ignore_unknown and self.allow_unknown_frontiers:
            reachable = self.reachable_mask(position, safe)
            heading = float(position[2]) if len(position) > 2 else 0.
            # These are admissible unknown-space goals, never observed-free claims.
            for angle in heading+np.linspace(-math.pi,math.pi,16,endpoint=False):
                cell = self.cells(np.asarray(position)[:2]+np.array([math.cos(angle),math.sin(angle)]))
                if not self.inside(cell) or not reachable[cell[1],cell[0]] or self.grid[cell[1],cell[0]] != 0:
                    continue
                xy = self.xy(cell)
                if any(np.linalg.norm(xy-np.asarray(v)[:2]) < .50 for v in visited):
                    continue
                path = self.path(position,xy,max_snap=0.)
                if path is None:
                    continue
                length = float(np.linalg.norm(np.diff(np.asarray(path),axis=0),axis=1).sum())
                region=self.grid[max(0,cell[1]-4):cell[1]+5,max(0,cell[0]-4):cell[0]+5]
                gain=int((region==0).sum())
                angle_error=math.atan2(math.sin(angle-heading),math.cos(angle-heading))
                candidates.append({'xy':xy.tolist(),'heading_rad':float(angle),'cluster_cells':0,
                    'unknown_gain':gain,'path_length_m':length,'utility':gain/(1+length)/(1+.5*abs(angle_error)),
                    'kind':'unobserved_known_occupied_only_goal','is_observed_free':False,
                    'unknown_is_free':False,'physically_verified':False})
            candidates.sort(key=lambda v:v['utility'],reverse=True)
        return [{"id":i,**item} for i,item in enumerate(candidates[:limit])]

    def render(self, pose, trajectory=(), frontiers=(), path=(), target=None, size=640):
        known = np.argwhere(self.grid > 0)
        points = [self.cells(np.asarray(pose)[:2])]
        if len(known):
            points.extend((known.min(axis=0)[::-1],known.max(axis=0)[::-1]))
        for f in frontiers:
            points.append(self.cells(f["xy"]))
        a = np.asarray(points)
        middle = (a.min(axis=0)+a.max(axis=0))/2
        span = max(60, int(np.max(a.max(axis=0)-a.min(axis=0)))+24)
        low = np.floor(middle-span/2).astype(int)
        low = np.clip(low,0,self.config.cells-span)
        span = min(span,self.config.cells)
        crop = self.grid[low[1]:low[1]+span,low[0]:low[0]+span]
        colors = np.array([[105,105,105],[245,245,245],[25,25,25]],np.uint8)
        canvas = cv2.resize(np.flipud(colors[crop]),(size,size),interpolation=cv2.INTER_NEAREST)
        def pixel(xy):
            cell = (np.asarray(xy)[:2]-self.origin)/self.config.resolution
            return tuple(np.round([(cell[0]-low[0])*size/span,(low[1]+span-cell[1])*size/span]).astype(int))
        if len(trajectory)>1:
            cv2.polylines(canvas,[np.asarray([pixel(p) for p in trajectory],np.int32)],False,(200,120,20),2)
        if len(path)>1:
            cv2.polylines(canvas,[np.asarray([pixel(p) for p in path],np.int32)],False,(35,175,35),2)
        for f in frontiers:
            center = pixel(f["xy"])
            cv2.circle(canvas,center,6,(0,200,255),-1)
            cv2.putText(canvas,str(f["id"]),(center[0]+8,center[1]),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,150),1,cv2.LINE_AA)
        if target is not None:
            cv2.drawMarker(canvas,pixel(target),(180,20,180),cv2.MARKER_CROSS,18,2)
        p = pixel(pose)
        cv2.circle(canvas,p,6,(30,50,230),-1)
        heading = float(pose[2])
        tip = (int(p[0]+18*math.cos(heading)),int(p[1]-18*math.sin(heading)))
        cv2.arrowedLine(canvas,p,tip,(30,50,230),3,tipLength=.35)
        cv2.rectangle(canvas,(0,0),(size,51),(255,255,255),-1)
        text = f"VGGT 3D VOXEL BEV | x={pose[0]:+.2f} y={pose[1]:+.2f} yaw={math.degrees(heading):+.0f}"
        cv2.putText(canvas,text,(9,20),cv2.FONT_HERSHEY_SIMPLEX,.44,(0,0,0),1,cv2.LINE_AA)
        cv2.putText(canvas,f"grid={self.config.resolution:.2f}m  view={span*self.config.resolution:.1f}m | gray unknown / white free / black occupied",(9,40),cv2.FONT_HERSHEY_SIMPLEX,.37,(0,0,0),1,cv2.LINE_AA)
        return cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)

    def save(self, path):
        np.savez_compressed(path,grid=self.grid,origin_xy=self.origin,resolution=self.config.resolution,
                            floor_height=self.floor_height,updates=self.updates)
