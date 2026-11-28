"""Orthogonal public-point-cloud views with translucent URDF goal geometry.

No simulator camera, articulation, object pose or task state is read or written.
Camera poses, metric scales and both frame transforms accompany every image.
"""
from __future__ import annotations

import cv2
import numpy as np
from numba import njit

from mobilerua.perception.b1k.joint_state_preview import visual_model, joint_values, rasterize
from mobilerua.robots.r1_pro.base_frame import locked_navigation_matrix, observed_base_attitude
from mobilerua.planning.navigation.common.navigation_reference import shift_pose

AXIS_COLORS = ((225, 65, 65), (45, 175, 85), (65, 110, 235))  # RGB
ROLES = ('along_x', 'along_y', 'along_z')


def back_project_current(kin, obs, map_base, *, stride=2):
    """Only the supplied capture's RGB, depth, intrinsics and public FK."""
    q = np.asarray(obs['proprio'], float)
    points, colors, captures = [], [], []
    for role in ('head', 'left_wrist', 'right_wrist'):
        depth = np.asarray(obs[role + '_depth'], float).squeeze()
        rgb = np.asarray(obs[role + '_rgb'], np.uint8)
        k = np.asarray(obs[role + '_intrinsic'], float)
        if depth.shape != rgb.shape[:2]:
            raise ValueError('Fine-tune RGB/depth must belong to the same capture: ' + role)
        yy, xx = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        d = depth[yy, xx]
        valid = np.isfinite(d) & (d > .015) & (d < 15.)
        yy, xx, d = yy[valid], xx[valid], d[valid]
        local = np.column_stack((xx, yy, np.ones(len(d)))) @ np.linalg.inv(k).T * d[:, None]
        arm_q = None if role == 'head' else q[3:11] if role == 'left_wrist' else q[30:38]
        camera = map_base @ kin.camera_fk(role, q[57:61], arm_q)
        points.append(local @ camera[:3, :3].T + camera[:3, 3])
        colors.append(rgb[yy, xx])
        captures.append(dict(camera=role, points=len(d), map_from_camera=camera.tolist(),
            intrinsic=k.tolist(), image_size_wh=[rgb.shape[1], rgb.shape[0]]))
    return np.concatenate(points), np.concatenate(colors), dict(
        source='current_three_camera_rgbd_backprojection', captures=captures,
        history_used=False, simulator_truth_used=False, pixel_stride=stride)


def navigation_cloud(nav):
    """Read the adopted persistent mapping snapshot, never live scene meshes."""
    points = np.asarray(nav.voxels.occupied_points(), float).reshape(-1, 3)
    colors = np.full((len(points), 3), 155, np.uint8)
    if len(points):
        # This map retains geometry rather than historical RGB. Height colors
        # are explicitly labelled so they cannot be confused with scene RGB.
        height = np.clip(points[:, 2] / 2., 0., 1.)
        colors = np.column_stack((115 + 65 * height, 155 - 35 * height, 185 - 65 * height)).astype(np.uint8)
    return points, colors, dict(source='persistent_scene_mapping_point_cloud',
        map_epoch=int(nav.map_epoch), map_revision=getattr(nav, '_fusion_revision', nav.map_version),
        points=len(points), resolution_xyz_m=np.asarray(nav.voxels.resolution_xyz).tolist(),
        color_source='height_colormap_not_scene_rgb', simulator_truth_used=False)


def camera_spec(center, rotation, axis, distance, *, width=720, height=720, span=None):
    """Camera +x right, +y down, +z forward; eye lies on positive control axis."""
    center = np.asarray(center, float); rotation = np.asarray(rotation, float)
    forward = -rotation[:, axis]
    up = rotation[:, 2 if axis != 2 else 0]
    right = np.cross(forward, up)
    camera = np.eye(4)
    camera[:3, :3] = np.column_stack((right, -up, forward))
    camera[:3, 3] = center + rotation[:, axis] * distance
    span = 2 * distance if span is None else float(span)
    return dict(map_from_camera=camera.tolist(), center_map=center.tolist(),
        viewing_axis='+' + 'XYZ'[axis], distance_m=float(distance), projection='orthographic',
        pixels_per_metre=min(width-120, height-160)/span,
        center_pixel=[width/2, (height+20)/2], size_wh=[width, height], span_m=span,
        control_axes_in_camera=(camera[:3,:3].T@rotation).tolist())


def project(points, camera):
    tf = np.asarray(camera['map_from_camera'])
    local = (np.asarray(points, float).reshape(-1, 3) - tf[:3, 3]) @ tf[:3, :3]
    result = local.copy()
    if camera['projection'] == 'perspective':
        pixel = local @ np.asarray(camera['intrinsic']).T
        result[:, :2] = pixel[:, :2] / np.where(abs(pixel[:, 2:]) > 1e-12, pixel[:, 2:], 1e-12)
        return result
    center = (np.asarray(camera['center_map']) - tf[:3, 3]) @ tf[:3, :3]
    result[:, :2] = (local[:, :2] - center[:2]) * camera['pixels_per_metre'] + camera['center_pixel']
    return result


@njit(cache=True, nogil=True)
def splat(image, depth, pixels, colors, radius):
    h, w = depth.shape
    for i in range(len(pixels)):
        u, v, z = pixels[i]
        if z <= .001 or u < -radius or v < 60-radius or u >= w+radius or v >= h-50+radius:
            continue
        x, y = int(round(u)), int(round(v))
        for yy in range(max(60, y-radius), min(h-50, y+radius+1)):
            for xx in range(max(0, x-radius), min(w, x+radius+1)):
                if z < depth[yy, xx]:
                    depth[yy, xx] = z
                    image[yy, xx] = colors[i]


def urdf_meshes(kin, q, transform, *, arm=None):
    model, hashes = visual_model(str(kin.urdf_path))
    model = [m for m in model if arm is None or m[0].startswith(arm + '_gripper')]
    transforms = kin.fk_many([m[0] for m in model], joint_values(np.asarray(q, float)))
    meshes = []
    for (name, vertices, faces, color), tf in zip(model, transforms):
        world = transform @ tf
        meshes.append((vertices @ world[:3, :3].T + world[:3, 3], faces, color))
    return meshes, dict(visual_mesh_sha256=hashes, visual_links=[m[0] for m in model],
        source='URDF visual meshes with public FK', simulator_state_writes=False)


def _ghost(image, scene_depth, meshes, camera, alpha):
    overlay = np.zeros_like(image)
    depth = np.full(image.shape[:2], np.inf)
    light = np.array([.4, -.5, .8]); light /= np.linalg.norm(light)
    for vertices, faces, color in meshes:
        pixels = project(vertices, camera)
        faces = faces[np.all(pixels[faces, 2] > .001, axis=1)]
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        shade = .4 + .6 * abs(normals @ light)
        rasterize(overlay, depth, pixels, faces, (shade[:, None] * color).astype(np.uint8))
    mask = np.isfinite(depth)
    # A ghost stays visible behind an observed foreground surface, with lower
    # opacity. Transparency is a display operation, never a collision rule.
    opacity = np.where(depth <= scene_depth+.002, alpha, alpha*.42)[mask, None]
    image[mask] = np.rint((1-opacity)*image[mask] + opacity*overlay[mask]).astype(np.uint8)


def _axes(image, camera, frame, spacing):
    rotation = np.asarray(frame['map_from_frame'])[:3, :3]
    origin = np.asarray(frame['map_from_frame'])[:3, 3]
    center = (np.asarray(camera['center_map']) - origin) @ rotation
    cam = np.asarray(camera['map_from_camera'])[:3, :3]
    width, height = camera['size_wh']; scale = camera['pixels_per_metre']
    cx, cy = camera['center_pixel']
    for screen, vector in ((0, cam[:, 0]), (1, cam[:, 1])):
        relative = rotation.T @ vector
        axis = int(np.argmax(abs(relative))); sign = float(relative[axis])
        lower = center[axis] - camera['span_m']/2
        upper = center[axis] + camera['span_m']/2
        for value in np.arange(np.ceil(lower/spacing)*spacing, upper+spacing*.01, spacing):
            pixel = int(round((cx if screen == 0 else cy) + (value-center[axis])*scale/sign))
            if screen == 0 and 30 <= pixel < width-20:
                cv2.line(image, (pixel, 65), (pixel, height-55), (215, 220, 225), 1)
                cv2.putText(image, f'{value:.2f}', (pixel-16, height-34), cv2.FONT_HERSHEY_SIMPLEX, .35, (65, 70, 80), 1, cv2.LINE_AA)
            elif screen == 1 and 75 <= pixel < height-60:
                cv2.line(image, (45, pixel), (width-15, pixel), (215, 220, 225), 1)
                cv2.putText(image, f'{value:.2f}', (3, pixel-3), cv2.FONT_HERSHEY_SIMPLEX, .35, (65, 70, 80), 1, cv2.LINE_AA)
        start = np.array([width-130, height-95])
        end = start + (np.array([55*sign, 0]) if screen == 0 else np.array([0, 55*sign]))
        cv2.arrowedLine(image, tuple(start), tuple(end.astype(int)), AXIS_COLORS[axis], 2, cv2.LINE_AA, tipLength=.2)
        cv2.putText(image, '+'+'XYZ'[axis], tuple(end.astype(int)+[3, -5]), cv2.FONT_HERSHEY_SIMPLEX, .45, AXIS_COLORS[axis], 1, cv2.LINE_AA)
    depth_axis='XYZ'.index(camera['viewing_axis'][-1])
    cv2.circle(image,(65,height-95),7,AXIS_COLORS[depth_axis],1,cv2.LINE_AA)
    cv2.circle(image,(65,height-95),2,AXIS_COLORS[depth_axis],-1,cv2.LINE_AA)
    cv2.putText(image,camera['viewing_axis']+' toward you',(80,height-90),cv2.FONT_HERSHEY_SIMPLEX,.38,AXIS_COLORS[depth_axis],1,cv2.LINE_AA)


def _comparison_curve(image, camera, comparison):
    if comparison is None:return
    pixels=project(comparison['curve'],camera)
    h,w=image.shape[:2]
    for a,b in zip(pixels[:-1],pixels[1:]):
        if min(a[2],b[2])<=.001:continue
        valid,aa,bb=cv2.clipLine((0,60,w,h-110),
            tuple(np.rint(a[:2]).astype(int)),tuple(np.rint(b[:2]).astype(int)))
        if valid:cv2.line(image,aa,bb,(230,88,30),3,cv2.LINE_AA)
    for point,label in comparison['labels']:
        pixel=project([point],camera)[0]
        if pixel[2]>.001 and 0<=pixel[0]<w and 65<=pixel[1]<h-55:
            xy=tuple(np.rint(pixel[:2]).astype(int))
            cv2.putText(image,label,(xy[0]+7,xy[1]+14),cv2.FONT_HERSHEY_SIMPLEX,.4,(230,88,30),1,cv2.LINE_AA)


def head_projection(ghosts, labels, *, obs, camera_map, frame, title,comparison=None):
    """Overlay every URDF waypoint on the unmodified current calibrated RGB."""
    image = np.asarray(obs['head_rgb'], np.uint8).copy()
    h, w = image.shape[:2]
    camera = dict(projection='perspective', map_from_camera=np.asarray(camera_map).tolist(),
        intrinsic=np.asarray(obs['head_intrinsic']).tolist(), size_wh=[w, h],
        source='current_head_rgb', pixel_coordinates='original head pixels before panel resize')
    depth = np.asarray(obs['head_depth'], float).squeeze().copy()
    depth[~np.isfinite(depth) | (depth <= 0)] = np.inf
    for meshes, alpha in ghosts:
        _ghost(image, depth, meshes, camera, alpha)
    projected = project([point for point, _ in labels], camera)
    visible = []
    for index, ((_, label), point) in enumerate(zip(labels, projected)):
        if point[2] > .001 and 0 <= point[0] < w and 0 <= point[1] < h:
            xy = tuple(np.rint(point[:2]).astype(int))
            cv2.drawMarker(image, xy, (220, 35, 110), cv2.MARKER_CROSS, 12, 2)
            cv2.putText(image, label, (xy[0]+7, xy[1]-7), cv2.FONT_HERSHEY_SIMPLEX, .45, (220,35,110), 1, cv2.LINE_AA)
            visible.append(index)
    for a, b in zip(projected[:-1], projected[1:]):
        if min(a[2], b[2]) > .001:
            valid, aa, bb = cv2.clipLine((0, 0, w, h), tuple(np.rint(a[:2]).astype(int)), tuple(np.rint(b[:2]).astype(int)))
            if valid: cv2.line(image, aa, bb, (40, 205, 130), 2, cv2.LINE_AA)
    _comparison_curve(image,camera,comparison)
    image = cv2.resize(image, (720, 720), interpolation=cv2.INTER_AREA)
    axes = np.asarray(camera_map)[:3,:3].T @ np.asarray(frame['map_from_frame'])[:3,:3]
    origin = np.array([80, 645])
    for axis in range(3):
        end = np.rint(origin + 48 * axes[:2, axis]).astype(int)
        cv2.arrowedLine(image, tuple(origin), tuple(end), AXIS_COLORS[axis], 2, cv2.LINE_AA, tipLength=.2)
        cv2.putText(image, '+'+'XYZ'[axis], tuple(end+[4,-3]), cv2.FONT_HERSHEY_SIMPLEX, .4, AXIS_COLORS[axis], 1, cv2.LINE_AA)
    cv2.rectangle(image, (0,0), (720,60), (30,42,58), -1)
    cv2.putText(image, 'CURRENT HEAD CAMERA | URDF WAYPOINTS', (15,25), cv2.FONT_HERSHEY_SIMPLEX, .53, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(image, title+f' | in image: {len(visible)}/{len(labels)} | frame='+frame['name'], (15,48), cv2.FONT_HERSHEY_SIMPLEX, .38, (240,240,250), 1, cv2.LINE_AA)
    if comparison is not None:
        cv2.rectangle(image,(0,60),(720,80),(242,245,248),-1)
        cv2.putText(image,'GREEN: input | ORANGE: native candidate / not executed',(15,74),cv2.FONT_HERSHEY_SIMPLEX,.38,(100,65,35),1,cv2.LINE_AA)
    return image, dict(camera, visible_waypoint_indices=visible, projected_waypoints=projected.tolist(),
        outside_image_waypoint_indices=[i for i in range(len(labels)) if i not in visible],
        behind_camera_waypoint_indices=np.flatnonzero(projected[:,2]<=.001).tolist(),
        scale_xy=[720/w,720/h], all_waypoints_in_image=len(visible)==len(labels))


def render_views(points, colors, ghosts, *, frame, distance, title, labels,
                 obs, head_camera_map, navigation=False,comparison=None):
    rotation = np.asarray(frame['map_from_frame'])[:3, :3]
    origin = np.asarray(frame['map_from_frame'])[:3, 3]
    route = (np.asarray([point for point, _ in labels])-origin) @ rotation
    if comparison is not None:
        route=np.concatenate((route,(np.asarray(comparison['curve'])-origin)@rotation))
        ghosts=[*ghosts,*comparison['ghosts']]
    center = origin + rotation @ ((route.min(0)+route.max(0))/2)
    geometry = np.concatenate([vertices for meshes, _ in ghosts for vertices, _, _ in meshes])
    local = (geometry-center) @ rotation
    extent = np.max(abs(local), axis=0)
    # One center and metric scale for all views; include complete URDFs at
    # every waypoint, not background outliers or a separate overview panel.
    span = max(.30, 2.3*float(extent.max())+.10)
    distance = max(float(distance), float(extent.max())+.15)
    panels, cameras = {}, {}
    specifications = [(role, camera_spec(center, rotation, axis, distance, span=span)) for axis, role in enumerate(ROLES)]
    for role, camera in specifications:
        width, height = camera['size_wh']
        image = np.full((height, width, 3), 242, np.uint8)
        depth = np.full((height, width), np.inf)
        splat(image, depth, project(points, camera), colors, 3 if navigation else 1)
        spacing = 10**np.floor(np.log10(span/8))
        spacing *= next(value for value in (1.,2.,5.,10.) if value*spacing >= span/12)
        _axes(image, camera, frame, spacing)
        for (a,_),(b,_) in zip(labels[:-1],labels[1:]):
            segment=project([a,b],camera)
            if np.all(segment[:,2]>.001):
                valid,a,b=cv2.clipLine((0,60,width,height-110),*map(tuple,np.rint(segment[:,:2]).astype(int)))
                if valid:cv2.line(image,a,b,(40,175,115),2,cv2.LINE_AA)
        for meshes, alpha in ghosts:
            _ghost(image, depth, meshes, camera, alpha)
        _comparison_curve(image,camera,comparison)
        for point, label in labels:
            pixel = project([point], camera)[0]
            if pixel[2] > .001 and 0 <= pixel[0] < width and 65 <= pixel[1] < height-55:
                xy = tuple(np.rint(pixel[:2]).astype(int))
                cv2.drawMarker(image, xy, (210, 40, 100), cv2.MARKER_CROSS, 12, 2)
                cv2.putText(image, label, (xy[0]+7, xy[1]-7), cv2.FONT_HERSHEY_SIMPLEX, .45, (175, 30, 85), 1, cv2.LINE_AA)
        cv2.rectangle(image, (0, 0), (width, 60), (30, 42, 58), -1)
        caption = 'VIEW FROM '+camera['viewing_axis']+f' | eye {distance:.2f}m'
        cv2.putText(image, caption, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, .54, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(image, title+' | frame='+frame['name']+' | ticks: m', (15, 48), cv2.FONT_HERSHEY_SIMPLEX, .39, (235, 240, 250), 1, cv2.LINE_AA)
        if comparison is not None:
            cv2.rectangle(image,(0,60),(width,80),(242,245,248),-1)
            cv2.putText(image,'GREEN: input | ORANGE: native candidate / not executed',(15,74),cv2.FONT_HERSHEY_SIMPLEX,.38,(100,65,35),1,cv2.LINE_AA)
        source='fused mapping points / HEIGHT COLORS' if navigation else 'current RGB-D points / ORIGINAL RGB'
        cv2.putText(image,'BACKGROUND: '+source+' | URDF ghosts', (15,height-8), cv2.FONT_HERSHEY_SIMPLEX, .34, (65,75,90), 1, cv2.LINE_AA)
        panels[role] = image; cameras[role] = camera
    panels['head_projection'], cameras['head_projection'] = head_projection(ghosts, labels,
        obs=obs, camera_map=head_camera_map, frame=frame, title=title,comparison=comparison)
    roles = list(panels)
    image = np.concatenate((np.concatenate([panels[r] for r in roles[:2]], axis=1),
                            np.concatenate([panels[r] for r in roles[2:]], axis=1)), axis=0)
    layout = dict(schema='b1k_trajectory_review_v2', size_wh=[1440, 1440],
        rows=[roles[:2], roles[2:]], panels={r:dict(origin_xy=[(i%2)*720, (i//2)*720],
            size_wh=[720,720], source_size_wh=[720,720], scale_xy=[1.,1.]) for i,r in enumerate(roles)},
        tool_coordinates='synthetic point-cloud/URDF views; head overlay is display-only; no back projection')
    return image, panels, layout, dict(cameras=cameras, control_frame=frame, robot_opacity='ghost-dependent',
        trajectory_center_map=center.tolist(), span_m=span, full_urdf_extent_included=True,
        shared_scale=True, render_only=True, simulator_state_writes=False)


def gripper_ghosts(kin, q, transform, waypoints, arm, fingertip):
    from scipy.spatial.transform import Rotation
    from mobilerua.robots.r1_pro.cartesian_waypoints import measured_waypoint
    sl = slice(3,11) if arm=='left' else slice(30,38)
    eef = transform @ kin.eef_fk(arm,q[57:61],q[sl])
    current = measured_waypoint(kin,q,transform,arm,fingertip)
    offset = eef[:3,:3].T @ (current[:3]-eef[:3,3])
    meshes, model = urdf_meshes(kin,q,transform,arm=arm)
    ghosts, labels = [], []
    for index, point in enumerate(np.asarray(waypoints)):
        goal=np.eye(4);goal[:3,:3]=Rotation.from_quat(point[3:],scalar_first=True).as_matrix()
        goal[:3,3]=point[:3]-goal[:3,:3]@offset
        delta=goal@np.linalg.inv(eef)
        ghosts.append(([(v@delta[:3,:3].T+delta[:3,3],f,c) for v,f,c in meshes],.45))
        labels.append((point[:3],f'W{index}'))
    return ghosts, labels, model


def navigation_ghosts(kin, q, nav, obs, waypoints):
    ghosts, labels = [], []
    for i, point in enumerate(waypoints):
        base_pose = shift_pose(point, -nav.reference_offset_xy)
        tf = locked_navigation_matrix(nav.pose,base_pose,observed_base_attitude(obs))
        meshes, model = urdf_meshes(kin, q, tf)
        torso = tf @ kin.fk('torso_link4', joint_values(q))
        ghosts.append((meshes, .36)); labels.append((torso[:3, 3], f'W{i}'))
    return ghosts, labels, model
