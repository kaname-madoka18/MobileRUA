---
name: native-primitives
description: B1K R1 Pro v2 的机器人协议、抓取与末端原语、保留的导航接口和反馈语义。
---

# R1 Pro v2 原语使用手册

每轮根据当前公开状态和唯一四宫格返回一行带字面量参数的 `robo.*` 调用，随后等待新观测。任务成功由原生评测判定。所有原语只使用 RGB-D、相机相对位姿、实测关节和公开定位，不读取物体真值，不修改仿真状态。

## 子任务上下文

宿主声明已开启子任务上下文回退时，进入一个可独立核验的操作阶段前，返回 `robo.begin_subtask(name)`；完成该阶段或明确放弃后，返回 `robo.end_subtask(summary='')`。`name` 是非空字符串，`summary` 简述已经发生的结果、当前持物情况和后续仍需的信息。一个子任务覆盖该阶段所需的多条物理动作，同时只保留一个活动子任务。

这两条调用均独占一轮，不附加 review。它们消耗模型调用但使用零个仿真步。结束后保留开始该阶段之前的对话和简短摘要，机器人、物体、地图及仿真时间保持当前状态。下一轮依据当前真实观测重新选点和决定动作，摘要不替代成功核验。上下文调用失败时按反馈处理，物理原语仍可继续使用。宿主声明该功能关闭时，直接选择物理原语。

## 观测与坐标

四宫格左上为头图，右上为 BEV，左下／右下为左右腕图。`image_layout.panels` 给出各面板原点和缩放：原图局部像素 = (拼接图像素 - origin_xy) / scale_xy。抓取选点 `u/v` 使用头部图像的 0–1000 归一化坐标：先取得头部原图局部像素 `(px,py)`，再用 `u=1000*px/(W-1)`、`v=1000*py/(H-1)` 换算并取整。720×720 头图中分母均为 719。不能把原图像素直接传给抓取工具，也不能使用 BEV、腕图或拼接图全局坐标。`b1k_public.back_project` 的 row/col 仍使用原图像素。

用 `b1k_public.read_state` 读取当前 observation_id 的状态；`state.roboharness.head_image_id` 是与本轮头图同帧的有效图像编号。规划结果在 `state.roboharness.last_tool_result`，包括 plan_id、选定手、失败原因和工具反馈；tracked_points 为当前可见点的测量记忆。先读取返回的真实 plan_id，再在下一轮执行；不能编造编号。原语末尾自带的相机图不改变下一轮四宫格及对应 image_id。需要只读背投影时使用 b1k_public.back_project 并绑定当前 observation_id。

距离为米，末端增量 roll/pitch/yaw 为度，关节角和导航 yaw 为弧度，30 个仿真步为 1 秒仿真时间。`x/y/z` 为当前底盘 +前／+左／+上方向的**位移**。`forward/leftward/upward` 为动作开始时相机视线前／图像左／图像上的**位移**；头部倾斜时 forward 不是水平向前。两组参数不能混用，零值也算显式提供。末端旋转围绕夹爪局部轴，pitch 正值抬起指尖。腕部接口以当前对应腕相机为参考。

机器人每臂有 8 个关节；常规工具将 J8 保持 0。躯干转腰固定 0。末端工具保持底盘、躯干及另一臂；导航保持请求开始时的躯干和双臂。调整身体之后重新观察并选点。affordance 是固定当前躯干、J8=0 的位置提示，不保证姿态、路径、避障或抓取；无色也不证明不可达。

导航保留原有自碰撞、关节与动力学验收；环境障碍继续参与避障优化，环境碰撞停车以真实物理接触为准。轮地支撑及正常夹持接触不触发停车，机器人或持物与环境的非预期接触会结束本次导航。`state.navigation_contact` 只报告实际接触反馈是否可用及是否碰撞。接触反馈不可用时导航返回失败。发生接触后先观察，可用短距离 retreat 脱离接触，再重新决定导航。末端工具完成后的姿态仍可能因自碰撞或关节约束被导航拒绝；空手时可显式用 `set_arm_to_grasp_position(arm='left'|'right'|'both')` 恢复。该工具默认保留夹爪意图；持物时先检查收臂扫掠空间。

## 抓取与接触

先在当前头图选物体可夹持的实心部位，使用 `plan_grasp_point_filter_rgbd_lite(image_id,u,v,plan_arm='left'|'right'|'any')`。该动作只规划并返回 plan_id；随后 `exec_plan_pose(plan_id)` 移到安全预抓取位再接近目标。默认 back_m='0.10' 必须与该计划一致。执行计划包含所选夹爪的张开；不要把持物手用于新抓取。

`close_gripper(arm)` 依据逐指实测位置／速度闭合并增加接触力，双指稳定后维持持物力；`open_gripper(arm)` 显式释放。空夹闭到底不是抓取成功。其它动作默认保留持物力，避免为观察或收臂随意张开。闭合后仍需抬升并从新图确认物体离开支撑且随手运动；ok/reached/holding 均不能代替视觉核验。

当前目标版本的 `plan_press_point` 只保留兼容签名，始终返回不支持，不能生成计划。按钮操作使用当前图像和末端／关节调整，短距离接触后观察按钮或外部物体变化。末端到位仅说明机器人完成对应位姿动作。

抓取及末端动作的几何／IK筛选不保证整条关节插值路径避开环境或自身；物理接触仍真实存在。根据当前头图、腕图和物体轮廓检查扫掠空间。遇到阻挡从新实测姿态恢复，不原样重放失败动作。

## 公开签名

`*` 后仅接受关键字。参数默认值、候选值和单位如下；省略的参数由目标工具的原始默认值处理。

### `adjust_height(*, upward=0.0)`

只调整机器人高度 upward，单位米；超出 submission-local LUT 可达范围时自动饱和到最高或最低缓存行，完成后拍 head camera。

- `upward`：m(+升/-降)。

### `adjust_pitch(*, degree=0.0)`

只调整机器人俯仰 pitch：正值仰头，负值俯身；完成后拍 head camera。

- `degree`：deg(+仰头/-俯身，纯q3)。

### `adjust_left_eef_pose_in_head_frame(*, x=None, y=None, z=None, forward=None, leftward=None, upward=None, roll=0.0, pitch=0.0, yaw=0.0, pos_tol=0.012, ori_tol_deg=3.0, max_steps=240, timeout_s=60.0)`

Adjust the left EEF by incremental translation and local-gripper RPY. For translation, use only x/y/z in the current robot base frame (+X forward, +Y left, +Z up), or only forward/leftward/upward in the starting head-camera frame. Never mix the two parameter families, even when one value is zero. y and leftward have the same positive-left sign but belong to different frames. For a horizontal push, issue short +x increments and verify external-object motion from the next evaluator RGB-D observation; tool success itself means the requested EEF pose converged.

- `x`：Robot-base delta: +X is chassis-forward. Use short +X increments for chassis-horizontal pushing. Use only with y/z; never combine with camera-frame parameters.; m。
- `y`：Robot-base delta: +Y is chassis-left. Same positive-left sign as leftward, but base-fixed rather than camera-rotated.; m。
- `z`：Robot-base delta: +Z is chassis-up. Use only with x/y.; m。
- `forward`：Starting-head-camera delta along the viewing direction. This includes a vertical component when the camera is pitched and is not chassis-horizontal forward. Use only with leftward/upward; never combine with x/y/z.; m。
- `leftward`：Starting-head-camera delta toward image left. Same positive-left sign as y, but follows camera orientation.; m。
- `upward`：Starting-head-camera delta toward image up. Use only with forward/leftward.; m。
- `roll`：deg(left gripper local axis)。
- `pitch`：deg(+ fingertips-up)。
- `yaw`：deg(left gripper local axis)。
- `pos_tol`：m。
- `ori_tol_deg`：deg。
- `max_steps`：observation/action steps。
- `timeout_s`：s。

### `adjust_right_eef_pose_in_head_frame(*, x=None, y=None, z=None, forward=None, leftward=None, upward=None, roll=0.0, pitch=0.0, yaw=0.0, pos_tol=0.012, ori_tol_deg=3.0, max_steps=240, timeout_s=60.0)`

Adjust the right EEF by incremental translation and local-gripper RPY. For translation, use only x/y/z in the current robot base frame (+X forward, +Y left, +Z up), or only forward/leftward/upward in the starting head-camera frame. Never mix the two parameter families, even when one value is zero. y and leftward have the same positive-left sign but belong to different frames. For a horizontal push, issue short +x increments and verify external-object motion from the next evaluator RGB-D observation; tool success itself means the requested EEF pose converged.

- `x`：Robot-base delta: +X is chassis-forward. Use short +X increments for chassis-horizontal pushing. Use only with y/z; never combine with camera-frame parameters.; m。
- `y`：Robot-base delta: +Y is chassis-left. Same positive-left sign as leftward, but base-fixed rather than camera-rotated.; m。
- `z`：Robot-base delta: +Z is chassis-up. Use only with x/y.; m。
- `forward`：Starting-head-camera delta along the viewing direction. This includes a vertical component when the camera is pitched and is not chassis-horizontal forward. Use only with leftward/upward; never combine with x/y/z.; m。
- `leftward`：Starting-head-camera delta toward image left. Same positive-left sign as y, but follows camera orientation.; m。
- `upward`：Starting-head-camera delta toward image up. Use only with forward/leftward.; m。
- `roll`：deg(right gripper local axis)。
- `pitch`：deg(+ fingertips-up)。
- `yaw`：deg(right gripper local axis)。
- `pos_tol`：m。
- `ori_tol_deg`：deg。
- `max_steps`：observation/action steps。
- `timeout_s`：s。

### `adjust_left_eef_pose_in_wrist_frame(*, forward=0.0, leftward=0.0, upward=0.0, roll=0.0, pitch=0.0, yaw=0.0, pos_tol=0.012, ori_tol_deg=3.0)`

以实时 left wrist camera 为机体系调整左 EEF；平移单位统一为米，roll/pitch/yaw 为夹爪局部轴增量。旋转阶段固定 J1-J4，仅求解和驱动 J5-J7；J8 不参与并保持锁定。执行后返回左腕视图。

- `forward`：m(+沿左腕视线向前/-向后)。
- `leftward`：m(+画面向左/-向右，与底部x标尺方向相反)。
- `upward`：m(+画面向上/-向下)。
- `roll`：deg(夹爪局部 roll 增量；仅 J5-J7 求解)。
- `pitch`：deg(夹爪局部 pitch 增量；+为指尖上抬)。
- `yaw`：deg(夹爪局部 yaw 增量；仅 J5-J7 求解)。
- `pos_tol`：m。
- `ori_tol_deg`：deg(最终夹爪姿态收敛容差)。

### `adjust_right_eef_pose_in_wrist_frame(*, forward=0.0, leftward=0.0, upward=0.0, roll=0.0, pitch=0.0, yaw=0.0, pos_tol=0.012, ori_tol_deg=3.0)`

以实时 right wrist camera 为机体系调整右 EEF；平移单位统一为米，roll/pitch/yaw 为夹爪局部轴增量。旋转阶段固定 J1-J4，仅求解和驱动 J5-J7；J8 不参与并保持锁定。执行后返回右腕视图。

- `forward`：m(+沿右腕视线向前/-向后)。
- `leftward`：m(+画面向左/-向右，与底部x标尺方向相反)。
- `upward`：m(+画面向上/-向下)。
- `roll`：deg(夹爪局部 roll 增量；仅 J5-J7 求解)。
- `pitch`：deg(夹爪局部 pitch 增量；+为指尖上抬)。
- `yaw`：deg(夹爪局部 yaw 增量；仅 J5-J7 求解)。
- `pos_tol`：m。
- `ori_tol_deg`：deg(最终夹爪姿态收敛容差)。

### `open_gripper(arm)`

打开指定 left/right 夹爪；不移动 EEF。

- `arm`：；取值 ['right', 'left']（必填）。

### `close_gripper(arm)`

闭合指定 left/right 夹爪；不移动 EEF，完成后返回对应 wrist camera 视图。

- `arm`：；取值 ['right', 'left']（必填）。

### `plan_grasp_point_filter_rgbd_lite(image_id, u, v, *, plan_arm='any', seed=42)`

基于当前头部 RGB-D 规划抓取姿态，按 plan_arm 选择手臂。该工具只生成计划；成功后读取真实 plan_id，再用 exec_plan_pose 执行。

- `image_id`：The latest clickable head-camera image_id, actually 720 x 720; re-ground the point when image_id changes. Wrist images are not clickable.（必填）。
- `u`：头部原图横向的 0–1000 归一化坐标，0 为左边缘，1000 为右边缘。原图像素 px 换算为 round(1000*px/719)。（必填）。
- `v`：头部原图纵向的 0–1000 归一化坐标，0 为上边缘，1000 为下边缘。原图像素 py 换算为 round(1000*py/719)。（必填）。
- `plan_arm`：；取值 ['any', 'left', 'right']。
- `seed`：姿态采样种子。

### `plan_press_point(image_id, u, v, *, plan_arm='any', seed=42)`

Unavailable in this evaluator profile. The legacy press planner requires
privileged geometry and has not been ported to observation-only planning.
This compatibility entry returns a failure without sending any joint command
or consuming a simulation tick. It cannot create a press plan. Use documented
joint_control or end-effector movement tools for observable, bounded motions.

- `image_id`：The latest clickable head-camera image_id, actually 720 x 720; re-ground the point when image_id changes. Wrist images are not clickable.（必填）。
- `u`：头部原图横向的 0–1000 归一化坐标，0 为左边缘，1000 为右边缘。原图像素 px 换算为 round(1000*px/719)。（必填）。
- `v`：头部原图纵向的 0–1000 归一化坐标，0 为上边缘，1000 为下边缘。原图像素 py 换算为 round(1000*py/719)。（必填）。
- `plan_arm`：；取值 ['any', 'left', 'right']。
- `seed`：姿态采样种子。

### `exec_plan_pose(plan_id, *, arm=None, back_m='0.10')`

执行 plan_id 对应的 EEF pose：当前→safe→目标 pose，不合爪；完成后拍实际执行臂的 wrist camera。

- `plan_id`：string（必填）。
- `arm`：；取值 ['', 'left', 'right']。
- `back_m`：后退安全距离(m)，默认0.10。

### `set_arm_to_grasp_position(*, arm='right', keep_ori_arm='none', gripper='keep', max_dq_per_step=0.3, tol=0.08, timeout_s=15.0)`

将选定手臂闭环移动到固定 grasp-prep。每条 action 都由最新 proprio 的 qpos/qvel 节流；成功需位置和速度连续稳定；仍有实际进展时 timeout_s 最多续期两次，失败则锁住最后实测姿态。J8 始终锁定 0rad；当前 official_v2 固定关节替代仅支持 keep_ori_arm=none。完成或失败后都拍 head camera。

- `arm`：；取值 ['right', 'left', 'both']。
- `keep_ori_arm`：；取值 ['none', 'left', 'right', 'both']。
- `gripper`：；取值 ['open', 'keep']。
- `max_dq_per_step`：rad/frame。
- `tol`：rad。
- `timeout_s`：s。

### `reset_body(*, keep_ori_arm='none', timeout_s=45.0, trunk_max_step=0.06, shoulder_iters=4)`

腰部三关节复位直立；keep_ori_arm 保持入口 J1-J4 命令不变，每帧仅用 J5-J7 追踪入口世界系 EEF 姿态；EEF 平移只监控；其余手臂全关节锁定；完成后拍主视图。

- `keep_ori_arm`：；取值 ['none', 'left', 'right', 'both']。
- `timeout_s`：s。
- `trunk_max_step`：rad/步。
- `shoulder_iters`：兼容保留/已忽略。

### `robot_step(action, *, steps=1)`

Layout: base[0:3], torso[3:7], left arm[7:15], left fingers[15:17],
right arm[17:25], right fingers[25:27]. Revolute targets are radians;
fingers are forces in N. Slot 6 (torso yaw) must be zero. Slots 14 and 24
control the two J8 tool-roll joints, including nonzero targets.
See robot_config/joints.md before using this primitive.

- `action`：array（必填）。
- `steps`：integer。

### `read_proprioception()`

Render front, left and top views from the evaluator's current measured joints
and this workspace's URDF meshes. Call when you need to inspect arm/torso posture
or understand a joint motion; ordinary tools do not render these views.
This is read-only: no joint command, physics step or camera capture is issued.
The image depicts the robot alone, not the scene or held objects. Never click it.


### `measure_shoulder_distance(image_id, u, v)`

Measure shoulder distances to a visible surface selected in the latest head image.
Requires image_id, u and v. Object names and privileged object AABBs are not inputs.

- `image_id`：The latest clickable head-camera image_id, actually 720 x 720; re-ground the point when image_id changes. Wrist images are not clickable.（必填）。
- `u`：头部原图横向的 0–1000 归一化坐标，0 为左边缘，1000 为右边缘。原图像素 px 换算为 round(1000*px/719)。（必填）。
- `v`：头部原图纵向的 0–1000 归一化坐标，0 为上边缘，1000 为下边缘。原图像素 py 换算为 round(1000*py/719)。（必填）。

### `track_object_distance(image_id, points)`

Bind every UV to the exact frozen head capture named by image_id, then track multiple model-named surface points; publish only current depth_m and xyz_in_robot_base_coord_m=[x, y, z] in memory. xyz_in_robot_base_coord_m is measured in meters in the current robot chassis frame: +X always points chassis-forward, +Y chassis-left, and +Z chassis-up. A stale image binding or replay gap fails instead of applying UV to a newer frame. capture_replay_history_was_evicted_by_its_bounded_storage_policy means capture a new head image and select the points on that new image. Delete an entry when the point leaves view or tracking is lost.

- `image_id`：The latest clickable head-camera image_id, actually 720 x 720; re-ground the point when image_id changes. Wrist images are not clickable.（必填）。
- `points`：array（必填）。

### `move_tracked_point(points, *, execution_mode='exec', relations=[], inequalities=[], quick_constraint=None, quick_constraints=None, pos_tol=0.03, ori_tol_deg=20.0, max_steps=360, timeout_s=90.0)`

Plan or move one to six point references. Ordinary names must be active in track_object_distance. The on-hand names left_finger_tip, right_finger_tip, and gripper_slide_center instead use the selected gripper's live evaluator proprioception and submission-local FK and do not need tracking. Each finger-tip name is the center of that finger's narrow physical front contact cap at max +Z_EEF on the exact red-overlay mesh, and moves with the observed finger-prismatic joint. execution_mode defaults to exec; plan returns the frozen-head red final-EEF overlay and a signed arm-only plan_id executable by exec_plan_pose without moving. It uses the same current-to-safe then safe-to-final compiler as an RGB-D Lite grasp plan and pins the live trunk throughout execution. Mark each point on-hand or frozen off-hand, optionally select touch, flatwise, plane-parallel, collinear, line-vertical-to-plane, vertical-to-ground, faceto, or reverse-faceto, and optionally enter target x/y/z as a finite number, a variable identifier, or an affine expression such as z+0.08, 2*z, (a+b)/2, or a-b. Reusing a variable imposes that relation across any point and axis; an identifier used once leaves that degree of freedom for the nearest reachable solution. Optional strict inequalities compare a variable or affine function with a finite constant using > or <; for example a-b > 0 selects the signed solution with a above b. Inequalities are solved jointly and rechecked against the final live tracked points. All on-hand points must belong to the same rigid object. Quick geometry and XYZ constraints are solved jointly. Four-point collinear uses the submitted row order as the directed axial order (for example 1,3,4,2). Vertical-to-ground uses two on-hand points for equal X/Y, or three on-hand points for a plane whose unit normal has Z=0, with no fixed heading. Faceto and reverse-faceto require exactly three ordered on-hand surface points and no off-hand points. The displayed row order 1,2,3 is preserved: faceto requires those points to wind clockwise in the frozen head-camera image, while reverse-faceto requires counterclockwise winding. Their outward triangle normal is aligned as closely as possible to the frozen head-camera optical-forward direction (or its opposite for reverse-faceto); the reported angle is the acute angle. Optional typed common_plane, oriented_plane_normal, and align_vector relations are checked by the local solver. The nearest EEF is selected from live local FK, and success requires subsequent proprioception and live tracked-point convergence. Collinear point rows specify spatial axial order, not execution order. Preserve each group's exact row order, including interleaved on/off-hand points; 1,3,2 means point 3 lies between 1 and 2. The canonical reading direction is robot-base left-to-right (-Y) for a Y-dominant line, top-to-bottom (-Z) for a Z-dominant line, and near-to-far (+X) for an X-dominant line; ties prefer Y, then Z, then X. It does not depend on camera viewpoint. This also applies when numeric/affine XYZ constraints imply three or more collinear points. Reversing rows requests the opposite physical order. Order violations cannot be returned as successful approximate or overlap-fallback plans.

- `execution_mode`：exec moves immediately; plan returns a red final-EEF overlay and an arm-only plan_id for exec_plan_pose without moving; execution uses current-to-safe then safe-to-final with the live trunk pinned；取值 ['exec', 'plan']。
- `points`：Each points[] item allows only name, role, and target_xyz_m. Put x/y/z inside target_xyz_m; do not put x/y/z on the point root.（必填）。
- `relations`：array。
- `inequalities`：Optional strict affine variable inequalities solved jointly with every XYZ and geometry constraint. The left side uses the same safe affine grammar as target coordinates, the operator is > or <, and the right side is a finite constant. For example, a-b > 0 selects the solution where a is above b.。
- `quick_constraint`：Optional role-based geometry preset solved jointly with all supplied XYZ and typed relations。
- `quick_constraints`：Optional named preset groups solved simultaneously with all supplied XYZ and typed relations。
- `pos_tol`：m。
- `ori_tol_deg`：deg。
- `max_steps`：integer。
- `timeout_s`：s。

### `capture_head_camera()`

拍一张 head camera 主视图，返回 image_id（后续点选/规划都基于它）。


### `capture_left_wrist_camera()`

拍左腕 RGB + depth，不追加 head capture。图中红色图层对应左夹爪两爪中间区域；红色像素表示非机器人可见 3D 点严格落在该区域内；底边 x(m) 标尺以夹爪开口中心为 0，向右为正，范围 ±0.02m，每格 0.01m。


### `capture_right_wrist_camera()`

拍右腕 RGB + depth，不追加 head capture。图中红色图层对应右夹爪两爪中间区域；红色像素表示非机器人可见 3D 点严格落在该区域内；底边 x(m) 标尺以夹爪开口中心为 0，向右为正，范围 ±0.02m，每格 0.01m。


## 导航接口

导航位置是地图系 footprint_center；base_link 坐标与该参考点不能混用。定位无效时导航返回失败，地图 epoch 变化后重新确定目标。上体倾斜超过 25° 时 SLAM 和持久地图暂停更新，恢复后继续；高度本身不构成门槛。连续 2 秒仿真时间内未达到既有实测进展尺度（位移 2.5cm 或转角 0.06rad）时导航返回 blocked，重新观察后再决定下一步。

- `navigate_to(xy, yaw=None, *, keep_heading=False, max_steps=900)`：xy 为地图米制坐标；yaw 可选终点朝向。keep_heading=True 保持起始朝向。
- `navigate_arrow(tail, head, *, max_steps=900)`：tail/head 为当前 BEV 局部像素构成的有向箭头。
- `navigate_waypoints(waypoints, *, max_steps=900)`：依次经过地图系 footprint_center [x,y,yaw弧度] 列表。
- `retreat(distance=0.2, *, direction=(-1.0, 0.0), frame='base', max_steps=300)`：短距脱困，最多 1 米，默认向后。direction 为二维方向，frame 选 base 或 map。环境和自碰撞参与避障优化，规划和执行均不因碰撞拒绝动作。真实接触仍会影响实际位移，到达以实测位置为准。
- `wait(steps=30)`：仅用于物理沉降或获取下一次观测，不能用长等待代替操作。

导航可在下一行单独写 review 查看路线；默认不开启。末端工具不使用旧的 waypoint review 接口。

## 反馈和恢复

每次完成检查 status、ok、reached 以及新图中的真实进展；完整工具反馈从公开状态读取。规划成功不等于已经执行，夹爪闭合不等于物体已抓起。失败不锁住后续请求，也不保证机器人没动。`set_arm_to_grasp_position` 收回所选臂并保留夹爪，`reset_body` 恢复目标身体准备姿态；先检查持物及周边扫掠空间。`robot_step` 是原始 27 维动作接口，基座三维为归一化速度、身体为绝对弧度、逐指夹爪为牛顿；除非已按完整协议构造动作，不用它代替通常的末端工具。

旧 move_to/move_delta/move_waypoints/set_gripper/home/set_joint_state 不再是公开动作。不要调用 robo.stop() 或以文字结束评测。
